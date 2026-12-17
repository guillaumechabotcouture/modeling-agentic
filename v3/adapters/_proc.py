"""Non-blocking subprocess streaming with idle-stall watchdog and full process-group cleanup."""
from __future__ import annotations

import codecs
import ctypes
import errno
import inspect
import os
import re
import secrets
import selectors
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable


_SYSTEM_BIN_DIRS = frozenset({"/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"})
_SECRET_TOKEN_RE = re.compile(
    r"(?:\bsk-ant-[A-Za-z0-9_-]{8,}\b"
    r"|\bsk-(?:proj-)?[A-Za-z0-9_-]{16,}\b"
    r"|\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"
    r"|\bgithub_pat_[A-Za-z0-9_]{24,}\b"
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
    r"|\bAIza[0-9A-Za-z_-]{35}\b"
    r"|Bearer\s+[A-Za-z0-9._~+/-]{20,}=*"
    r"|AccountKey=[A-Za-z0-9+/=]{16,}"
    r"|[?&]sig=[A-Za-z0-9%+/=]{16,})"
)
_SECRET_ENV_KEYS = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "HF_TOKEN",
    "COILED_TOKEN",
    "DASK_COILED__TOKEN",
    "AZURE_STORAGE_CONNECTION_STRING",
    "AZURE_STORAGE_KEY",
    "AZURE_STORAGE_SAS_TOKEN",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
)


def _extract_env_secrets(env: dict[str, str] | None) -> tuple[str, ...]:
    if not env:
        return ()
    vals: list[str] = []
    seen: set[str] = set()
    for k in _SECRET_ENV_KEYS:
        v = str(env.get(k) or "").strip()
        if len(v) >= 8 and v not in seen:
            seen.add(v)
            vals.append(v)
            esc = v.replace("\\", "\\\\").replace('"', '\\"')
            if esc != v and esc not in seen:
                seen.add(esc)
                vals.append(esc)
    return tuple(sorted(vals, key=len, reverse=True))


def redact_secrets(text: str, env: dict[str, str] | None = None, *, _env_secrets: tuple[str, ...] | None = None) -> str:
    """Scrub exact active env secret values first, then known credential patterns, before persisting logs or errors."""
    out = text or ""
    for sec in (_env_secrets if _env_secrets is not None else _extract_env_secrets(env)):
        if sec in out:
            out = out.replace(sec, "[REDACTED_KEY]")
    return _SECRET_TOKEN_RE.sub("[REDACTED_KEY]", out)


def build_cli_path(
    base_path: str | None,
    *,
    include_local_bin: bool = False,
    python_executable: str | Path | None = None,
) -> str:
    """Build a subprocess PATH preserving the active Python env ahead of `/usr/local/bin`.

    Prepending `/usr/local/bin` ahead of the inherited `PATH` shadows conda/venv
    environments (e.g. Coiled's `/opt/coiled/env/bin` with `numba` and scientific
    packages) with a bare system Python. Instead, keep any non-system active Python
    `bin/` dir and the caller's existing `PATH` order first, and append `/usr/local/bin`
    only as a fallback if missing.
    """
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(entry: str) -> None:
        if entry and entry not in seen:
            seen.add(entry)
            ordered.append(entry)

    py_raw = str(python_executable if python_executable is not None else sys.executable).strip()
    py_bin = os.path.dirname(os.path.abspath(py_raw)) if py_raw else ""
    if py_bin and py_bin not in _SYSTEM_BIN_DIRS:
        _add(py_bin)
    if include_local_bin:
        _add(str(Path.home() / ".local" / "bin"))
    for part in (base_path or "").split(os.pathsep):
        _add(part)
    for fallback in ("/usr/local/bin", "/usr/bin", "/bin"):
        _add(fallback)
    return os.pathsep.join(ordered)


def _pg_alive(pgid: int) -> bool:
    """Return True if any process in process group `pgid` is still alive."""
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _parse_ps_cputime(raw: str) -> float | None:
    """Parse POSIX `ps -o time=` format (`[[DD-]HH:]MM:SS[.ff]`) into CPU seconds."""
    s = raw.strip()
    if not s:
        return None
    days = 0.0
    if "-" in s:
        d_part, s = s.split("-", 1)
        try:
            days = float(d_part)
        except ValueError:
            return None
    parts = s.split(":")
    try:
        if len(parts) == 3:
            return days * 86400.0 + float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
        if len(parts) == 2:
            return days * 86400.0 + float(parts[0]) * 60.0 + float(parts[1])
        return float(parts[0])
    except ValueError:
        return None


def _pg_cpu_map_procfs(pgid: int) -> dict[tuple[int, str], float] | None:
    """Linux `/proc` reader: map `(pid, starttime)` -> user+system CPU seconds in process group `pgid`."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return None
    try:
        clk_tck = float(os.sysconf("SC_CLK_TCK"))
    except Exception:
        clk_tck = 100.0
    if clk_tck <= 0:
        clk_tck = 100.0
    out: dict[tuple[int, str], float] = {}
    target = int(pgid)
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return None
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "stat").read_text(encoding="ascii", errors="ignore")
        except OSError:
            continue
        rp = raw.rfind(")")
        if rp < 0:
            continue
        fields = raw[rp + 2 :].split()
        # After '(comm) ': fields[0]=state, [1]=ppid, [2]=pgrp, ..., [11]=utime, [12]=stime, ..., [19]=starttime
        if len(fields) < 20:
            continue
        try:
            if int(fields[2]) != target:
                continue
            cpu_s = (int(fields[11]) + int(fields[12])) / clk_tck
            out[(int(entry.name), fields[19])] = cpu_s
        except ValueError:
            continue
    return out if out else None


def _pg_cpu_map_darwin(pgid: int) -> dict[tuple[int, str], float] | None:
    """macOS `libproc` fallback when `/bin/ps` is blocked (e.g., sandboxed runners)."""
    if sys.platform != "darwin":
        return None
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")

        class _Timebase(ctypes.Structure):
            _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]

        class _ProcTaskInfo(ctypes.Structure):
            _fields_ = [
                ("pti_virtual_size", ctypes.c_uint64),
                ("pti_resident_size", ctypes.c_uint64),
                ("pti_total_user", ctypes.c_uint64),
                ("pti_total_system", ctypes.c_uint64),
                ("pti_threads_user", ctypes.c_uint64),
                ("pti_threads_system", ctypes.c_uint64),
                ("pti_policy", ctypes.c_int32),
                ("pti_faults", ctypes.c_int32),
                ("pti_pageins", ctypes.c_int32),
                ("pti_cow_faults", ctypes.c_int32),
                ("pti_messages_sent", ctypes.c_int32),
                ("pti_messages_received", ctypes.c_int32),
                ("pti_syscalls_mach", ctypes.c_int32),
                ("pti_syscalls_unix", ctypes.c_int32),
                ("pti_csw", ctypes.c_int32),
                ("pti_threadnum", ctypes.c_int32),
                ("pti_numrunning", ctypes.c_int32),
                ("pti_priority", ctypes.c_int32),
            ]

        tbase = _Timebase()
        lib.mach_timebase_info.argtypes = [ctypes.POINTER(_Timebase)]
        lib.mach_timebase_info.restype = ctypes.c_int
        scale_s = 1e-9
        if lib.mach_timebase_info(ctypes.byref(tbase)) == 0 and tbase.denom:
            scale_s = (float(tbase.numer) / float(tbase.denom)) * 1e-9

        lib.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
        lib.proc_pidinfo.restype = ctypes.c_int
        lib.proc_listchildpids.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        lib.proc_listchildpids.restype = ctypes.c_int

        # BFS all descendant PIDs starting from the process-group leader.
        seen: set[int] = set()
        queue = [int(pgid)]
        buf = (ctypes.c_int32 * 256)()
        while queue and len(seen) < 256:
            pid = queue.pop()
            if pid <= 0 or pid in seen:
                continue
            seen.add(pid)
            npids = lib.proc_listchildpids(pid, buf, ctypes.sizeof(buf))
            if npids > 0:
                for i in range(min(len(buf), npids)):
                    cpid = int(buf[i])
                    if cpid > 0 and cpid not in seen:
                        queue.append(cpid)

        out: dict[tuple[int, str], float] = {}
        for pid in seen:
            info = _ProcTaskInfo()
            rc = lib.proc_pidinfo(pid, 4, 0, ctypes.byref(info), ctypes.sizeof(info))
            if rc > 0:
                out[(pid, "")] = (int(info.pti_total_user) + int(info.pti_total_system)) * scale_s
        return out if out else None
    except Exception:
        return None


def _pg_cpu_map(pgid: int) -> dict[tuple[int, str], float] | None:
    """Return per-process `(pid, starttime) -> CPU seconds` across live processes in process group `pgid`."""
    cmap = _pg_cpu_map_procfs(pgid)
    if cmap is not None:
        return cmap
    try:
        out = subprocess.check_output(
            ["ps", "-A", "-o", "pgid=,pid=,time="],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
    except Exception:
        return _pg_cpu_map_darwin(pgid)
    res: dict[tuple[int, str], float] = {}
    target = str(int(pgid))
    for line in out.splitlines():
        cols = line.split()
        if len(cols) >= 3 and cols[0] == target:
            try:
                pid_i = int(cols[1])
            except ValueError:
                continue
            val = _parse_ps_cputime(cols[2])
            if val is not None:
                res[(pid_i, "")] = val
    return res if res else _pg_cpu_map_darwin(pgid)


def _cpu_delta_since(
    prev: dict[tuple[int, str], float] | None,
    curr: dict[tuple[int, str], float] | None,
) -> float:
    """Monotonic positive CPU delta across worker turnover (exiting workers never subtract from new workers)."""
    if not curr:
        return 0.0
    prev_m = prev or {}
    delta = 0.0
    for key, cpu_s in curr.items():
        old_s = prev_m.get(key)
        if old_s is None:
            delta += max(0.0, cpu_s)
        elif cpu_s >= old_s:
            delta += cpu_s - old_s
        else:
            # PID reuse when starttime tag is unavailable (ps/darwin): treat fresh counter as new CPU work.
            delta += max(0.0, cpu_s)
    return delta


def _pg_cpu_seconds(pgid: int) -> float | None:
    """Convenience total CPU seconds across live processes in process group `pgid`."""
    cmap = _pg_cpu_map(pgid)
    return sum(cmap.values()) if cmap is not None else None


class _DarwinProcBsdInfo(ctypes.Structure):
    _fields_ = [
        ("pbi_flags", ctypes.c_uint32),
        ("pbi_status", ctypes.c_uint32),
        ("pbi_xstatus", ctypes.c_uint32),
        ("pbi_pid", ctypes.c_uint32),
        ("pbi_ppid", ctypes.c_uint32),
        ("pbi_uid", ctypes.c_uint32),
        ("pbi_gid", ctypes.c_uint32),
        ("pbi_ruid", ctypes.c_uint32),
        ("pbi_rgid", ctypes.c_uint32),
        ("pbi_svuid", ctypes.c_uint32),
        ("pbi_svgid", ctypes.c_uint32),
        ("rfu_1", ctypes.c_uint32),
        ("pbi_comm", ctypes.c_char * 16),
        ("pbi_name", ctypes.c_char * 32),
        ("pbi_nfiles", ctypes.c_uint32),
        ("pbi_pgid", ctypes.c_uint32),
        ("pbi_pjobc", ctypes.c_uint32),
        ("e_tdev", ctypes.c_uint32),
        ("e_tpgid", ctypes.c_uint32),
        ("pbi_nice", ctypes.c_int32),
        ("pbi_start_tvsec", ctypes.c_uint64),
        ("pbi_start_tvusec", ctypes.c_uint64),
    ]


def _darwin_libsystem() -> Any | None:
    if sys.platform != "darwin":
        return None
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        lib.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
        lib.proc_pidinfo.restype = ctypes.c_int
        lib.proc_listchildpids.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        lib.proc_listchildpids.restype = ctypes.c_int
        lib.proc_listpids.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
        lib.proc_listpids.restype = ctypes.c_int
        lib.sysctl.argtypes = [
            ctypes.POINTER(ctypes.c_int), ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p, ctypes.c_size_t,
        ]
        lib.sysctl.restype = ctypes.c_int
        return lib
    except Exception:
        return None


def _darwin_bsdinfo_with_errno(pid: int, lib: Any | None = None) -> tuple[_DarwinProcBsdInfo | None, int]:
    if pid <= 0:
        return None, errno.ESRCH
    lobj = lib if lib is not None else _darwin_libsystem()
    if lobj is None:
        return None, 0
    info = _DarwinProcBsdInfo()
    try:
        ctypes.set_errno(0)
        rc = lobj.proc_pidinfo(int(pid), 3, 0, ctypes.byref(info), ctypes.sizeof(info))  # PROC_PIDTBSDINFO=3
        err = ctypes.get_errno()
        if rc == ctypes.sizeof(info) and int(info.pbi_pid) == int(pid):
            return info, 0
        return None, int(err)
    except Exception:
        return None, 0


def _darwin_bsdinfo(pid: int, lib: Any | None = None) -> _DarwinProcBsdInfo | None:
    info, _ = _darwin_bsdinfo_with_errno(pid, lib=lib)
    return info


def _pid_identity_and_state(pid: int) -> tuple[str | None, bool]:
    """Return `(start_identity, is_zombie_or_dead)` for `pid` to prevent PID-reuse kills and zombie hangs."""
    if pid <= 1:
        return None, True
    proc_stat = Path(f"/proc/{pid}/stat")
    if Path("/proc").is_dir():
        try:
            st = proc_stat.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None, True
        rp = st.rfind(")")
        if rp < 0:
            return None, False
        rest = st[rp + 2 :].split()
        state = rest[0] if rest else ""
        if state in ("Z", "X", "x"):
            return None, True
        start_tok = rest[19] if len(rest) > 19 else None
        return start_tok, False
    if sys.platform == "darwin":
        info, err = _darwin_bsdinfo_with_errno(pid)
        if info is None:
            # On macOS, proc_pidinfo(PROC_PIDTBSDINFO) returns 0 with errno=ESRCH for BOTH dead AND zombie processes
            # (whereas foreign-user live processes return errno=EPERM).
            if err == errno.ESRCH:
                return None, True
            if err == errno.EPERM:
                return None, False
            try:
                os.kill(pid, 0)
                return None, False
            except ProcessLookupError:
                return None, True
            except PermissionError:
                return None, False
            except OSError:
                return None, True
        if int(info.pbi_status) == 5:  # SZOMB
            return None, True
        return f"{int(info.pbi_start_tvsec)}:{int(info.pbi_start_tvusec)}", False
    return None, False


def _pid_alive(pid: int, *, expected_id: str | None = None) -> bool:
    """Return True if process `pid` is live (non-zombie) and still matches `expected_id` when known."""
    if pid <= 1:
        return False
    cur_id, is_dead = _pid_identity_and_state(pid)
    if is_dead:
        return False
    if expected_id is not None and cur_id is not None and cur_id != expected_id:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _parent_pid_of(pid: int, darwin_lib: Any | None = None) -> int | None:
    if pid <= 1:
        return None
    if Path("/proc").is_dir():
        try:
            st = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
            rp = st.rfind(")")
            if rp >= 0:
                rest = st[rp + 2 :].split()
                if len(rest) >= 2:
                    return int(rest[1])
        except (OSError, ValueError):
            return None
    if sys.platform == "darwin":
        info = _darwin_bsdinfo(pid, lib=darwin_lib)
        return int(info.pbi_ppid) if info is not None else None
    try:
        cp = subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)], capture_output=True, text=True, timeout=1.5)
        if cp.returncode == 0 and (s := (cp.stdout or "").strip()):
            return int(s)
    except Exception:
        pass
    return None


def _protected_pids_and_pgids() -> tuple[set[int], set[int]]:
    """Return `(protected_pids, protected_pgids)` covering self and the ENTIRE PPID ancestor chain up to PID 1."""
    me = os.getpid()
    prot_pids: set[int] = {0, 1, me}
    prot_pgids: set[int] = {0, 1}
    try:
        prot_pgids.add(os.getpgrp())
    except OSError:
        prot_pgids.add(me)
    pp = os.getppid()
    if pp > 1:
        prot_pids.add(pp)
    dlib = _darwin_libsystem()
    cur = pp if pp > 1 else me
    for _ in range(64):
        if cur <= 1:
            break
        prot_pids.add(cur)
        try:
            pg = os.getpgid(cur)
            if pg > 0:
                prot_pgids.add(pg)
        except OSError:
            pass
        nxt = _parent_pid_of(cur, darwin_lib=dlib)
        if nxt is None or nxt <= 1 or nxt in prot_pids:
            break
        cur = nxt
    return prot_pids, prot_pgids


def _protected_pids_and_pgid() -> tuple[set[int], int]:
    """Backward-compatible wrapper returning `(protected_pids, self_pgid)`."""
    prot_pids, _ = _protected_pids_and_pgids()
    try:
        self_pgid = os.getpgrp()
    except OSError:
        self_pgid = os.getpid()
    return prot_pids, self_pgid


def _collect_descendant_pids(root_pid: int) -> set[int]:
    """Walk the live PPID tree to collect all non-zombie descendant PIDs of `root_pid` (even across `setsid()`)."""
    if root_pid <= 1:
        return set()
    children: dict[int, list[int]] = {}
    proc_root = Path("/proc")
    if proc_root.is_dir():
        try:
            for ent in os.scandir(proc_root):
                if not ent.name.isdigit():
                    continue
                try:
                    st = Path(ent.path, "stat").read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                rp = st.rfind(")")
                if rp < 0:
                    continue
                rest = st[rp + 2 :].split()
                if len(rest) >= 2 and rest[0] not in ("Z", "X", "x"):
                    try:
                        pid = int(ent.name)
                        ppid = int(rest[1])
                        children.setdefault(ppid, []).append(pid)
                    except ValueError:
                        continue
        except OSError:
            pass
    elif sys.platform == "darwin":
        lib = _darwin_libsystem()
        if lib is not None:
            try:
                desc_d: set[int] = set()
                stack_d = [int(root_pid)]
                buf = (ctypes.c_int32 * 512)()
                while stack_d and len(desc_d) < 1024:
                    cur = stack_d.pop()
                    # NOTE: Darwin proc_listchildpids() returns PID count (NOT byte count).
                    npids = lib.proc_listchildpids(cur, buf, ctypes.sizeof(buf))
                    if npids > 0:
                        for i in range(min(len(buf), npids)):
                            cpid = int(buf[i])
                            if cpid > 1 and cpid != root_pid and cpid not in desc_d:
                                info = _darwin_bsdinfo(cpid, lib=lib)
                                if info is not None and int(info.pbi_status) == 5:
                                    continue
                                desc_d.add(cpid)
                                stack_d.append(cpid)
                return desc_d
            except Exception:
                pass
    if not proc_root.is_dir():
        try:
            cp = subprocess.run(
                ["ps", "-eo", "pid=,ppid="],
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            if cp.returncode == 0:
                for ln in (cp.stdout or "").splitlines():
                    parts = ln.split()
                    if len(parts) >= 2:
                        try:
                            pid, ppid = int(parts[0]), int(parts[1])
                            children.setdefault(ppid, []).append(pid)
                        except ValueError:
                            continue
        except Exception:
            pass
    desc: set[int] = set()
    stack = list(children.get(int(root_pid), ()))
    while stack:
        cur = stack.pop()
        if cur > 1 and cur not in desc and cur != root_pid:
            desc.add(cur)
            stack.extend(children.get(cur, ()))
    return desc


def _parse_darwin_procargs2_environ(raw: bytes) -> list[bytes]:
    """Extract ONLY `environ` NUL-delimited entries from XNU `KERN_PROCARGS2` (skipping `exec_path` and `argc` argv items)."""
    if len(raw) < 4:
        return []
    argc = struct.unpack_from("<i", raw, 0)[0]
    if argc < 0 or argc > 100_000:
        return []
    pos = raw.find(b"\x00", 4)
    if pos < 0:
        return []
    while pos < len(raw) and raw[pos] == 0:
        pos += 1
    for _ in range(argc):
        nul = raw.find(b"\x00", pos)
        if nul < 0:
            return []
        pos = nul + 1
    while pos < len(raw) and raw[pos] == 0:
        pos += 1
    envs: list[bytes] = []
    while pos < len(raw):
        nul = raw.find(b"\x00", pos)
        if nul < 0:
            item = raw[pos:]
            if item:
                envs.append(item)
            break
        item = raw[pos:nul]
        if not item:
            break
        envs.append(item)
        pos = nul + 1
    return envs


def _find_pids_with_env_tokens_checked(tokens: Iterable[str] | None) -> tuple[set[int], bool]:
    """Return `(matching_live_pids, inspection_ok)` for exact `_V3_STAGE_PROC_TOKEN` / `_V3_RUN_PROC_TOKEN` environ tags."""
    valid_toks = sorted({str(t).strip() for t in (tokens or ()) if str(t).strip() and len(str(t).strip()) >= 12})
    if not valid_toks:
        return set(), True
    prot_pids, _ = _protected_pids_and_pgids()
    needles_b = tuple(
        f"{var}={tok}".encode("utf-8")
        for tok in valid_toks
        for var in ("_V3_STAGE_PROC_TOKEN", "_V3_RUN_PROC_TOKEN")
    )
    needles_s = tuple(
        f"{var}={tok}"
        for tok in valid_toks
        for var in ("_V3_STAGE_PROC_TOKEN", "_V3_RUN_PROC_TOKEN")
    )
    hits: set[int] = set()
    proc_root = Path("/proc")
    if proc_root.is_dir():
        try:
            for ent in os.scandir(proc_root):
                if not ent.name.isdigit():
                    continue
                pid = int(ent.name)
                if pid in prot_pids:
                    continue
                _, is_dead = _pid_identity_and_state(pid)
                if is_dead:
                    continue
                try:
                    raw = Path(ent.path, "environ").read_bytes()
                except OSError:
                    continue
                if not raw:
                    continue
                env_items = raw.split(b"\x00")
                if any(nb in env_items for nb in needles_b):
                    hits.add(pid)
            return hits, True
        except OSError:
            return hits, False

    # macOS native libproc + sysctl(KERN_PROCARGS2) lookup (sized via KERN_ARGMAX; parses environ ONLY, never argv!)
    if sys.platform == "darwin":
        lib = _darwin_libsystem()
        if lib is None:
            return set(), False
        try:
            argmax = 1024 * 1024
            mib_am = (ctypes.c_int * 2)(1, 8)  # CTL_KERN=1, KERN_ARGMAX=8
            am_val = ctypes.c_int(0)
            am_sz = ctypes.c_size_t(ctypes.sizeof(am_val))
            if lib.sysctl(mib_am, 2, ctypes.byref(am_val), ctypes.byref(am_sz), None, 0) == 0 and am_val.value > 0:
                argmax = min(max(int(am_val.value), 262144), 2 * 1024 * 1024)
            nbytes_est = lib.proc_listpids(1, 0, None, 0)
            if nbytes_est <= 0:
                return set(), False
            pbuf = (ctypes.c_int32 * (nbytes_est // 4 + 64))()
            nbytes = lib.proc_listpids(1, 0, pbuf, ctypes.sizeof(pbuf))
            if nbytes < 0:
                return set(), False
            argbuf = ctypes.create_string_buffer(argmax)
            for i in range(max(0, nbytes // 4)):
                pid = int(pbuf[i])
                if pid <= 1 or pid in prot_pids:
                    continue
                info = _darwin_bsdinfo(pid, lib=lib)
                if info is not None and int(info.pbi_status) == 5:
                    continue
                mib = (ctypes.c_int * 3)(1, 49, pid)  # CTL_KERN=1, KERN_PROCARGS2=49
                sz = ctypes.c_size_t(len(argbuf))
                if lib.sysctl(mib, 3, argbuf, ctypes.byref(sz), None, 0) == 0 and sz.value >= 4:
                    env_items = _parse_darwin_procargs2_environ(argbuf.raw[: sz.value])
                    if any(nb in env_items for nb in needles_b):
                        hits.add(pid)
            return hits, True
        except Exception:
            return set(), False

    # Other POSIX fallback (never used on Linux or macOS)
    try:
        cp = subprocess.run(
            ["ps", "-E", "-e", "-ww", "-o", "pid=,command="],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if cp.returncode != 0:
            return set(), False
        for ln in (cp.stdout or "").splitlines():
            s = ln.lstrip()
            if not s:
                continue
            parts = s.split(None, 1)
            if len(parts) < 2:
                continue
            try:
                pid = int(parts[0])
            except ValueError:
                continue
            if pid in prot_pids:
                continue
            words = parts[1].split()
            if any(ns in words for ns in needles_s):
                hits.add(pid)
        return hits, True
    except Exception:
        return set(), False


def _find_pids_with_env_tokens(tokens: Iterable[str] | None) -> set[int]:
    """Find live processes whose environment carries any exact `_V3_STAGE_PROC_TOKEN` / `_V3_RUN_PROC_TOKEN` tag."""
    hits, _ = _find_pids_with_env_tokens_checked(tokens)
    return hits


def _safe_owned_pgids(live_targets: set[int], prot_pgids: set[int]) -> set[int]:
    """Return ONLY process-group IDs whose leader is ITSELF a verified target (never shared/ancestor groups)."""
    owned: set[int] = set()
    for pid in live_targets:
        try:
            pg = os.getpgid(pid)
            if pg > 1 and pg not in prot_pgids and pg in live_targets:
                owned.add(pg)
        except OSError:
            pass
    return owned


def reap_tagged_processes_detailed(tokens: Iterable[str], *, grace_s: float = 3.0) -> dict[str, Any]:
    """Terminate (SIGTERM -> SIGKILL) surviving tagged processes, returning confirmed exits, survivors & errors."""
    tok_set = {str(t).strip() for t in tokens if str(t).strip() and len(str(t).strip()) >= 12}
    if not tok_set:
        return {"reaped_pids": [], "surviving_pids": [], "signal_errors": [], "inspection_ok": True, "quiesced": True}
    prot_pids, prot_pgids = _protected_pids_and_pgids()
    raw_targets, insp_ok = _find_pids_with_env_tokens_checked(tok_set)
    targets = raw_targets - prot_pids
    if not targets:
        return {"reaped_pids": [], "surviving_pids": [], "signal_errors": [], "inspection_ok": insp_ok, "quiesced": insp_ok}

    tracked_ids: dict[int, str | None] = {p: _pid_identity_and_state(p)[0] for p in targets}
    sig_errors: list[str] = []

    def _signal_targets(live_set: set[int], sig: int) -> None:
        owned_pgs = _safe_owned_pgids(live_set, prot_pgids)
        for pg in sorted(owned_pgs):
            try:
                os.killpg(pg, sig)
            except ProcessLookupError:
                pass
            except OSError as exc:
                sig_errors.append(f"killpg({pg},{sig}): {exc}")
        for pid in sorted(live_set):
            if pid in prot_pids:
                continue
            exp_id = tracked_ids.get(pid)
            if not _pid_alive(pid, expected_id=exp_id):
                continue
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
            except OSError as exc:
                sig_errors.append(f"kill({pid},{sig}): {exc}")

    def _refresh_live() -> tuple[set[int], bool]:
        found, ok = _find_pids_with_env_tokens_checked(tok_set)
        found -= prot_pids
        for p in found:
            if p not in tracked_ids:
                tracked_ids[p] = _pid_identity_and_state(p)[0]
        still_tracked = {p for p, eid in tracked_ids.items() if p not in prot_pids and _pid_alive(p, expected_id=eid)}
        return (found | still_tracked) - prot_pids, ok

    _signal_targets(targets, signal.SIGTERM)
    t_end = time.monotonic() + max(0.2, float(grace_s))
    live_now: set[int] = set(targets)
    while time.monotonic() < t_end:
        live_now, ok_step = _refresh_live()
        insp_ok = insp_ok and ok_step
        if not live_now:
            break
        time.sleep(min(0.1, max(0.02, t_end - time.monotonic())))

    if live_now:
        live_now, ok_step = _refresh_live()
        insp_ok = insp_ok and ok_step
        if live_now:
            _signal_targets(live_now, signal.SIGKILL)
            t_kill = time.monotonic() + 2.0
            while time.monotonic() < t_kill:
                live_now, ok_k = _refresh_live()
                insp_ok = insp_ok and ok_k
                if not live_now:
                    break
                time.sleep(0.1)

    final_live, ok_final = _refresh_live()
    insp_ok = insp_ok and ok_final
    confirmed_reaped = sorted(p for p in tracked_ids if p not in final_live)
    surviving = sorted(final_live)
    return {
        "reaped_pids": confirmed_reaped,
        "surviving_pids": surviving,
        "signal_errors": sig_errors[:12],
        "inspection_ok": bool(insp_ok),
        "quiesced": bool(insp_ok and not surviving),
    }


def reap_tagged_processes(tokens: Iterable[str], *, grace_s: float = 3.0) -> list[int]:
    """Terminate (SIGTERM -> SIGKILL) surviving tagged processes; return ONLY confirmed-exited PIDs."""
    return list(reap_tagged_processes_detailed(tokens, grace_s=grace_s)["reaped_pids"])


def _terminate_pg(
    proc: subprocess.Popen[bytes],
    *,
    grace_s: float = 5.0,
    stage_token: str | None = None,
) -> None:
    """Terminate a process group AND any escaped/setsid descendants carrying `stage_token` (SIGTERM -> SIGKILL)."""
    pgid = proc.pid
    prot_pids, prot_pgids = _protected_pids_and_pgids()
    toks = {stage_token} if stage_token else set()
    # Snapshot descendants & tagged processes BEFORE killing leader (only walk PPID tree while leader is still alive)
    leader_alive = proc.poll() is None
    raw_desc = _collect_descendant_pids(pgid) if leader_alive else set()
    desc_pids = (raw_desc | _find_pids_with_env_tokens(toks)) - prot_pids
    desc_ids: dict[int, str | None] = {p: _pid_identity_and_state(p)[0] for p in desc_pids}

    if not leader_alive and not _pg_alive(pgid) and not desc_pids:
        return

    if pgid > 1 and pgid not in prot_pgids:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except OSError:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
    for epg in sorted(_safe_owned_pgids(desc_pids, prot_pgids | {pgid})):
        try:
            os.killpg(epg, signal.SIGTERM)
        except OSError:
            pass
    for pid in sorted(desc_pids):
        if _pid_alive(pid, expected_id=desc_ids.get(pid)):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass

    def _live_desc_now() -> set[int]:
        tagged = _find_pids_with_env_tokens(toks) - prot_pids
        for p in tagged:
            if p not in desc_ids:
                desc_ids[p] = _pid_identity_and_state(p)[0]
        still = {p for p, eid in desc_ids.items() if p not in prot_pids and _pid_alive(p, expected_id=eid)}
        return (still | tagged) - prot_pids

    # Wait up to grace_s for leader, main PGID, AND all escaped descendants to exit cleanly
    t_end = time.monotonic() + max(0.2, float(grace_s))
    next_scan = 0.0
    live_desc = set(desc_pids)
    while time.monotonic() < t_end:
        leader_done = proc.poll() is not None
        now_m = time.monotonic()
        if now_m >= next_scan:
            live_desc = _live_desc_now()
            next_scan = now_m + 0.15
        if leader_done and not _pg_alive(pgid) and not live_desc:
            return
        if not leader_done:
            try:
                proc.wait(timeout=min(0.1, max(0.01, t_end - time.monotonic())))
            except subprocess.TimeoutExpired:
                pass
        else:
            time.sleep(min(0.1, max(0.02, t_end - time.monotonic())))

    # Escalate SIGKILL to main process group + freshly-verified surviving escaped/setsid descendants
    extra_from_tree = _collect_descendant_pids(pgid) if proc.poll() is None else set()
    for p in extra_from_tree - prot_pids:
        if p not in desc_ids:
            desc_ids[p] = _pid_identity_and_state(p)[0]
    live_desc = _live_desc_now()
    if (proc.poll() is None or _pg_alive(pgid)) and pgid > 1 and pgid not in prot_pgids:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
    for epg in sorted(_safe_owned_pgids(live_desc, prot_pgids | {pgid})):
        try:
            os.killpg(epg, signal.SIGKILL)
        except OSError:
            pass
    for pid in sorted(live_desc):
        if _pid_alive(pid, expected_id=desc_ids.get(pid)):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    if proc.poll() is None:
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
    t_drain = time.monotonic() + 2.0
    while time.monotonic() < t_drain:
        rem_live = _live_desc_now()
        if not rem_live and not _pg_alive(pgid):
            break
        time.sleep(0.1)


def accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    """Return True if `fn` accepts keyword argument `name` (or **kwargs)."""
    try:
        sig = inspect.signature(fn)
        if name in sig.parameters:
            return True
        return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    except (TypeError, ValueError):
        return False


def detect_timeout_reason(lines: list[str], timed_out: bool) -> str | None:
    """Classify timeout reason from stream markers ('idle_stall' vs 'hard_timeout')."""
    if not timed_out:
        return None
    for ln in reversed(lines[-6:]):
        if "[v3] IDLE STALL TIMEOUT" in ln:
            return "idle_stall"
    return "hard_timeout"


def stream_popen(
    cmd: list[str],
    *,
    cwd: str,
    env: dict[str, str],
    log_path: Path,
    stdin_text: str | None = None,
    timeout_s: float | None = None,
    idle_timeout_s: float | None = None,
) -> tuple[int, list[str], bool]:
    """Run a CLI subprocess streaming stdout+stderr non-blockingly to log_path.

    Supports both:
      - `idle_timeout_s`: true stall/freeze watchdog (kills only when zero output arrives for N seconds)
      - `timeout_s`: optional hard wall-clock safety fuse (`None` = unlimited while streaming output)
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    now0 = time.monotonic()
    deadline = (now0 + float(timeout_s)) if (timeout_s is not None and float(timeout_s) > 0) else None
    idle_limit = float(idle_timeout_s) if (idle_timeout_s is not None and float(idle_timeout_s) > 0) else None
    last_activity = now0

    stage_token = f"v3stage_{os.getpid()}_{time.time_ns()}_{secrets.token_hex(4)}"
    sub_env = dict(env) if env is not None else dict(os.environ)
    sub_env["_V3_STAGE_PROC_TOKEN"] = stage_token

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        cwd=cwd,
        env=sub_env,
        start_new_session=True,
    )
    assert proc.stdout is not None
    out_fd = proc.stdout.fileno()
    os.set_blocking(out_fd, False)

    stdin_bytes = stdin_text.encode("utf-8") if stdin_text is not None else b""
    stdin_off = 0
    in_fd: int | None = None
    if proc.stdin is not None:
        if stdin_bytes:
            in_fd = proc.stdin.fileno()
            os.set_blocking(in_fd, False)
        else:
            try:
                proc.stdin.close()
            except Exception:
                pass

    lines: list[str] = []
    env_secrets = _extract_env_secrets(env if env is not None else dict(os.environ))
    buf = ""
    utf8_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    timed_out = False
    idle_stalled = False
    seen_result_at: float | None = None
    last_pg_cpu_map: dict[tuple[int, str], float] | None = _pg_cpu_map(proc.pid) if idle_limit is not None else None
    acc_cpu_delta: float = 0.0
    last_cpu_sample_at: float = now0
    sel = selectors.DefaultSelector()
    sel.register(out_fd, selectors.EVENT_READ, data="out")
    if in_fd is not None:
        sel.register(in_fd, selectors.EVENT_WRITE, data="in")

    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as lf:
            eof = False
            while not eof:
                now = time.monotonic()
                rem_hard = (deadline - now) if deadline is not None else None
                rem_idle = (last_activity + idle_limit - now) if idle_limit is not None else None
                if rem_hard is not None and rem_hard <= 0:
                    timed_out = True
                    break
                if rem_idle is not None and rem_idle <= 0:
                    curr_map = _pg_cpu_map(proc.pid)
                    if curr_map is not None:
                        acc_cpu_delta += _cpu_delta_since(last_pg_cpu_map, curr_map)
                        last_pg_cpu_map = curr_map
                    min_cpu_delta = min(0.5, max(0.05, 0.20 * idle_limit))
                    if curr_map is not None and acc_cpu_delta >= min_cpu_delta:
                        # Process group is actively burning CPU (robust across worker pool exits/restarts).
                        acc_cpu_delta = 0.0
                        last_cpu_sample_at = now
                        last_activity = now
                        rem_idle = idle_limit
                    else:
                        timed_out = True
                        idle_stalled = True
                        break
                elif idle_limit is not None and (now - last_cpu_sample_at) >= min(10.0, max(0.25, idle_limit / 3.0)):
                    curr_map = _pg_cpu_map(proc.pid)
                    if curr_map is not None:
                        acc_cpu_delta += _cpu_delta_since(last_pg_cpu_map, curr_map)
                        last_pg_cpu_map = curr_map
                    last_cpu_sample_at = now
                if seen_result_at is not None and (now - seen_result_at) > 15.0:
                    break
                wait_candidates = [0.25]
                if rem_hard is not None:
                    wait_candidates.append(rem_hard)
                if rem_idle is not None:
                    wait_candidates.append(rem_idle)
                wait_s = min(wait_candidates)
                events = sel.select(timeout=max(0.01, wait_s))
                for key, _mask in events:
                    if key.data == "in" and in_fd is not None and proc.stdin is not None:
                        try:
                            written = os.write(in_fd, stdin_bytes[stdin_off : stdin_off + 65536])
                            stdin_off += written
                        except (BrokenPipeError, OSError):
                            stdin_off = len(stdin_bytes)
                        if stdin_off >= len(stdin_bytes):
                            try:
                                sel.unregister(in_fd)
                            except Exception:
                                pass
                            try:
                                proc.stdin.close()
                            except Exception:
                                pass
                            in_fd = None
                    elif key.data == "out":
                        try:
                            chunk = os.read(out_fd, 65536)
                        except BlockingIOError:
                            continue
                        except OSError:
                            chunk = b""
                        if not chunk:
                            eof = True
                            break
                        last_activity = time.monotonic()
                        acc_cpu_delta = 0.0
                        if idle_limit is not None and (last_activity - last_cpu_sample_at) >= 10.0:
                            c_now = _pg_cpu_map(proc.pid)
                            if c_now is not None:
                                last_pg_cpu_map = c_now
                                last_cpu_sample_at = last_activity
                        text = utf8_dec.decode(chunk, final=False)
                        buf += text
                        while "\n" in buf:
                            ln, buf = buf.split("\n", 1)
                            full_ln = redact_secrets(ln + "\n", _env_secrets=env_secrets)
                            lf.write(full_ln)
                            lines.append(full_ln)
                            if '"type":"result"' in full_ln or '"type": "result"' in full_ln:
                                seen_result_at = time.monotonic()
                if not events and proc.poll() is not None:
                    # Drain any remaining buffered bytes after child exit
                    try:
                        chunk = os.read(out_fd, 65536)
                    except (BlockingIOError, OSError):
                        chunk = b""
                    if chunk:
                        last_activity = time.monotonic()
                        buf += utf8_dec.decode(chunk, final=False)
                    else:
                        break
            tail_txt = utf8_dec.decode(b"", final=True)
            if tail_txt:
                buf += tail_txt
            if buf:
                safe_buf = redact_secrets(buf, _env_secrets=env_secrets)
                lf.write(safe_buf)
                lines.append(safe_buf)
            if timed_out:
                if idle_stalled:
                    marker = (
                        f"\n[v3] IDLE STALL TIMEOUT after {idle_limit:.0f}s without output; "
                        f"terminating process group gracefully\n"
                    )
                else:
                    marker = f"\n[v3] TIMEOUT after {timeout_s}s; terminating process group gracefully\n"
                lf.write(marker)
                lines.append(marker)
            if timed_out or proc.poll() is None or _pg_alive(proc.pid):
                _terminate_pg(proc, stage_token=stage_token)
    finally:
        sel.close()
        _terminate_pg(proc, stage_token=stage_token)
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass

    rc = proc.returncode if proc.returncode is not None else (124 if timed_out else 0)
    return rc, lines, timed_out
