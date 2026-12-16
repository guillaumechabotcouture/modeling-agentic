"""Code that runs on the cloud VMs (uploaded with client.upload_file, so it
imports nothing from this repo at module level).

The agent VM runs one pipeline run (`run_to_disk`), stores it, and shuts the
cluster down once every run of the launch is in storage. The keeper VM holds
the compute pool's autoscaler (`keeper_task`). The small `*_side` functions
are called with client.run by `run_cluster` (status, collect, sign).
"""
from __future__ import annotations

MAX_RETURN_FILE = 50 * 2**20
CODEX_VERSION = "0.163.0"
WORK = "/tmp/ab"
LIVE_STATES = ("running", "ready", "pending", "starting", "scaling")
# The IDM Coiled default workspace (non-sensitive; never the prod subscription). The launcher and
# the VM jobs read it from here (cloud/run_cluster.py self-test RC60f).
WORKSPACE = "idm-coiled-idmad-r2"


def ensure_bwrap(run=None, which=None, platform=None) -> str:
    """Best effort: install bubblewrap, which the v2 derivation sandbox needs (scripts/pipeline.py sandbox_kind;
    docs/design/v2-derived-inputs.md §7). The Coiled image has passwordless sudo and setpriv but no bwrap. Tries
    `sudo -n apt-get install -y bubblewrap`, then again after `apt-get update`. Returns a one-line note for the
    run's notes and never raises: without bwrap, a derivation that must run fails closed (derivation_unsandboxed),
    and a run past sign-off only checks hashes. `run`/`which`/`platform` are for the self-test."""
    import shutil
    import subprocess
    import sys
    run = run or subprocess.run
    which = which or shutil.which
    platform = platform or sys.platform
    if not platform.startswith("linux"):
        return f"bwrap: not Linux ({platform}); no install"
    if which("bwrap"):
        return "bwrap: present"
    if not which("sudo"):
        return "bwrap: missing and no sudo; derivations that must run will fail closed"

    def sh(*cmd):
        try:
            return run(["sudo", "-n", *cmd], capture_output=True, text=True, timeout=600).returncode
        except Exception as e:  # noqa: BLE001 -- best effort
            return f"{type(e).__name__}"
    rc = sh("apt-get", "install", "-y", "bubblewrap")
    if rc != 0:
        sh("apt-get", "update")
        rc = sh("apt-get", "install", "-y", "bubblewrap")
    if rc == 0 and which("bwrap"):
        return "bwrap: installed"
    return f"bwrap: install failed ({rc}); derivations that must run will fail closed"


def prepare_burst_worker(paths: list[str] | tuple[str, ...] = ()) -> dict:
    """Prepare a Coiled burst worker: install bubblewrap and ensure bundle staging directories exist & are writable.

    `scripts/compute_worker.py` extracts run/repo bundles at their absolute paths so `task_sha`, `job_sha`, and
    sandbox mount paths match the client identically whether the client is macOS (`/Users/...`), Docker (`/opt/...`),
    or another Coiled VM (`/tmp/...`). Never touches sensitive system roots or live `metadata.json` directories.
    """
    import os
    import shutil
    import subprocess
    bwrap = ensure_bwrap()
    uid, gid = os.getuid(), os.getgid()
    blocked = {"/", "/bin", "/boot", "/dev", "/etc", "/lib", "/lib64", "/proc", "/root", "/run", "/sbin", "/sys", "/usr", "/var"}
    has_sudo = bool(shutil.which("sudo"))
    out_paths: dict[str, str] = {}
    for raw in paths or ():
        p = os.path.normpath(str(raw or ""))
        if not p.startswith("/") or p in blocked or any(p.startswith(b + "/") for b in blocked if b != "/"):
            out_paths[p] = "skipped:blocked"
            continue
        if os.path.isdir(p) and os.access(p, os.W_OK):
            out_paths[p] = "writable"
            continue
        if os.path.exists(os.path.join(p, "metadata.json")):
            out_paths[p] = "skipped:live_run"
            continue
        try:
            os.makedirs(p, mode=0o755, exist_ok=True)
            if os.access(p, os.W_OK):
                out_paths[p] = "created"
                continue
        except OSError:
            pass
        if has_sudo:
            try:
                subprocess.run(["sudo", "-n", "mkdir", "-p", p], capture_output=True, text=True, timeout=30, check=True)
                subprocess.run(["sudo", "-n", "chown", f"{uid}:{gid}", p], capture_output=True, text=True, timeout=30, check=True)
                # Ensure ancestor dirs created under / have 0755 traversal bits so bwrap can walk them.
                cur = os.path.dirname(p)
                while cur and cur != "/" and cur not in blocked:
                    subprocess.run(["sudo", "-n", "chmod", "0755", cur], capture_output=True, text=True, timeout=15)
                    cur = os.path.dirname(cur)
                out_paths[p] = "created_sudo"
            except Exception as e:  # noqa: BLE001
                out_paths[p] = f"error:{type(e).__name__}"
        else:
            out_paths[p] = "unwritable:no_sudo"
    return {"bwrap": bwrap, "paths": out_paths}


def make_burst_prep_plugin(paths: list[str] | tuple[str, ...]):
    """Build an idempotent Dask WorkerPlugin that runs `prepare_burst_worker(paths)` on every current and future worker."""
    from distributed.diagnostics.plugin import WorkerPlugin

    prep_paths = tuple(str(p) for p in (paths or ()))

    class _BurstWorkerPrepPlugin(WorkerPlugin):
        name = "ma-burst-worker-prep"
        idempotent = True

        def __init__(self, target_paths):
            self.target_paths = tuple(target_paths)

        def setup(self, worker):
            res = prepare_burst_worker(self.target_paths)
            try:
                worker._ma_burst_prep = res
            except Exception:  # noqa: BLE001
                pass

        def teardown(self, worker):
            return None

    return _BurstWorkerPrepPlugin(prep_paths)


def _run_main(cmd, cwd, env, log, timeout_s=None):
    """main.py in its own process group; past `timeout_s` the group is killed and "timeout" returned (a smoke's
    cloud-side bound), else the exit code."""
    import os, signal, subprocess
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        return proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        proc.wait()
        return "timeout"


def _hold(d, hold_s, sleep=None, clock=None):
    """Hold the results on disk for `collect` (the VM stays busy) until collected or `hold_s` has passed."""
    import os, time
    sleep, clock = sleep or time.sleep, clock or time.time
    t_end = clock() + hold_s
    while clock() < t_end and not os.path.exists(f"{d}/collected"):
        sleep(30)


def run_job_impl(label, code, question, flags, anthropic_key, openai_key, max_rounds=8, max_sessions=5,
                 timeout_s=None, on_start=None, launch_id=None):
    """Unpack the code, run main.py (killed past `timeout_s`), return the run directory as a tarball.
    `on_start(work)` is called once the work dir is unpacked, just before main.py starts (the checkpoint thread).
    main.py is told the label and launch ($MA_RUN_LABEL, $MA_LAUNCH_ID): its run dir and stored blob carry them, so
    replicates started in the same second never share either (baseline hb3 §5.1)."""
    import glob, io, json, os, shutil, subprocess, sys, tarfile, time, urllib.request, uuid
    work = f"{WORK}/{label}"
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    with tarfile.open(fileobj=io.BytesIO(code), mode="r:gz") as tf:
        if hasattr(tarfile, "data_filter"):
            tf.extractall(work, filter="data")
        else:
            root_r = os.path.realpath(work)
            for m in tf.getmembers():
                if m.issym() or m.islnk() or m.isdev() or m.isfifo() or os.path.isabs(m.name) or ".." in m.name.split("/"):
                    raise ValueError(f"Unsafe tar member: {m.name!r}")
                dst = os.path.realpath(os.path.join(root_r, m.name))
                if dst != root_r and not dst.startswith(root_r + os.sep):
                    raise ValueError(f"Tar path traversal rejected: {m.name!r}")
            tf.extractall(work)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "OPENAI", "AZ_", "AZURE_"))}
    env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env.get("PATH", "/usr/bin:/bin")
    env["ANTHROPIC_API_KEY"] = anthropic_key
    env["MA_RUN_LABEL"] = str(label)
    if launch_id:
        env["MA_LAUNCH_ID"] = str(launch_id)
    else:
        env.pop("MA_LAUNCH_ID", None)
    # Phase 50 α: this fresh VM's work dir is the launch archive (no evals/, no .git), the only
    # place main.py lets an eval-suite question run (scripts/lib/eval_paths.py).
    env["MA_EVAL_ISOLATED"] = "cloud-worker"
    notes = [ensure_bwrap()]          # the v2 derivation sandbox (best effort; never fails the run)
    if openai_key:   # Codex CLI for the cross-model critic
        arch = "x86_64" if os.uname().machine in ("x86_64", "amd64") else "aarch64"
        url = (f"https://github.com/openai/codex/releases/download/rust-v{CODEX_VERSION}/"
               f"codex-{arch}-unknown-linux-musl.tar.gz")
        bin_home = os.path.expanduser("~/.local/bin")
        os.makedirs(bin_home, exist_ok=True)
        try:
            data = urllib.request.urlopen(url, timeout=120).read()
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
                member = next(m for m in t.getmembers() if m.isfile() and "codex" in os.path.basename(m.name))
                with open(os.path.join(bin_home, "codex"), "wb") as f:
                    f.write(t.extractfile(member).read())
            os.chmod(os.path.join(bin_home, "codex"), 0o755)
            env["PATH"] = bin_home + os.pathsep + env["PATH"]
            os.makedirs(os.path.expanduser("~/.codex"), exist_ok=True)
            with open(os.path.expanduser("~/.codex/config.toml"), "w") as f:
                f.write('model = "gpt-6.1-sol"\nmodel_reasoning_effort = "xhigh"\n')
            r = subprocess.run(["codex", "login", "--with-api-key"], input=openai_key, text=True,
                               capture_output=True, env=env, timeout=120)
            notes.append(f"codex login rc={r.returncode} {(r.stdout + r.stderr).strip()[:120]}")
        except Exception as e:  # noqa: BLE001 — the cross-model critic reports UNAVAILABLE; the run continues
            notes.append(f"codex setup failed: {type(e).__name__}: {e}")
    t0 = time.time()
    log_path = os.path.join(work, "run.log")
    with open(log_path, "w") as log:
        if on_start is not None:
            try:
                on_start(work)
            except Exception as e:  # noqa: BLE001 -- checkpoints never stop the run
                notes.append(f"checkpoints not started: {type(e).__name__}: {e}"[:200])
        returncode = _run_main([sys.executable, "main.py", question, "--max-rounds", str(max_rounds),
                                "--max-sessions", str(max_sessions), *flags], work, env, log, timeout_s)
    runs = sorted(glob.glob(os.path.join(work, "runs", "*")), key=os.path.getmtime)
    # v2 autonomy 1E-i: the tarball is written to disk (it was built in memory and returned as bytes), and large
    # files are left out only when main.py's verified store has them: after a failed store this tarball, held for
    # `collect`, is the only copy that leaves the VM.
    stored = None
    try:
        if runs and _receipt_ok(returncode):
            stored = _meta_stored(json.load(open(os.path.join(runs[-1], "metadata.json"))))
    except (OSError, ValueError, AttributeError):
        stored = None
    skipped, tar = [], os.path.join(work, "result.tar.gz")
    # a fresh staging name (nothing an agent left in the work dir is written through); the final rename replaces
    # a link at result.tar.gz itself
    tmp = os.path.join(work, f".result.{uuid.uuid4().hex}.tmp")
    for skip_large in ((True,) if stored else (False, True)):
        del skipped[:]
        try:
            with tarfile.open(tmp, mode="w:gz") as t:
                if runs:
                    for root, _, files in os.walk(runs[-1]):
                        for fn in files:
                            p = os.path.join(root, fn)
                            # left out: stored, or no room for them; a link to a large file always (as before:
                            # the collector's extraction refuses a link that leaves the run)
                            try:
                                size = os.path.getsize(p)
                            except OSError:        # a link whose target is gone: archived as the link it is
                                size = 0
                            if (skip_large or os.path.islink(p)) and size > MAX_RETURN_FILE:
                                skipped.append((os.path.relpath(p, work), size))
                                continue
                            t.add(p, arcname=os.path.relpath(p, work))
                t.add(log_path, arcname="run.log")
            break
        except OSError as e:
            # Codex 1E-i round 1: no room for the complete tarball must not end the task before result.json and
            # the hold: a tarball without the large files is written instead (the run dir stays on this VM).
            if skip_large:
                if os.path.exists(tmp):
                    os.remove(tmp)
                raise
            notes.append(f"the complete tarball could not be written ({type(e).__name__}: {e}); large files are "
                         f"left out of it and exist only in the run dir on this VM"[:300])
    os.replace(tmp, tar)
    # 1E-ii: large files of the run that are neither in main.py's store nor in this tarball (it was too large for
    # the disk): `collect` keeps the label pending for them. A link to a large file is not the run's own data.
    unstored = [] if stored else [x for x in skipped if not os.path.islink(os.path.join(work, x[0]))]
    return {"label": label, "exit_code": returncode, "duration_s": round(time.time() - t0),
            "run_dir": os.path.basename(runs[-1]) if runs else None, "skipped_large_files": skipped,
            "unstored_large_files": unstored,
            "notes": notes, "tarball": tar}


# F6 run checkpoints (2026-11-11: a v2 preview stopped at its credit cap after 3 h; main.py stores the run only when
# it ends, so its engine batches were lost). While main.py runs, the agent VM uploads its run dir every
# checkpoint_minutes; `run_cluster.py <cfg> checkpoint` fetches the latest (module doc there: how to resume from it).
# Codex round 1: immutable generations behind a pointer, a disk check, and requests that never block a worker.
CHECKPOINT_POLL_S = 10.0
CKDIR = ".checkpoint"        # in the label's work dir, beside runs/: never inside the run dir it archives
DISK_FACTOR, DISK_SPARE = 2.2, 2 * 2**30   # disk_needed: 2.2 x (largest file + run dir) + run.log + 2 GB
REQUEST_RETRY_S, MAX_REQUEST_TRIES = 30.0, 10


def checkpoint_pointer(prefix, launch_id, label):
    """The small record naming a label's latest complete generation (under the launch that wrote it)."""
    return f"outputs/{prefix}/launch_{launch_id}/checkpoint_{label}.json"


def checkpoint_blobs(prefix, launch_id, label, gen):
    """(tarball, record) of generation `gen`: written once, never overwritten."""
    base = f"outputs/{prefix}/launch_{launch_id}/checkpoint_{label}_g{gen}"
    return base + ".tar.gz", base + ".json"


def newest_complete(store, prefix, launch_id, label, names, account, read_json):
    """(generation, record) of the newest generation among the listed `names` whose tarball's sha256, hashed as it
    streams (store.sha256_blob: never read whole, never written to disk), equals its record's; (None, None) when
    there is none. Used when no pointer exists, by the uploader and by `checkpoint` (Codex rounds 3 and 4)."""
    import re
    stem = checkpoint_pointer(prefix, launch_id, label)[:-len(".json")]
    gens = {int(m.group(1)) for n in names for m in [re.match(re.escape(stem) + r"_g(\d+)\.(tar\.gz|json)$", n)] if m}
    for k in sorted(gens, reverse=True):
        tar_b, json_b = checkpoint_blobs(prefix, launch_id, label, k)
        rec = read_json(json_b) if json_b in names and tar_b in names else None
        if not (isinstance(rec, dict) and rec.get("sha256")):
            continue
        try:
            if store.sha256_blob(tar_b, account) == rec["sha256"]:
                return k, rec
        except Exception:  # noqa: BLE001 -- unreadable: not complete
            continue
    return None, None


def archive_summary(tgz):
    """run_state.json's state and round, and the engine batches (a results file with its `.summary.json`, or the
    `.partial.jsonl` journal of an interrupted one, scripts/compute.py) with their ok rows, read from the archive
    itself: the record describes what was archived, never the live run dir (Codex round 1 P1-1)."""
    import json, tarfile
    out = {"run_state": None, "cached_batches": 0, "cached_rows": 0}
    with tarfile.open(tgz, mode="r:gz") as t:
        members = [m for m in t.getmembers() if m.isfile()]
        names = {m.name for m in members}
        outs = {m.name[:-len(".partial.jsonl")] for m in members if m.name.endswith(".partial.jsonl")}
        outs |= {m.name[:-len(".summary.json")] for m in members
                 if m.name.endswith(".summary.json") and m.name[:-len(".summary.json")] in names}
        for m in members:
            if m.name.count("/") == 2 and m.name.endswith("/run_state.json"):
                try:
                    st = json.load(t.extractfile(m))
                    out["run_state"] = {"state": st.get("state"), "round": st.get("round")}
                except (ValueError, AttributeError):
                    pass
            elif m.name in outs or (m.name.endswith(".partial.jsonl") and m.name[:-len(".partial.jsonl")] in outs):
                out["cached_rows"] += sum(1 for ln in t.extractfile(m) if b'"ok": true' in ln)
    out["cached_batches"] = len(outs)
    return out


class TornCapture(RuntimeError):
    """run_state.json changed while the run dir was being archived: the files may come from two stages."""


def _sha_file(path):
    """A file's sha256, read block by block."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def _sha_or_none(path):
    try:
        return _sha_file(path)
    except OSError:
        return None


def _member_sha(tgz, name):
    import hashlib, tarfile
    with tarfile.open(tgz, mode="r:gz") as t:
        try:
            f = t.extractfile(name)
        except KeyError:
            return None
        return hashlib.sha256(f.read()).hexdigest() if f else None


def build_checkpoint(work, run_dir, out_path, store, secrets=()):
    """The run dir as runs/<RUN>/... plus run.log, streamed to `out_path` through a temporary file (results_store
    write_archive: no _truth/, no credential files, no links, secrets redacted). Returns its record."""
    import os, time
    tmp = out_path + ".tmp"
    log = os.path.join(work, "run.log")
    arc = os.path.join("runs", os.path.basename(run_dir))
    try:
        before = _sha_or_none(os.path.join(run_dir, "run_state.json"))
        skipped = store.write_archive(run_dir, arc, tmp, list(secrets),
                                      extra=[(log, "run.log")] if os.path.exists(log) else [], base=work)
        after = _sha_or_none(os.path.join(run_dir, "run_state.json"))
        archived = _member_sha(tmp, f"{arc}/run_state.json")
        if not before == after == archived:      # Codex round 4: a stage moved on while the files were copied
            raise TornCapture(f"run_state.json changed during the capture ({str(before)[:8]} -> {str(after)[:8]}, "
                              f"archived {str(archived)[:8]})")
        os.replace(tmp, out_path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "epoch": time.time(),
            "run_dir": os.path.basename(run_dir), "bytes": os.path.getsize(out_path),
            "sha256": store.sha256_file(out_path), "skipped": skipped[:50], **archive_summary(out_path)}


def disk_needed(run_dir, log=None):
    """Free bytes a checkpoint needs while it is built (Codex round 2): the archive being written (up to the run
    dir's size, incompressible data does not shrink) beside the temporary copy of the file being added (up to the
    largest), with a 2.2 margin on both, plus DISK_SPARE for the run itself. run.log is archived the same way (a
    copy, then its compressed bytes), so it counts as one of the files (Codex round 3)."""
    import os
    sizes = []
    for dp, _, fns in os.walk(run_dir):
        for fn in fns:
            try:
                sizes.append(os.lstat(os.path.join(dp, fn)).st_size)
            except OSError:
                continue
    if log and os.path.exists(log):
        sizes.append(os.lstat(log).st_size)
    return DISK_FACTOR * (max(sizes, default=0) + sum(sizes)) + DISK_SPARE


class Checkpointer:
    """Uploads a checkpoint of the label's run dir every `interval_s` while main.py runs, and on request
    (checkpoint_now_side files one). Each checkpoint is a new generation (tarball, record), numbered after every
    generation already in storage for this launch and label (a checkpointer recreated on a lost work dir never
    reuses a name), written once; then the pointer names it, with the one it replaces as `previous`. Only after
    that are generations older than both deleted. One upload at a time: a checkpoint due while the previous one
    uploads is skipped. A request stays pending until a checkpoint that starts after it is stored: a skip (busy, no
    run dir, disk) or a failure keeps it, retried after `retry_s`, at most MAX_REQUEST_TRIES times. A checkpoint
    needs disk_needed() free bytes, else it is skipped. Every failure is logged (<work>/.checkpoint/checkpoint.log)
    and never raised; partial and local archives are removed."""

    def __init__(self, label, work, prefix, launch_id, account, store, interval_s, secrets=(),
                 poll_s=CHECKPOINT_POLL_S, log=None, free_bytes=None, retry_s=REQUEST_RETRY_S):
        import os, threading, time
        self.label, self.work, self.account, self.store = label, work, account, store
        self.interval_s, self.poll_s, self.secrets, self.print = float(interval_s), poll_s, list(secrets), log or print
        self.prefix, self.launch_id, self.dir = prefix, launch_id, os.path.join(work, CKDIR)
        self.free_bytes = free_bytes or (lambda p: __import__("shutil").disk_usage(p).free)
        self.done = self.failed = self.skipped = 0
        self.gen, self.pending, self.retry_s, self._retry_at = 0, {}, retry_s, 0.0
        self.torn, self._torn_retry, self._torn_streak = 0, False, 0
        self._ok_gen = self._ok_at = self._err = None
        self._slock = threading.Lock()       # one status snapshot written at a time, so an older one never lands last
        self._busy, self._stop, self._thread, self._up = threading.Lock(), threading.Event(), None, None
        self._plock = threading.Lock()
        self._last = time.time()

    def log(self, msg):
        import os, time
        line = f"{time.strftime('%F %T')} checkpoint {self.label}: {msg}"
        try:
            os.makedirs(self.dir, exist_ok=True)
            with open(os.path.join(self.dir, "checkpoint.log"), "a") as f:
                f.write(line + "\n")
            self.print(line)
        except Exception:  # noqa: BLE001 -- logging never stops the run
            pass

    def health(self, outcome):
        """The counters, the last generation stored and when, and the last failure since then."""
        import time
        return {"label": self.label, "launch_id": self.launch_id, "interval_s": self.interval_s,
                "done": self.done, "failed": self.failed, "skipped": self.skipped, "torn": self.torn,
                "generation": self._ok_gen, "last_ok_epoch": self._ok_at, "last_error": self._err,
                "last_outcome": outcome, "updated_epoch": time.time()}

    def _status(self, outcome):
        """Checkpoint health for run health checks, rewritten after every attempt (<work>/.checkpoint/status.json,
        atomic)."""
        import json
        try:
            from lib import safe_io          # the shipped tree's scripts/ is on the path (run_to_disk)
            with self._slock:
                safe_io.write_nofollow(self.dir, "status.json", json.dumps(self.health(outcome), indent=1).encode(),
                                       atomic=True)
        except Exception as e:  # noqa: BLE001 -- the record never stops a checkpoint or the run
            self.log(f"status.json not written: {type(e).__name__}: {e}"[:200])

    def start(self):
        import os, threading
        os.makedirs(self.dir, exist_ok=True)
        open(os.path.join(self.dir, "active"), "w").write(str(self.interval_s))
        self._thread = threading.Thread(target=self._loop, daemon=True, name=f"ma-checkpoint-{self.label}")
        self._thread.start()

    def stop(self, timeout_s=5.0):
        """Stop the timer; an upload in flight is left to finish in the background (main.py's own store follows)."""
        import os
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout_s)
        try:
            os.remove(os.path.join(self.dir, "active"))
        except OSError:
            pass

    def wait_idle(self, timeout_s):
        if self._up is not None:
            self._up.join(timeout_s)

    def _requests(self):
        """Move filed requests (request_<token>) into the pending set."""
        import glob, json, os
        for p in glob.glob(os.path.join(self.dir, "request_*")):
            try:
                r = json.load(open(p))
                os.remove(p)
            except (OSError, ValueError):
                continue
            with self._plock:
                self.pending[str(r.get("token"))] = (float(r.get("epoch") or 0), 0)    # (epoch, tries)

    def _requeue(self, tokens, why):
        """A checkpoint that was skipped or failed keeps its requests: each counts its own tries and is retried after
        retry_s; one past MAX_REQUEST_TRIES is dropped alone (Codex round 3)."""
        import time
        if not tokens:
            return
        with self._plock:
            dropped = []
            for k, (epoch, tries) in tokens.items():
                if tries + 1 >= MAX_REQUEST_TRIES:
                    dropped.append(k)
                else:
                    self.pending.setdefault(k, (epoch, tries + 1))
            if dropped:
                self.log(f"requests {dropped} dropped after {MAX_REQUEST_TRIES} tries ({why})")
            if self.pending:
                self._retry_at = time.time() + self.retry_s

    def _loop(self):
        import time
        while not self._stop.wait(self.poll_s):
            try:
                self._requests()
                if self.pending and time.time() >= self._retry_at:
                    self.trigger("request")
                elif self._torn_retry:
                    self._torn_retry = False
                    self.trigger("retry after a torn capture")
                elif time.time() - self._last >= self.interval_s:
                    self.trigger("interval")
            except Exception as e:  # noqa: BLE001
                self.log(f"timer error: {type(e).__name__}: {e}")

    def trigger(self, why) -> bool:
        """Start one checkpoint on its own thread, taking every pending request (it starts after all of them);
        False (skipped) while the previous one is uploading: pending requests then stay pending."""
        import threading, time
        if not self._busy.acquire(blocking=False):
            self.skipped += 1
            self.log(f"{why}: skipped, the previous checkpoint is still uploading")
            return False             # the skip is counted in the status the upload in flight writes when it ends
        with self._plock:
            tokens, self.pending = dict(self.pending), {}
        started = self._last = time.time()
        self._up = threading.Thread(target=self._upload, args=(why, tokens, started), daemon=True)
        self._up.start()
        return True

    def _stored(self):
        """(the pointer or None, the generation numbers stored) for this launch and label. A listing that fails, or a
        pointer that is listed but cannot be read, raise: nothing is numbered or deleted on a guess. With no pointer
        (a VM lost before its first was published), the newest complete generation (its tarball matches its
        record's sha256) stands in for it (Codex round 3)."""
        import re
        ptr_blob = checkpoint_pointer(self.prefix, self.launch_id, self.label)
        stem = ptr_blob[:-len(".json")]
        names = {b["name"] for b in self.store.list_blobs(stem, self.account)}
        gens = {int(m.group(1)) for n in names for m in [re.match(re.escape(stem) + r"_g(\d+)\.(tar\.gz|json)$", n)] if m}
        if ptr_blob in names:
            ptr = self._read_json(ptr_blob)
            if not isinstance(ptr, dict):
                raise RuntimeError(f"the pointer {ptr_blob} is stored but cannot be read")
            return ptr, gens
        k, _ = newest_complete(self.store, self.prefix, self.launch_id, self.label, names, self.account,
                               self._read_json)
        if k is not None:
            self.log(f"no pointer: generation {k} is the newest complete one, adopted as the base")
            return {"generation": k, "previous": None}, gens
        return None, gens

    def _read_json(self, blob):
        import json, os
        p = os.path.join(self.dir, "read.json.tmp")
        try:
            self.store.download(blob, p, self.account)
            return json.load(open(p))
        except Exception:  # noqa: BLE001 -- the caller decides what an unreadable record means
            return None
        finally:
            if os.path.exists(p):
                os.remove(p)

    def _upload(self, why, tokens, started):
        import glob, json, os, time
        tgz = rp = None
        blobs, outcome = (), "skipped"
        try:
            runs = sorted(glob.glob(os.path.join(self.work, "runs", "*")), key=os.path.getmtime)
            if not runs:
                self.log(f"{why}: no run dir yet")
                return self._requeue(tokens, "no run dir")
            os.makedirs(self.dir, exist_ok=True)
            need, free = disk_needed(runs[-1], os.path.join(self.work, "run.log")), self.free_bytes(self.dir)
            if free < need:
                self.log(f"{why}: skipped, free space {free / 2**30:.1f} GB < {need / 2**30:.1f} GB needed")
                return self._requeue(tokens, "disk")
            ptr, gens = self._stored()
            prev = (ptr or {}).get("generation")
            g = self.gen = max([self.gen, *gens, prev or 0, (ptr or {}).get("previous") or 0]) + 1
            blobs = checkpoint_blobs(self.prefix, self.launch_id, self.label, g)
            tgz, rp = os.path.join(self.dir, f"checkpoint_g{g}.tar.gz"), os.path.join(self.dir, f"checkpoint_g{g}.json.tmp")
            rec = build_checkpoint(self.work, runs[-1], tgz, self.store, self.secrets)
            rec.update({"label": self.label, "launch_id": self.launch_id, "generation": g, "previous": prev,
                        "blob": blobs[0], "why": why, "requests": sorted(tokens), "started_epoch": started})
            self.store.upload_file(tgz, blobs[0], self.account)
            json.dump(rec, open(rp, "w"), indent=1)
            self.store.upload_file(rp, blobs[1], self.account)
            blobs = ()      # Codex round 3: from here the pointer may name g (even if its read-back fails): kept
            self.store.upload_file(rp, checkpoint_pointer(self.prefix, self.launch_id, self.label), self.account)
            self.done += 1
            self.log(f"{why}: generation {g} stored, {rec['bytes']} bytes, {rec['cached_batches']} cached batches, "
                     f"state {rec['run_state']} -> {rec['blob']}")
            if prev:                                     # the new pointer names g and prev: only older ones go
                for k in sorted(x for x in gens if x < min(g, prev)):
                    self._delete(checkpoint_blobs(self.prefix, self.launch_id, self.label, k))
            os.replace(rp, os.path.join(self.dir, "checkpoint.json"))
            self._torn_streak = 0
            self._ok_gen, self._ok_at, self._err, outcome = g, time.time(), None, "stored"
        except TornCapture as e:   # never uploaded; one retry on the next tick, then the next interval
            self.torn += 1
            outcome = "torn capture"
            self._torn_streak += 1
            self._torn_retry = self._torn_streak == 1
            self.log(f"{why}: discarded, {e}" + ("; retrying on the next tick" if self._torn_retry else ""))
            self._requeue(tokens, "torn capture")
        except Exception as e:  # noqa: BLE001 -- a failed checkpoint never stops the run
            self.failed += 1
            self._err = outcome = f"{type(e).__name__}: {str(e)[:300]}"
            self.log(f"{why}: FAILED {self._err}")
            self._delete(blobs)                  # this attempt's own generation (numbered after every stored one)
            self._requeue(tokens, "failed")
        finally:
            for p in (tgz, rp, tgz and tgz + ".tmp"):
                if p and os.path.exists(p):
                    os.remove(p)
            self._busy.release()         # first: a retry due on the next tick must find the checkpointer free
            self._status(outcome)

    def _delete(self, blobs):
        for b in blobs:
            try:
                self.store.delete(b, self.account)
            except Exception as e:  # noqa: BLE001
                self.log(f"could not delete {b}: {type(e).__name__}")


def checkpoint_starter(label, prefix, launch_id, account, store, checkpoint_s, secrets=()):
    """run_to_disk's on_start: a started Checkpointer kept in `box`, or None when checkpoints are off (0 / None)."""
    if not checkpoint_s:
        return None

    def on_start(work):
        on_start.box = Checkpointer(label, work, prefix, launch_id, account, store, checkpoint_s, secrets)
        on_start.box.start()
    on_start.box = None
    return on_start


CHECKPOINT_IDLE_S = 90.0     # teardown waits this long for a checkpoint upload in flight


def stop_checkpointer(ck, idle_s=CHECKPOINT_IDLE_S):
    """run_to_disk's teardown of its checkpoint thread (`ck`: checkpoint_starter's result, or None): stop the timer,
    then wait up to `idle_s` for an upload in flight, so the cluster is not shut down under it and its staging
    files are not left half-written beside the final store. Returns the checkpointer's health record (None
    when checkpoints are off), which run_to_disk puts in the result record."""
    box = getattr(ck, "box", None)
    if box is None:
        return None
    box.stop()
    box.wait_idle(idle_s)
    busy = box._up is not None and box._up.is_alive()
    box._status("stopped; an upload was still in flight" if busy else "stopped")
    return box.health("stopped; an upload was still in flight" if busy else "stopped")


def store_transcripts(d, store, prefix, launch_id, label, account, secrets, home=None):
    """The CLI transcripts (per-stage cost and time; they exist only on this VM) archived to <d>/transcripts.tar.gz
    by the streaming writer and uploaded; returns the blob. A VM with no transcripts stores an empty archive."""
    import inspect, os, uuid
    home = home or os.path.expanduser("~/.claude/projects")
    os.makedirs(home, exist_ok=True)
    os.makedirs(d, exist_ok=True)
    # `store` is the launched tree's results_store, which may be older than this file (a pinned tree): `strict`
    # only where it exists. A fresh staging name, then a rename: a link left at transcripts.tar.gz is replaced.
    try:
        inspect.signature(store.write_archive).bind_partial(strict=True)
        kw = {"strict": True}
    except TypeError:
        kw = {}
    tmp = f"{d}/.transcripts.{uuid.uuid4().hex}.tmp"
    try:
        store.write_archive(home, "transcripts", tmp, list(secrets), **kw)
        os.replace(tmp, f"{d}/transcripts.tar.gz")
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return store.upload_retry(f"{d}/transcripts.tar.gz",
                              f"outputs/{prefix}/launch_{launch_id}/transcripts_{label}.tar.gz", account)["blob"]


def checkpoint_now_side(label):
    """client.run on the agent VM (`run_cluster.py <cfg> checkpoint-now`): file one request for the running
    checkpoint thread and return at once with its token; it never waits on the worker (Codex round 1 P1-3). The
    launcher then polls storage for a generation carrying the token, or started after `epoch`."""
    import json, os, time, uuid
    d = f"{WORK}/{label}"
    ck = os.path.join(d, CKDIR)
    if os.path.exists(f"{d}/result.json"):
        return {"state": "finished"}             # main.py ended: its own store (or the hold for collect) applies
    if not os.path.exists(os.path.join(ck, "active")):
        return {"state": "no checkpointer"}      # checkpoints off, or a launch from before them
    token, epoch = uuid.uuid4().hex, time.time()
    tmp = os.path.join(ck, f".req_{token}.tmp")
    json.dump({"token": token, "epoch": epoch}, open(tmp, "w"))
    os.replace(tmp, os.path.join(ck, f"request_{token}"))
    return {"state": "requested", "token": token, "epoch": epoch}


def _meta_stored(meta):
    return meta.get("stored") if not meta.get("store_error") else None


def _receipt_ok(exit_code):
    """Whether metadata.json's store outcome is this invocation's: main.py ended by itself (any exit code it
    chose), so it recorded its own store. A run killed at its time limit ("timeout") or by a signal (negative) may
    still carry the receipt of an earlier invocation it resumed (Codex 1E-i round 1)."""
    return isinstance(exit_code, int) and not isinstance(exit_code, bool) and exit_code >= 0


def _open_tar(tarball):
    """The returned tarball for reading: its path on disk (run_to_disk), or its bytes."""
    import io, tarfile
    if isinstance(tarball, str):
        return tarfile.open(tarball, mode="r:gz")
    return tarfile.open(fileobj=io.BytesIO(tarball), mode="r:gz")


def run_stored(tarball, exit_code=0):
    """The blob main.py recorded in metadata.json after a verified upload, or None; None too when `exit_code`
    says main.py was killed (_receipt_ok)."""
    import json, tarfile
    if not _receipt_ok(exit_code):
        return None
    try:
        with _open_tar(tarball) as t:
            for m in t.getmembers():
                if m.name.endswith("/metadata.json") and m.name.count("/") == 2:   # runs/<run>/metadata.json
                    return _meta_stored(json.load(t.extractfile(m)))
    except (tarfile.TarError, ValueError, OSError, AttributeError):
        return None
    return None


def run_identity(tarball):
    """The run's pipeline, commit and launcher from its metadata.json in the tarball; "unknown"
    for anything missing (scripts/lib/pipeline_id.py label; inlined: this file runs on the VMs)."""
    import json, tarfile
    out = {"pipeline": "unknown", "commit": "unknown", "launcher": "unknown"}
    try:
        with _open_tar(tarball) as t:
            for m in t.getmembers():
                if m.name.endswith("/metadata.json") and m.name.count("/") == 2:   # runs/<run>/metadata.json
                    meta = json.load(t.extractfile(m))
                    meta = meta if isinstance(meta, dict) else {}
                    if meta.get("pipeline") in ("v1", "v2"):
                        out["pipeline"] = meta["pipeline"]
                    for k in ("commit", "launcher"):
                        if isinstance(meta.get(k), str) and meta[k].strip():
                            out[k] = meta[k].strip()
                    break
    except (tarfile.TarError, ValueError, OSError):
        pass
    return out


def record_blob(prefix, launch_id, label):
    """Result records live under the launch that wrote them, so a record an
    earlier launch left under the same prefix never counts for this one."""
    return f"outputs/{prefix}/launch_{launch_id}/result_{label}.json"


def all_stored(store, prefix, account, labels, launch_id):
    """Every label of this launch has its result record in storage."""
    have = {b["name"] for b in store.list_blobs(f"outputs/{prefix}/launch_{launch_id}/", account)}
    return all(record_blob(prefix, launch_id, lb) in have for lb in labels)


STATE_BEAT_S, STATE_STALE_S = 30.0, 180.0     # the liveness record's rewrite interval; older than this reads dead


def state_path(label):
    """The agent VM's liveness record for a label, beside its work dir (run_job_impl wipes that dir)."""
    return f"{WORK}/.state_{label}.json"


class RunState:
    """run_to_disk's liveness record (v2 autonomy 1E-ii): {label, phase, pid, started_at, updated_at}, written when
    the task starts (before pip and unpacking, when no run.log exists yet) and rewritten every STATE_BEAT_S by a
    thread. Phases: preparing, running (main.py started), storing, held (waiting for `collect`), done, failed (the
    task ended without finishing). fetch_meta reads it. Stdlib only: nothing of the tree is unpacked yet."""

    def __init__(self, label):
        import threading, time
        self.label, self.phase, self.started = label, "preparing", time.time()
        self._stop, self._lock, self._thread = threading.Event(), threading.Lock(), None

    def set(self, phase=None):
        """Write the record, with a new phase or (None: the timer) the current one, read under the lock so a beat
        never puts an earlier phase back."""
        import json, os, time, uuid
        with self._lock:
            phase = self.phase = phase or self.phase
            try:
                os.makedirs(WORK, exist_ok=True)
                tmp = f"{state_path(self.label)}.{uuid.uuid4().hex}.tmp"       # fresh, created exclusively: a link
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)   # is never followed
                with os.fdopen(fd, "w") as f:
                    json.dump({"label": self.label, "phase": phase, "pid": os.getpid(),
                               "started_at": self.started, "updated_at": time.time()}, f)
                os.replace(tmp, state_path(self.label))
            except OSError:      # the record never stops the run; a stale one reads dead
                pass

    def start(self):
        import threading
        self.set("preparing")

        def loop():
            while not self._stop.wait(STATE_BEAT_S):
                self.set()
        try:
            self._thread = threading.Thread(target=loop, daemon=True, name=f"ma-state-{self.label}")
            self._thread.start()
        except RuntimeError:     # no thread to be had: the run goes on; the record is written at each phase only
            self._thread = None

    def stop(self, phase):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(5)
        self.set(phase)


def run_to_disk(label, code, *args, **kw):
    """_run_to_disk with the liveness record started first (RunState), and the launch code unpacked to a temporary
    directory that is removed when the task ends (the modules imported from it are already loaded)."""
    import shutil, sys, tempfile
    state, td = RunState(label), None
    state.start()
    try:           # everything after the record starts is inside: a failure here must end it as failed
        td = tempfile.mkdtemp()
        return _run_to_disk(td, label, code, *args, state=state, **kw)
    finally:
        state.stop("done" if state.phase == "done" else "failed")
        if td:
            shutil.rmtree(td, ignore_errors=True)
            sys.path[:] = [x for x in sys.path if not x.startswith(td)]


def _run_to_disk(td, label, code, question, flags, anthropic_key, openai_key, labels, prefix, account, launch_id,
                 max_rounds=8, max_sessions=5, shutdown_when_stored=True, run_timeout_s=None, hold_s=24 * 3600,
                 checkpoint_s=None, state=None):
    """The agent VM's task: run, store the run, its transcripts and its result
    record, then (last run of the launch) shut the cluster down. If any upload
    failed, hold the results on disk and stay busy until `collect` takes them:
    an idle VM is the one an autoscaling pool retires first. While main.py runs,
    a checkpoint of the run dir goes to storage every `checkpoint_s` (None: off)."""
    import io, json, os, re, subprocess, sys, tarfile
    with tarfile.open(fileobj=io.BytesIO(code), mode="r:gz") as tf:
        if hasattr(tarfile, "data_filter"):
            tf.extractall(td, filter="data")
        else:
            root_r = os.path.realpath(td)
            for m in tf.getmembers():
                if m.issym() or m.islnk() or m.isdev() or m.isfifo() or os.path.isabs(m.name) or ".." in m.name.split("/"):
                    raise ValueError(f"Unsafe tar member: {m.name!r}")
                dst = os.path.realpath(os.path.join(root_r, m.name))
                if dst != root_r and not dst.startswith(root_r + os.sep):
                    raise ValueError(f"Tar path traversal rejected: {m.name!r}")
            tf.extractall(td)
    pins = [ln.split("#")[0].strip() for ln in open(os.path.join(td, "requirements.txt"))
            if re.match(r"\s*claude-agent-sdk==", ln)]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pins], check=True, timeout=600)
    sys.path.insert(0, os.path.join(td, "scripts"))
    import compute
    import results_store
    from distributed import get_worker
    # Compute service: this VM's scheduler connection for the agent's batches; it takes no compute work itself.
    os.environ.update(compute.export_worker_env(os.path.join(os.path.expanduser("~"), ".ma_tls")))
    os.environ["MA_COMPUTE_EXCLUDE_WORKERS"] = get_worker().address
    ck = checkpoint_starter(label, prefix, launch_id, account, results_store, checkpoint_s,
                            [anthropic_key, openai_key or ""])
    health = []
    phase = state.set if state is not None else (lambda p: None)

    def on_start(work):                # main.py is about to start
        phase("running")
        if ck is not None:
            ck(work)
    try:
        res = run_job_impl(label, code, question, flags, anthropic_key, openai_key, max_rounds, max_sessions,
                           timeout_s=run_timeout_s, on_start=on_start, launch_id=launch_id)
    finally:
        health.append(stop_checkpointer(ck))
    phase("storing")
    res["checkpoint"] = health[0]
    d = f"{WORK}/{label}"
    try:
        res["transcripts_stored"] = store_transcripts(d, results_store, prefix, launch_id, label, account,
                                                      [anthropic_key, openai_key or ""])
    except Exception as e:  # noqa: BLE001
        res["transcripts_store_error"] = f"{type(e).__name__}: {e}"[:300]
    tarball = res.pop("tarball")              # <d>/result.tar.gz, written by run_job_impl
    res["run_stored"] = run_stored(tarball, res.get("exit_code"))
    res["run_identity"] = run_identity(tarball)
    res["launch_id"] = launch_id
    json.dump(res, open(f"{d}/result.json", "w"))
    if res["run_stored"] and res.get("transcripts_stored"):
        try:
            results_store.upload_retry(f"{d}/result.json", record_blob(prefix, launch_id, label), account)
            open(f"{d}/collected", "w").write("stored")
            if shutdown_when_stored and all_stored(results_store, prefix, account, labels, launch_id):
                from distributed import get_client
                print(f"{label}: every run of this launch is in storage; shutting the cluster down", flush=True)
                get_client().shutdown()
            phase("done")
            return res
        except Exception as e:  # noqa: BLE001 — hold the results for `collect`
            res["result_store_error"] = f"{type(e).__name__}: {e}"[:300]
            json.dump(res, open(f"{d}/result.json", "w"))
    phase("held")
    _hold(d, hold_s)
    phase("done")
    return res


# The attach call's VM types, used by Coiled only when the named cluster has stopped and the attach creates a new one
# (which verify_attached then shuts down): one priced type (cloud/vm_prices.yaml, budget.py BR18 checks it), so even
# that short-lived cluster never runs a type the budget cannot price (Codex on the VM price preflight PR, 2026-11-13).
ATTACH_VM_TYPES = ["Standard_D2_v5"]
ATTACH_SKEW_S = 120.0    # clock skew allowed against Coiled's `created` time; equal to run_cluster.OWN_SKEW_S (RC18f)


def _utc_epoch(v):
    """An ISO time from the Coiled API as epoch seconds (UTC when it has no zone), or None (run_cluster._ts)."""
    import datetime as dt
    try:
        t = dt.datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return (t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)).timestamp()


def verify_attached(cl, expected_id, started=None, lister=None):
    """coiled.Cluster(name=...) creates an empty cluster when the named one stopped between the state check and the
    call. If the cluster we got is not the one we checked, refuse. It is shut down only when this attach created it:
    the listing (`lister`) shows its `created` time no earlier than the attach's start (`started`) less
    ATTACH_SKEW_S, the rule run_cluster._construct applies to a construction. Any doubt (no start time, not listed,
    no created time, an earlier one, the listing failing) means it may be another invocation's: refused and left
    alone (Codex round 2 on the launch watch)."""
    got = getattr(cl, "cluster_id", None)
    if expected_id is None or got == expected_id:
        return cl
    ts = None
    if started is not None and lister is not None:
        try:
            ts = next((_utc_epoch(c.get("created")) for c in lister() if c.get("id") == got), None)
        except Exception:  # noqa: BLE001 — unknown: not ours
            ts = None
    if ts is not None and ts >= started - ATTACH_SKEW_S:
        try:
            cl.shutdown()
        finally:
            raise SystemExit(f"cluster {expected_id} stopped while attaching; the new empty cluster {got} was shut down")
    raise SystemExit(f"attached to cluster {got}, not the checked cluster {expected_id}, and this attach did not "
                     f"create it (created {ts}, attach began {started}): refusing; {got} is left alone")


def attach_existing(name, workspace, expected_id):
    """The one attach call: coiled.Cluster(name=...) without waiting for workers, then verify_attached, which refuses
    any cluster other than `expected_id` (and shuts it down only when this attach created it). Callers check first
    that the cluster is live (run_cluster.attach, the keeper loop), so a stopping or stopped cluster is never attached
    by name; the overflow handle attaches by the id the launch created."""
    import time
    import coiled
    started = time.time()
    cl = coiled.Cluster(name=name, workspace=workspace, shutdown_on_close=False, wait_for_workers=False,
                        worker_vm_types=list(ATTACH_VM_TYPES), scheduler_vm_types=list(ATTACH_VM_TYPES))
    lister = lambda: (lambda cs: cs if isinstance(cs, list) else list(cs.values()))(  # noqa: E731
        coiled.list_clusters(workspace=workspace))
    return verify_attached(cl, expected_id, started=started, lister=lister)


def task_state(key, dask_scheduler=None):
    """On the scheduler (client.run_on_scheduler): the state of task `key`, or None if it does not hold it. The
    launcher's acknowledgement that the scheduler accepted a run (run_cluster.wait_listed)."""
    ts = dask_scheduler.tasks.get(key) if dask_scheduler is not None else None
    return getattr(ts, "state", None)


def keeper_health():
    """On the keeper VM: its status file, its log and its own clock (run_cluster.keeper_fresh)."""
    import time
    return {"status": keeper_status(), "log": keeper_log(), "now": time.time()}


class SchedulerInfoUnavailable(RuntimeError):
    """The scheduler's worker table could not be read within the retry bound."""


def live_client(cluster, client):
    """`client` while it is open; a fresh one from `cluster` once distributed has closed it
    (a client whose reconnect fails is closed for good and reports an empty identity)."""
    if client is not None and getattr(client, "status", None) not in ("closed", "closing"):
        return client
    return cluster.get_client()


def sync_observed(cluster, workers):
    """Replace the attached Cluster's worker view with the scheduler's table `workers`.

    dask's Adaptive closes workers it counts as requested but not yet arrived (`requested -
    observed`) without asking `workers_to_close`, so BusyWorkerGuard never sees them. On
    2026-11-12 (P6) the keeper's Cluster kept the 5 workers present when it attached while the
    pool grew to 41: Adaptive retired workers in the middle of their chunks.

    It only adds the workers the view lacks, never replaces or removes (Codex review of #203):
    a worker that joined after the snapshot stays observed, and the Cluster's own status
    stream still finds every worker it removes (its `del` on a missing key would end that
    stream). The change runs on the Cluster's event loop, where that stream and Adaptive
    read the table."""
    info = getattr(cluster, "scheduler_info", None)
    if not (isinstance(info, dict) and isinstance(info.get("workers"), dict) and isinstance(workers, dict)):
        return

    def merge():
        table = info["workers"]
        table.update({a: w for a, w in workers.items() if a not in table})
    loop = getattr(cluster, "loop", None)
    if loop is not None and hasattr(loop, "add_callback"):
        loop.add_callback(merge)
    else:
        merge()


def guarded_adaptive(base=None):
    """The keeper's Adaptive class: `base` (Coiled's CoiledAdaptive) with two checks around each decision.

    Codex review round 2 of #203: refreshing the view once per keeper tick (60 s) leaves a window,
    since Adaptive decides every `interval` (15 s), in which a worker that joined after the tick, with
    close votes from its boot, is retired as "not yet arrived" without BusyWorkerGuard. Before each
    decision the view gets every worker the scheduler has (added, never replaced: `sync_observed`).
    After it, one scheduler-side call keeps, of the workers to retire, those that have not joined and
    those that are idle and kept by BusyWorkerGuard. A scheduler that cannot be read retires nothing.
    Left: the gap between that call and Coiled's retire_workers call, the same gap dask's own
    workers_to_close-then-retire path has."""
    if base is None:
        try:
            from coiled.cluster import CoiledAdaptive as base
        except ImportError as e:   # a coiled without it (or a test's stand-in): dask's own, said in the log
            from distributed.deploy.adaptive import Adaptive as base
            print(f"keeper: coiled.cluster.CoiledAdaptive unavailable ({e}); guarding dask's Adaptive", flush=True)

    def retirable(names, dask_scheduler=None):
        """On the scheduler, in one call (Codex round 3: two calls left a window in which a worker could
        join and take a chunk): the names that have not joined, or that are idle and that every scheduler
        plugin's valid_workers_downscaling (BusyWorkerGuard) keeps. Nested, so it is pickled by value."""
        s_ = dask_scheduler
        by = {str(w.name): w for w in s_.workers.values()}
        cand = [by[str(n)] for n in names if str(n) in by and not by[str(n)].long_running]
        for plugin in list(s_.plugins.values()):
            if hasattr(plugin, "valid_workers_downscaling"):
                cand = plugin.valid_workers_downscaling(s_, cand)
        ok_ = {str(w.name) for w in cand if not w.processing}
        return [n for n in names if str(n) not in by or str(n) in ok_]

    class GuardedAdaptive(base):
        async def recommendations(self, target):
            comm = self.cluster.scheduler_comm
            try:
                info = await comm.identity(n_workers=-1)
                table = self.cluster.scheduler_info.setdefault("workers", {})
                table.update({a: w for a, w in (info.get("workers") or {}).items() if a not in table})
            except Exception:  # noqa: BLE001 — unverifiable: no scale-down this round
                return {"status": "same"}
            rec = await super().recommendations(target)
            if rec.get("status") != "down":
                return rec
            try:
                from distributed.protocol.pickle import dumps
                got = await comm.run_function(function=dumps(retirable), args=dumps((list(rec.get("workers") or []),)),
                                              kwargs=dumps({}), wait=True)
                if not isinstance(got, dict) or got.get("status") != "OK":
                    return {"status": "same"}
                keep = list(got.get("result") or [])
            except Exception:  # noqa: BLE001
                return {"status": "same"}
            return {"status": "down", "workers": keep} if keep else {"status": "same"}

    return GuardedAdaptive


def scheduler_workers(get_client, attempts=6, delay_s=5.0, max_delay_s=60.0, min_workers=0, sleep=None, log=None):
    """The scheduler's worker table {address: info}, from client.scheduler_info()["workers"].
    distributed returns {} there (no "workers" key) whenever the client is not connected:
    before its first identity reply, while it reconnects, and after a failed reconnect has
    closed it. Each try takes a client from `get_client` and waits with doubling backoff
    (at most `max_delay_s`); after `attempts` tries it raises SchedulerInfoUnavailable
    naming the last state, never an empty table that would read as "no workers"."""
    import time
    sleep = sleep or time.sleep
    delay, last = delay_s, "no try made"
    for i in range(max(1, int(attempts))):
        try:
            c = get_client()
            info = c.scheduler_info()
            w = info.get("workers") if isinstance(info, dict) else None
            if isinstance(w, dict) and len(w) >= min_workers:
                return w
            last = (f"{len(w)} of {min_workers} workers joined" if isinstance(w, dict) else
                    f"scheduler identity has no worker table (client {getattr(c, 'status', '?')})")
        except Exception as e:  # noqa: BLE001 — retried, then reported
            last = f"{type(e).__name__}: {str(e)[:160]}"
        if i < attempts - 1:
            if log:
                log(f"{time.strftime('%T')} scheduler worker table not ready ({last}); "
                    f"retry {i + 1}/{attempts - 1} in {delay:g}s")
            sleep(delay)
            delay = min(max_delay_s, delay * 2)
    raise SchedulerInfoUnavailable(f"scheduler worker table unavailable after {attempts} tries: {last}")


def keeper_task(token, name, workspace, lo, hi, hours, adapt_options, cluster_id=None, overflow=None):
    """Run the keeper, then stop the keeper's own cluster (and the overflow
    pool's): once the run cluster has stopped there is nothing to hold, and an
    idle VM is waste."""
    try:
        return _keeper_loop(token, name, workspace, lo, hi, hours, adapt_options, cluster_id, overflow)
    finally:
        if overflow and overflow.get("id"):
            try:
                import coiled
                with coiled.Cloud(workspace=workspace) as cloud:
                    cloud.delete_cluster(cluster_id=overflow["id"], workspace=workspace,
                                         reason="run cluster stopped; keeper exiting")
            except Exception:  # noqa: BLE001 — the overflow cluster's idle timeout is the backstop
                pass
        from distributed import get_client
        get_client().shutdown()


# ---- quota refusals and the overflow pool (Phase 42 β, A6) -------------------------------
#
# Coiled fixes a cluster's worker VM types when the cluster is created (scale-up takes only
# a count) and, given a list, falls back to the next type on capacity errors but not on a
# quota refusal: E7 attempts 7 and 8 were refused for hours at 344-348 of 350 cores of a
# family quota shared with other users. A refusal shows up as a worker record in state
# "error" whose reason carries Azure's OperationNotAllowed message. The keeper reads those,
# and while refusals keep coming it grows a second Coiled cluster of another VM family (its
# own quota) whose VMs each run one dask worker joined to the run cluster's scheduler: a
# second worker group, which Coiled does not offer within one cluster.

OVERFLOW_PREFIX = "ovf-"
KEEPER_STATUS = "/tmp/keeper_status.json"
KEEPER_LOG = "/tmp/keeper.log"


def quota_refusal(reason):
    """Azure's quota refusal parsed out of a Coiled worker state reason, or None.
    The family is the quota's name (e.g. standardESv5Family), not the VM size."""
    import re
    r = str(reason or "")
    if "OperationNotAllowed" not in r or "quota" not in r.lower():
        return None
    m = re.search(r"approved\s+(\w+)\s+Cores quota", r)
    out = {"family": m.group(1) if m else "unknown"}
    for key, pat in (("limit", r"Current Limit:\s*(\d+)"), ("usage", r"Current Usage:\s*(\d+)"),
                     ("required", r"Additional Required:\s*(\d+)")):
        mm = re.search(pat, r)
        out[key] = int(mm.group(1)) if mm else None
    return out


def _epoch(iso):
    import datetime as dt
    if not iso:
        return None
    try:
        return dt.datetime.fromisoformat(str(iso).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def quota_refusals(workers, seen=(), now=None):
    """New quota refusals in a Coiled worker listing (one record per refused VM request),
    oldest first: [{id, worker, at, family, limit, usage, required}]; ids in `seen` skipped."""
    out = []
    for w in workers or ():
        st = w.get("current_state") or {}
        if str(st.get("state", "")).lower() != "error" or w.get("id") in seen:
            continue
        q = quota_refusal(st.get("reason"))
        if q:   # the state's own time; with none, the scan's (a refusal never reads as stale by default)
            at = next((t for t in (_epoch(st.get(k)) for k in ("updated", "created")) if t), None) \
                or _epoch(w.get("updated")) or (now if now is not None else __import__("time").time())
            out.append({"id": w.get("id"), "worker": w.get("name"), "at": at, **q})
    return sorted(out, key=lambda x: x["at"])


def overflow_desired(target, n_primary, overflow_max, last_refusal_at, now, hold_s):
    """Overflow VMs wanted: the pool's shortfall (adaptive target minus primary workers),
    while the primary family was refused for quota within the last `hold_s` seconds."""
    if not overflow_max or last_refusal_at is None or now - last_refusal_at > hold_s:
        return 0
    return max(0, min(int(overflow_max), int(target) - int(n_primary)))


def overflow_plan(desired, planned, vms, idle_since, now, scale_down_s):
    """One keeper step for the overflow pool.
    vms: {coiled worker name: {"joined": its join task is running, "busy": its joined
    worker has tasks on the run scheduler}}; planned: overflow VMs requested (booting too).
    Returns {"scale_to", "join", "close", "idle_since"}: grow to `desired`, join VMs up to
    it, and close only VMs idle for `scale_down_s` beyond it (never a busy one)."""
    joined = [n for n in sorted(vms) if vms[n].get("joined")]
    unjoined = [n for n in sorted(vms) if not vms[n].get("joined")]
    join = unjoined[:max(0, desired - len(joined))]
    idle = {}
    for n in sorted(vms):
        if n in join or (vms[n].get("joined") and vms[n].get("busy")):
            continue
        idle[n] = idle_since.get(n, now)
    ripe = [n for n in unjoined + joined if n in idle and now - idle[n] >= scale_down_s]
    close = ripe[:max(0, len(vms) - desired)]
    return {"scale_to": desired if planned < desired else None, "join": join, "close": close,
            "idle_since": {n: t for n, t in idle.items() if n not in close}}


def join_task(sched_addr, cert, key, name, hours, resources="compute=1"):
    """On an overflow VM: run one dask worker joined to the run cluster's scheduler until it
    exits (retired, or the scheduler closed) or `hours` pass. The cluster's self-signed TLS
    certificate is its own CA; it is written to files only this user can read and removed
    on exit. Being a running task, this also keeps the overflow cluster from idling out."""
    import os, shutil, subprocess, sys, tempfile, time
    d = tempfile.mkdtemp(prefix="ovf_tls_")
    os.chmod(d, 0o700)
    paths = {}
    for fn, data in (("cert.pem", cert), ("key.pem", key)):
        fd = os.open(os.path.join(d, fn), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(data)
        paths[fn] = os.path.join(d, fn)
    log = open(os.path.join(tempfile.gettempdir(), f"{name}.log"), "a")
    cmd = [sys.executable, "-m", "distributed.cli.dask_worker", sched_addr, "--name", name, "--nthreads", "1",
           "--resources", resources, "--no-nanny", "--no-dashboard", "--tls-ca-file", paths["cert.pem"],
           "--tls-cert", paths["cert.pem"], "--tls-key", paths["key.pem"]]
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    t_end = time.time() + hours * 3600
    try:
        while p.poll() is None and time.time() < t_end:
            time.sleep(10)
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                p.kill()
        shutil.rmtree(d, ignore_errors=True)
        log.close()
    return {"name": name, "rc": p.returncode}


def _write_status(st):
    import json, os
    tmp = KEEPER_STATUS + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, KEEPER_STATUS)


def keeper_status():
    import json, os
    return json.load(open(KEEPER_STATUS)) if os.path.exists(KEEPER_STATUS) else None


def coiled_workers(workspace, cluster_id):
    """Every worker record Coiled holds for a cluster, refused ones included (state, reason)."""
    import coiled
    with coiled.Cloud(workspace=workspace) as cloud:
        return cloud._sync(cloud._depaginate_list, cloud._get_workers_page, cluster_id=cluster_id,
                           workspace=workspace)


class _Overflow:
    """The keeper's handle on the overflow cluster (attach-only, by the id the launch created)."""

    def __init__(self, spec, workspace):
        self.spec, self.workspace, self.cl, self.c, self.idle_since = spec, workspace, None, None, {}

    def attach(self):
        """(cluster, client), or (None, None) when verify_attached refuses the attachment (Codex round 3 on the
        launch watch): the overflow pool is unavailable this tick and the keeper goes on with the primary pool."""
        if self.cl is None:
            try:
                cl = attach_existing(self.spec["name"], self.workspace, self.spec["id"])
            except SystemExit as e:
                import time
                print(f"{time.strftime('%T')} overflow {self.spec['name']} ({self.spec['id']}) unavailable this "
                      f"tick: {str(e)[:200]}", flush=True)
                self.refused = str(e)[:200]
                return None, None
            self.cl, self.c = cl, cl.get_client()
        return self.cl, self.c

    def step(self, run_client, run_cluster, target, n_primary, last_refusal_at, now):
        cl, c = self.attach()
        if cl is None:                    # no overflow growth this tick
            return {"desired": 0, "vms": 0, "joined": 0, "planned": 0, "scale_to": None, "join": [], "close": [],
                    "unavailable": getattr(self, "refused", "attach refused")}
        from distributed import fire_and_forget
        desired = overflow_desired(target, n_primary, self.spec.get("max", 0), last_refusal_at, now,
                                   self.spec.get("hold_s", 1800))
        proc = c.processing()
        run_proc = run_client.processing()
        busy_joined = {str(w.get("name"))[len(OVERFLOW_PREFIX):]: bool(run_proc.get(a))
                       for a, w in scheduler_workers(lambda: run_client, attempts=3).items()
                       if str(w.get("name", "")).startswith(OVERFLOW_PREFIX)}
        vms = {str(w.get("name")): {"addr": a, "joined": bool(proc.get(a)), "busy": busy_joined.get(str(w.get("name")), False)}
               for a, w in scheduler_workers(lambda: c, attempts=3).items()}
        cl.sync(cl._set_plan_requested)
        plan = overflow_plan(desired, len(cl.plan), vms, self.idle_since, now, self.spec.get("scale_down_s", 1200))
        self.idle_since = plan["idle_since"]
        if plan["scale_to"] is not None:
            cl.sync(cl.scale_up, plan["scale_to"], reason=f"quota fallback: {desired} overflow workers wanted")
        if plan["join"]:
            addr = self.spec.get("scheduler_address") or next(iter(run_client.run(
                lambda dask_worker: dask_worker.scheduler.address).values()))
            self.spec["scheduler_address"] = addr
            sec = run_cluster.security
            for nm in plan["join"]:
                fut = c.submit(join_task, addr, sec.tls_scheduler_cert, sec.tls_scheduler_key,
                               OVERFLOW_PREFIX + nm, self.spec.get("hours", 48), workers=[vms[nm]["addr"]],
                               allow_other_workers=False, pure=False, key=f"join-{nm}-{int(now)}")
                fire_and_forget(fut)
        if plan["close"]:
            joined_names = [OVERFLOW_PREFIX + n for n in plan["close"] if vms[n]["joined"]]
            if joined_names:
                run_client.retire_workers(names=joined_names, close_workers=True)
            cl.sync(cl.scale_down, plan["close"], reason="overflow worker idle past the scale-down delay")
        return {"desired": desired, "vms": len(vms), "joined": sum(v["joined"] for v in vms.values()),
                "planned": len(cl.plan), **{k: plan[k] for k in ("scale_to", "join", "close")}}


def _keeper_loop(token, name, workspace, lo, hi, hours, adapt_options, cluster_id=None, overflow=None, tick_s=60):
    """On the keeper VM: hold the run cluster's adaptive scaling (dask's Adaptive
    loop lives in the process that calls adapt). Attach-only, to the cluster id
    the launch created; reconnects after a dropped connection; exits when that
    cluster stops, and never scales a replacement. Each tick it also reads the
    run cluster's quota refusals, drives the overflow pool, and writes a status
    file that `run_cluster.py status` prints."""
    import contextlib, time
    import coiled
    import dask
    dask.config.set({"coiled.token": token})

    def alive():
        cs = coiled.list_clusters(workspace=workspace)
        items = cs if isinstance(cs, list) else list(cs.values())
        return any(c.get("name") == name and state_of(c) in LIVE_STATES
                   and (cluster_id is None or c.get("id") == cluster_id) for c in items)

    ovf_spec = dict(overflow or {})
    status = {"cluster": name, "cluster_id": cluster_id, "pool": [lo, hi], "adapt": adapt_options,
              "primary_vm_types": ovf_spec.get("primary_vm_types"), "active": "primary",
              "overflow": {k: ovf_spec.get(k) for k in ("name", "id", "max", "vm_types")} if ovf_spec else None,
              "refusals": [], "refusal_count": 0, "last_refusal_at": None, "errors": []}
    seen = set()
    ovf = _Overflow(ovf_spec, workspace) if ovf_spec.get("id") else None
    with open(KEEPER_LOG, "a", buffering=1) as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        print(f"{time.strftime('%T')} keeper holding {name} {lo}..{hi} {adapt_options}", flush=True)
        t_end = time.time() + hours * 3600
        while time.time() < t_end:
            try:
                if not alive():
                    print(f"{time.strftime('%T')} {name} is not running; keeper exiting", flush=True)
                    return "keeper exited"
                try:
                    cl = attach_existing(name, workspace, cluster_id)
                except SystemExit as e:
                    print(f"{time.strftime('%T')} {e}; keeper exiting", flush=True)
                    return "keeper exited"
                cl.adapt(Adaptive=guarded_adaptive(), minimum=lo, maximum=hi, **adapt_options)
                box = [cl.get_client()]

                def run_client():   # the inner loop keeps one client; a closed one is replaced
                    box[0] = live_client(cl, box[0])
                    return box[0]
                while time.time() < t_end:
                    try:
                        if not alive():
                            break
                    except Exception:  # noqa: BLE001 — an API hiccup is not a stop
                        pass
                    now = time.time()
                    # Not yet populated (start-up, reconnect): retried with backoff; past the
                    # bound the error goes to the reconnect path below with a log line.
                    winfo = scheduler_workers(run_client, attempts=6, delay_s=5.0, log=print)
                    sync_observed(cl, winfo)
                    c = box[0]
                    n_ovf = sum(str(w.get("name", "")).startswith(OVERFLOW_PREFIX) for w in winfo.values())
                    status.update(updated=now, workers=len(winfo), primary_workers=len(winfo) - n_ovf,
                                  overflow_workers=n_ovf)
                    try:
                        new = quota_refusals(coiled_workers(workspace, cluster_id), seen, now)
                        for r in new:
                            seen.add(r["id"])
                            print(f"{time.strftime('%T')} quota refusal {r['family']} {r['usage']}/{r['limit']}",
                                  flush=True)
                        if new:
                            status["refusals"] = (status["refusals"] + new)[-20:]
                            status["refusal_count"] += len(new)
                            status["last_refusal_at"] = max(status["last_refusal_at"] or 0, new[-1]["at"])
                        status["refusal_scan"] = "ok"
                    except Exception as e:  # noqa: BLE001 — visible in status, not silent
                        status["refusal_scan"] = f"unavailable: {type(e).__name__}: {str(e)[:160]}"
                    if ovf is not None:
                        try:
                            target = max(lo, min(hi, int(c.run_on_scheduler(
                                lambda dask_scheduler: dask_scheduler.adaptive_target()))))
                            step = ovf.step(c, cl, target, len(winfo) - n_ovf, status["last_refusal_at"], now)
                            status.update(target=target, overflow_step=step,
                                          active="primary+overflow" if step["vms"] or step["desired"] else "primary")
                        except Exception as e:  # noqa: BLE001
                            status["errors"] = (status["errors"] + [f"{time.strftime('%T')} overflow "
                                                                    f"{type(e).__name__}: {str(e)[:200]}"])[-10:]
                    _write_status(status)
                    print(f"{time.strftime('%T')} workers={len(winfo)} (overflow {n_ovf}) "
                          f"refusals={status['refusal_count']} active={status['active']}", flush=True)
                    time.sleep(tick_s)
            except Exception as e:  # noqa: BLE001 — reconnect
                print(f"{time.strftime('%T')} keeper error {type(e).__name__}: {str(e)[:200]}; retrying", flush=True)
                time.sleep(60)
    return "keeper exited"


def state_of(c):
    s = c.get("current_state")
    return str((s.get("state") if isinstance(s, dict) else s) or "").lower()


def keeper_log():
    import os
    p = KEEPER_LOG
    return open(p).read()[-3000:] if os.path.exists(p) else "(no log yet)"


def fetch_meta(label):
    """State plus result record, tarball size and sha256 (no payload)."""
    import hashlib, json, os, time
    d = f"{WORK}/{label}"
    if not os.path.exists(f"{d}/result.json"):
        running = os.path.exists(f"{d}/run.log")
        out = {"state": "running" if running else "missing",
               "log_bytes": os.path.getsize(f"{d}/run.log") if running else 0}
        # 1E-ii: with a liveness record (RunState), a VM still installing reads "preparing", not "missing" (which
        # the watch relaunches), and a task that ended, lost its process or stopped rewriting the record reads
        # "dead", not "running" for good. No record, or an unreadable one: as before.
        try:
            st = json.load(open(state_path(label)))
            age = time.time() - float(st["updated_at"])
            try:
                os.kill(int(st["pid"]), 0)
                alive = True
            except ProcessLookupError:
                alive = False
            except OSError:
                alive = True
            if st["phase"] == "failed" or not alive or age > STATE_STALE_S:
                out["state"] = "dead"
            elif st["phase"] == "preparing":
                out["state"] = "preparing"
            else:
                out["state"] = "running"
            out.update(phase=st["phase"], heartbeat_age_s=round(age))
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return out
    h = hashlib.sha256()
    with open(f"{d}/result.tar.gz", "rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return {"state": "done", "meta": json.load(open(f"{d}/result.json")),
            "size": os.path.getsize(f"{d}/result.tar.gz"), "sha256": h.hexdigest()}


def fetch_chunk(label, offset, length):
    with open(f"{WORK}/{label}/result.tar.gz", "rb") as f:
        f.seek(offset)
        return f.read(length)


def mark_collected(label):
    open(f"{WORK}/{label}/collected", "w").write("ok")
    return True


def _run_dir(label):
    import glob
    rds = sorted(glob.glob(f"{WORK}/{label}/runs/*/"))
    return rds[-1] if rds else None


def sign_side(label, answers_yaml, note, run_name=None, expect_spec_sha256=None, _runner=None, action=None,
              expect_derivations_sha256=None):
    """The owner's answer for the newest run on `label`. `run_name` (the run console passes it): the run dir the
    owner was shown; another newest run is refused. `action` is explicit when given: "spec" signs the spec through
    agents/stage_machine.py sign with the expected hashes (no sha: refused), "scope" answers the pending scope
    sign-off. An expected spec sha always means sha-bound spec signing. With neither (a hand-typed CLI call): the
    pending scope sign-off, else a v2 run's spec (refused without a sha), else the v1 brief. `_runner`: self-test."""
    import os, subprocess, sys, tempfile
    run = _runner or subprocess.run
    rd = _run_dir(label)
    if not rd:
        return {"rc": 1, "out": "no run directory yet"}
    name = os.path.basename(rd.rstrip("/"))
    if run_name is not None and name != run_name:
        return {"rc": 1, "out": f"not signed: the newest run on {label} is {name}, not {run_name} (the run shown)"}
    if action not in (None, "spec", "scope"):
        return {"rc": 1, "out": f"not signed: unknown action {action!r}"}
    env = {k: v for k, v in os.environ.items() if k != "MA_SIGNOFF_MODE"}
    if action is None and expect_spec_sha256:
        action = "spec"
    elif action is None:
        # Phase 49 β: a pending scope sign-off (AWAIT_OWNER) is answered first; else the spec.
        st = run([sys.executable, "scripts/scope_signoff.py", "status", rd], cwd=f"{WORK}/{label}",
                 env=env, capture_output=True, text=True).stdout.strip()
        action = "scope" if st == "awaiting" else "spec"
    if action == "spec":
        if not expect_spec_sha256:
            return {"rc": 1, "out": "not signed: a spec is signed with the sha256 of the spec the owner read "
                                    "(--expect-spec-sha256)"}
        cmd = [sys.executable, "agents/stage_machine.py", "sign", rd, "--by", "owner", "--note", note,
               "--expect-sha256", expect_spec_sha256]
        if expect_derivations_sha256:
            cmd += ["--expect-derivations-sha256", expect_derivations_sha256]
        r = run(cmd, cwd=f"{WORK}/{label}", env=env, capture_output=True, text=True)
        return {"rc": r.returncode, "out": (r.stdout + r.stderr).strip()}
    fd, p = tempfile.mkstemp(suffix=".yaml")
    os.write(fd, answers_yaml.encode())
    os.close(fd)
    try:
        r = run([sys.executable, "scripts/scope_signoff.py", "sign", rd, "--by", "owner", "--answers", p, "--note", note],
                cwd=f"{WORK}/{label}", env=env, capture_output=True, text=True)
    finally:
        os.remove(p)
    return {"rc": r.returncode, "out": (r.stdout + r.stderr).strip()}


# ---- durable detached jobs on a VM (Phase 42 β, A7; driven by cloud/vm_job.py) ------------
#
# Coiled stops an idle cluster after `idle_timeout`, and "idle" is the dask scheduler's
# view: no task queued, running or unrunnable. A job started with client.run (or a process
# it spawned) is not a task, so on 2026-10-28 two detached jobs on the dev VM were stopped
# mid-run and their outputs lost. Here the job runs inside a dask task submitted with
# fire_and_forget, which keeps the scheduler busy for exactly the job's lifetime, and it
# writes into $JOB_OUT, which `vm_job.py status` copies to the laptop on every poll.

JOBS = "/tmp/ma_jobs"
JOB_STALE_S = 300


def _job_dir(job_id):
    import os, re
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", str(job_id)) or str(job_id) in (".", ".."):
        raise ValueError(f"bad job id {job_id!r}")
    return os.path.join(JOBS, job_id)


def _job_write(d, st):
    import json, os
    with open(os.path.join(d, "state.json.tmp"), "w") as f:
        json.dump(st, f, indent=1)
    os.replace(os.path.join(d, "state.json.tmp"), os.path.join(d, "state.json"))


def _read_json(p):
    import json
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


JOB_QUEUED_STALE_S = 3600


class _JobLock:
    """Exclusive lock on one job's directory, so checking and changing its state is atomic."""

    def __init__(self, d):
        self.d = d

    def __enter__(self):
        import fcntl, os
        os.makedirs(self.d, exist_ok=True)
        self.f = open(os.path.join(self.d, ".lock"), "w")
        fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        import fcntl
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def job_queue(job_id):
    """Called (client.run) just before the job's task is submitted: reserves the id with a
    'queued' record holding a fresh token, so a poll between submit and start sees a pending
    job, and a second submission of the same id is refused. Returns the token, or None."""
    import os, time, uuid
    d = _job_dir(job_id)
    with _JobLock(d):
        if job_view(_read_json(os.path.join(d, "state.json")), time.time())["state"] in ("running", "queued"):
            return None
        token = uuid.uuid4().hex
        _job_write(d, {"job_id": job_id, "state": "queued", "token": token, "queued": time.time(),
                       "heartbeat": time.time()})
        return token


def _beat_run(argv, log, d, st, timeout_s, heartbeat_s):
    """A setup command, with the job's heartbeat kept up while it runs."""
    import subprocess, time
    p = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
    t_end = time.time() + timeout_s
    while p.poll() is None:
        if time.time() > t_end:
            p.kill()
            break
        st["heartbeat"] = time.time()
        _job_write(d, st)
        time.sleep(min(5, heartbeat_s))
    return p.wait()


def _load_by_path(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cluster_env(work):
    """The env a job's compute.py run_map needs to send its chunks to this cluster's workers: the scheduler address
    and this worker's TLS credentials (compute.export_worker_env, from the shipped tree, loaded by path under a private
    name), written outside the job's out/ so they are never fetched or stored."""
    import os
    p = os.path.join(work, "scripts", "compute.py")
    if not os.path.exists(p):
        raise RuntimeError("cluster compute needs the shipped tree's scripts/compute.py")
    return _load_by_path("_ma_job_compute", p).export_worker_env(os.path.join(os.path.dirname(work), ".tls"))


def _shutdown_cluster():
    """Stop this cluster from inside one of its tasks (as run_to_disk does once every run is stored).
    Idempotent: when the cluster is already stopping (the launcher stopped it first), the
    request is dropped, never raised."""
    try:
        from distributed import get_client
        get_client().shutdown()
    except Exception:  # noqa: BLE001 -- already stopping: nothing left to stop
        pass


def _job_shutdown(grace_s):
    """The job's own stop, after `grace_s` (so a launcher polling the job reads its final state
    and stops the cluster itself first)."""
    import time
    if grace_s:
        time.sleep(grace_s)
    _shutdown_cluster()


COMPILED_CACHE_DIRS = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".numba_cache"})
SCRATCH_CACHE_DIRS = COMPILED_CACHE_DIRS | frozenset({"_cache"})
SCRATCH_CACHE_COMPILED_EXTS = (".nbc", ".nbi", ".pyc", ".pyo")
SCRATCH_CACHE_PICKLE_EXTS = (".pkl", ".pickle")


def _is_atomic_temp_name(name: str) -> bool:
    nl = str(name or "").lower()
    return (nl.startswith(".") and nl.endswith(".tmp")) or nl.endswith(".part")


def _load_protected_out_rels(out_root: str) -> set[str]:
    """Return out-relative paths protected by holdout_seal_audit.json or v3_handoff.json (never dropped as scratch)."""
    import json, os
    prot: set[str] = set()
    for base in (os.path.join(out_root, "app"), out_root):
        pfx = "app/" if base != out_root else ""
        sa_p = os.path.join(base, "output", "holdout_seal_audit.json")
        if os.path.isfile(sa_p) and not os.path.islink(sa_p):
            try:
                doc = json.load(open(sa_p, encoding="utf-8"))
                if isinstance(doc, dict) and isinstance(doc.get("pre_holdout_freeze_files"), list):
                    for rel in doc["pre_holdout_freeze_files"]:
                        if isinstance(rel, str) and rel.strip():
                            prot.add(f"{pfx}model/{rel.strip().lstrip('/')}")
            except Exception:
                pass
        ho_p = os.path.join(base, "v3_handoff.json")
        if os.path.isfile(ho_p) and not os.path.islink(ho_p):
            try:
                hdoc = json.load(open(ho_p, encoding="utf-8"))
                if isinstance(hdoc, dict) and isinstance(hdoc.get("files"), dict):
                    for rel in hdoc["files"]:
                        if isinstance(rel, str) and rel.strip():
                            prot.add(f"{pfx}{rel.strip().lstrip('/')}")
            except Exception:
                pass
    return prot


def is_scratch_cache_path(rel: str, *, protected_rels: set[str] | None = None) -> bool:
    """True for ephemeral scratch/compiled cache artifacts excluded from poll syncs & --store uploads by default.

    Preserves everything under `data_collected/`, `output/*.pkl` (frozen posterior state), `.py` sources, and protected frozen/handoff files.
    """
    norm = str(rel or "").replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    norm = norm.lstrip("/")
    if norm.startswith("out/"):
        norm = norm[4:]
    if protected_rels and norm in protected_rels:
        return False
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return False
    parents, name = parts[:-1], parts[-1]
    if _is_atomic_temp_name(name):
        return True
    # Never exclude empirical datasets or files under data_collected/
    if "data_collected" in parents:
        return False
    name_l = name.lower()
    if "__pycache__" in parents or name_l.endswith(SCRATCH_CACHE_COMPILED_EXTS):
        return True
    # Never drop executable .py source files inside _cache / .numba_cache / etc.
    if name_l.endswith(".py"):
        return False
    if any(p in COMPILED_CACHE_DIRS for p in parents):
        return True
    # Model scratch _cache/ non-.py files and unfrozen model/*.pkl scratch pickles ONLY (never output/*.pkl!)
    in_model = "model" in parents
    if in_model and ("_cache" in parents or name_l.endswith(SCRATCH_CACHE_PICKLE_EXTS)):
        return True
    return False


def store_outputs(out, prefix, account, store, beat=None, include_scratch_cache=False):
    """Upload every file under `out` (no links; never a sensitive path: store.is_sensitive_path;
    excluding ephemeral scratch caches unless `include_scratch_cache=True`) to <prefix>/<rel>,
    then read each back from storage and compare sha256 with the local file. Returns
    {"prefix", "files": {rel: sha256}, "skipped", "verified", "why"}; any error is recorded, not raised."""
    import os, tempfile
    sha = _sha_file           # block by block: an output file is never read whole (v2 autonomy 1E-i)
    rec = {"prefix": prefix, "files": {}, "skipped": [], "verified": False, "why": ""}
    skipped_scratch = 0
    try:
        if os.path.islink(out):
            rec["why"] = "output root must not be a symlink"
            return rec
        protected_rels = _load_protected_out_rels(out)
        rels = []
        for root, dirs, fns in os.walk(out):
            rel_dir = os.path.relpath(root, out).replace(os.sep, "/")
            dir_parts = [] if rel_dir in (".", "") else [p for p in rel_dir.split("/") if p]
            in_data = "data_collected" in dir_parts
            kept_dirs = []
            for dn in sorted(dirs):
                dp = os.path.join(root, dn)
                sub_rel = f"{rel_dir}/{dn}" if dir_parts else dn
                if os.path.islink(dp):
                    rec["skipped"].append(sub_rel + "/")
                    continue
                if not include_scratch_cache and not in_data and dn == "__pycache__":
                    rec["skipped"].append(sub_rel + "/")
                    skipped_scratch += 1
                    continue
                kept_dirs.append(dn)
            dirs[:] = kept_dirs
            for fn in sorted(fns):
                p = os.path.join(root, fn)
                rel = os.path.relpath(p, out).replace(os.sep, "/")
                if os.path.islink(p) or store.is_sensitive_path(rel) or _is_atomic_temp_name(fn):
                    rec["skipped"].append(rel)
                elif not include_scratch_cache and is_scratch_cache_path(rel, protected_rels=protected_rels):
                    rec["skipped"].append(rel)
                    skipped_scratch += 1
                else:
                    rels.append(rel)
        rec["skipped"].sort()
        if skipped_scratch:
            rec["skipped_scratch_count"] = skipped_scratch
        _san = getattr(store, "sanitize_blob_path", None)
        blob_map = {}
        used_blobs = set()
        renamed = {}
        for rel in sorted(rels):
            raw_blob = f"{prefix}/{rel}"
            safe_blob = _san(raw_blob) if callable(_san) else raw_blob
            if safe_blob in used_blobs:
                import hashlib as _hl
                h10 = _hl.sha256(rel.encode("utf-8", errors="replace")).hexdigest()[:10]
                stem, dot, ext = safe_blob.rpartition(".")
                safe_blob = f"{stem}_{h10}.{ext}" if (dot and "/" not in ext and len(ext) <= 12) else f"{safe_blob}_{h10}"
            used_blobs.add(safe_blob)
            blob_map[rel] = safe_blob
            if safe_blob != raw_blob:
                renamed[rel] = safe_blob
        if renamed:
            rec["blob_map"] = renamed
        for rel in sorted(rels):
            store.upload_retry(os.path.join(out, rel), blob_map[rel], account)
            rec["files"][rel] = sha(os.path.join(out, rel))
            if beat:
                beat()
        bad = []
        with tempfile.TemporaryDirectory() as td:
            for rel, h in rec["files"].items():
                back = os.path.join(td, "back")
                store.download(blob_map[rel], back, account)
                if sha(back) != h:
                    bad.append(rel)
                if beat:
                    beat()
        if bad:
            rec["why"] = f"{len(bad)} stored copies differ from the job's files (sha256), e.g. {bad[:3]}"
        elif not rec["files"]:
            rec["why"] = "the job wrote no outputs to store"
        else:
            rec["verified"] = True
    except Exception as e:  # noqa: BLE001 -- unverified, never raised: the cluster then idles out for collection
        rec["why"] = f"{type(e).__name__}: {e}"[:300]
    return rec


def job_task(job_id, code, cmd, secrets=None, max_hours=24.0, setup_sdk=False, heartbeat_s=30, token=None,
             cluster_compute=False, store=None, shutdown_when_stored=False, store_mod=None,
             shutdown_grace_s=0, shutdown_always=False, include_scratch_cache=False):
    """The job, as a dask task (see _job_task). With `shutdown_always`, a job that claimed its
    id and then ends in any way (an exception included, e.g. a state write on a full disk)
    requests its cluster's stop exactly once; a refused submission stops nothing."""
    ctl = {"claimed": False, "stopped": False}
    try:
        return _job_task(job_id, code, cmd, secrets, max_hours, setup_sdk, heartbeat_s, token, cluster_compute,
                         store, shutdown_when_stored, store_mod, shutdown_grace_s, shutdown_always, ctl,
                         include_scratch_cache=include_scratch_cache)
    finally:
        if shutdown_always and ctl["claimed"] and not ctl["stopped"]:
            _job_shutdown(shutdown_grace_s)


def _job_task(job_id, code, cmd, secrets, max_hours, setup_sdk, heartbeat_s, token, cluster_compute, store,
              shutdown_when_stored, store_mod, shutdown_grace_s, shutdown_always, ctl,
              include_scratch_cache=False):
    """The job, as a dask task: claim the id (the 'queued' record with this submission's
    token; with no token, an id that is neither queued nor running), unpack `code` (a
    tar.gz, or None), run `cmd` (a shell string or an argv list) in it with JOB_OUT set,
    heartbeat into state.json throughout, stop it after `max_hours`. Secrets go to the
    job's environment only, never to a file. The state record is replaced, never removed.

    Batch mode (one cluster, one scheduler, N workers): `cluster_compute` gives the job the
    cluster's scheduler, so its compute.py run_map spreads chunks over every worker of this
    cluster; `store` ({"prefix", "account"}) uploads $JOB_OUT to storage when the job ends and
    reads every file back (store_outputs); `shutdown_when_stored` then stops the cluster from
    here, but only for a job that is done with every output verified in storage. Otherwise
    the cluster is left to its idle timeout, so the outputs can still be collected. None of
    this depends on the laptop. `shutdown_always` (`vm_job.py run` without --keep-on-failure)
    stops the cluster at the end whatever the outcome: failed, timed out, unverified, or a
    command that cannot start. `shutdown_grace_s` delays either stop (the final state is
    already written), so a poller (`vm_job.py run`) reads the final state and stops the
    cluster itself; with no poller, the job still stops it after the grace period."""
    import io, os, re, shutil, signal, subprocess, sys, tarfile, time
    d = _job_dir(job_id)
    with _JobLock(d):
        raw = _read_json(os.path.join(d, "state.json")) or {}
        cur = job_view(raw or None, time.time())
        if token is not None:
            ok = cur["state"] == "queued" and raw.get("token") == token
        else:
            ok = cur["state"] not in ("running", "queued")
        if not ok:
            return {"job_id": job_id, "state": "refused", "why": f"the id is {cur['state']} under another submission"}
        ctl["claimed"] = True     # from here every way out requests the stop (job_task)
        work, out = os.path.join(d, "work"), os.path.join(d, "out")
        for sub in (work, out, os.path.join(d, "job.log")):
            if os.path.isdir(sub):
                shutil.rmtree(sub, ignore_errors=True)
            elif os.path.exists(sub):
                os.remove(sub)
        os.makedirs(work)
        os.makedirs(out)
        t0 = time.time()
        st = {"job_id": job_id, "state": "running", "started": t0, "heartbeat": t0, "max_hours": max_hours,
              "cmd": cmd if isinstance(cmd, str) else " ".join(cmd), "token": token}
        _job_write(d, st)
    try:
        if code:
            with tarfile.open(fileobj=io.BytesIO(code), mode="r:gz") as tf:
                if hasattr(tarfile, "data_filter"):
                    tf.extractall(work, filter="data")
                else:
                    root_r = os.path.realpath(work)
                    for m in tf.getmembers():
                        if m.issym() or m.islnk() or m.isdev() or m.isfifo() or os.path.isabs(m.name) or ".." in m.name.split("/"):
                            raise ValueError(f"Unsafe tar member: {m.name!r}")
                        dst = os.path.realpath(os.path.join(root_r, m.name))
                        if dst != root_r and not dst.startswith(root_r + os.sep):
                            raise ValueError(f"Tar path traversal rejected: {m.name!r}")
                    tf.extractall(work)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "OPENAI", "AZ_", "AZURE_"))}
        env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env.get("PATH", "/usr/bin:/bin")
        env.update(secrets or {})
        env["JOB_OUT"] = out
        if cluster_compute:
            env.update(_cluster_env(work))
        with open(os.path.join(d, "job.log"), "ab", buffering=0) as log:
            if setup_sdk and os.path.exists(os.path.join(work, "requirements.txt")):   # dev_vm.py's SDK pin
                pins = [ln.split("#")[0].strip() for ln in open(os.path.join(work, "requirements.txt"))
                        if re.match(r"\s*claude-agent-sdk==", ln)]
                if pins:
                    _beat_run([sys.executable, "-m", "pip", "install", "-q", *pins], log, d, st, 600, heartbeat_s)
            p = subprocess.Popen(cmd, shell=isinstance(cmd, str), cwd=work, env=env, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
            st["pid"] = p.pid
            t_end, beat = t0 + max_hours * 3600, 0.0
            while p.poll() is None:
                now = time.time()
                if now > t_end:
                    st["timed_out"] = True
                    try:
                        os.killpg(p.pid, signal.SIGTERM)
                        p.wait(30)
                    except (ProcessLookupError, subprocess.TimeoutExpired):
                        try:
                            os.killpg(p.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    break
                if now - beat >= heartbeat_s:
                    st["heartbeat"], beat = now, now
                    _job_write(d, st)
                time.sleep(min(5, heartbeat_s))
            rc = p.wait()
    except Exception as e:  # noqa: BLE001 — a job that cannot start is recorded, not lost
        st.update(state="failed", error=f"{type(e).__name__}: {e}"[:500], ended=time.time(), heartbeat=time.time(),
                  shutdown=bool(shutdown_always))
        try:
            _job_write(d, st)
        finally:   # a failed write (disk full) never skips the stop
            if shutdown_always:
                ctl["stopped"] = True
                _job_shutdown(shutdown_grace_s)
        return st
    final = dict(state="timed_out" if st.get("timed_out") else ("done" if rc == 0 else "failed"), rc=rc,
                 ended=time.time(), duration_s=round(time.time() - t0))
    if store:
        import threading
        lock, done_ev = threading.Lock(), threading.Event()

        def beat():
            with lock:
                st["heartbeat"] = time.time()
                _job_write(d, st)

        def beater():   # one upload or read-back can take longer than JOB_STALE_S: never read as 'lost'
            while not done_ev.wait(heartbeat_s):
                beat()
        t = threading.Thread(target=beater, daemon=True)
        t.start()
        try:
            smod = store_mod or _load_by_path("_ma_job_results_store", os.path.join(work, "scripts",
                                                                                     "results_store.py"))
        except Exception as e:  # noqa: BLE001
            stored = {"prefix": store.get("prefix"), "verified": False,
                      "why": f"no results_store in the shipped tree ({type(e).__name__}: {e})"[:300]}
        else:
            stored = store_outputs(
                out, store["prefix"], store.get("account"), smod, beat,
                include_scratch_cache=include_scratch_cache,
            )
        finally:
            done_ev.set()
            t.join()
        st["stored"] = stored
    st.update(final, heartbeat=time.time())
    down = bool(shutdown_always or (shutdown_when_stored and st["state"] == "done"
                                    and (st.get("stored") or {}).get("verified")))
    st["shutdown"] = down
    try:
        _job_write(d, st)
    finally:   # a failed final-state write (disk full) never skips the stop
        if down:
            ctl["stopped"] = True
            _job_shutdown(shutdown_grace_s)
    return st


def job_view(st, now, stale_s=JOB_STALE_S, queued_stale_s=JOB_QUEUED_STALE_S):
    """The job's state as seen now: a 'running' record whose heartbeat stopped is 'lost'
    (the VM restarted or the task was cancelled), as is a 'queued' one whose task has not
    started within `queued_stale_s` (it may wait behind another job until then); no record
    is 'missing'. The submission token is internal and not shown."""
    if not isinstance(st, dict) or "state" not in st:
        return {"state": "missing"}
    v = {k: x for k, x in st.items() if k != "token"}
    if v["state"] == "running" and now - float(v.get("heartbeat") or 0) > stale_s:
        v["state"] = "lost"
    if v["state"] == "queued" and now - float(v.get("queued") or 0) > queued_stale_s:
        v["state"] = "lost"
    return v


def job_state(job_id, include_scratch_cache=False):
    """State, log tail, and the manifest of fetchable files ({rel: [size, mtime]})."""
    import os, time
    d = _job_dir(job_id)
    st = job_view(_read_json(os.path.join(d, "state.json")), time.time())
    files = {}
    if os.path.exists(os.path.join(d, "job.log")):
        s = os.stat(os.path.join(d, "job.log"))
        files["job.log"] = [s.st_size, s.st_mtime]
    out_root = os.path.join(d, "out")
    if os.path.isdir(out_root) and not os.path.islink(out_root):
        protected_rels = _load_protected_out_rels(out_root)
        for root, dirs, fns in os.walk(out_root):
            rel_dir = os.path.relpath(root, out_root).replace(os.sep, "/")
            dir_parts = [] if rel_dir in (".", "") else [p for p in rel_dir.split("/") if p]
            in_data = "data_collected" in dir_parts
            dirs[:] = [
                dn for dn in dirs
                if not os.path.islink(os.path.join(root, dn))
                and (include_scratch_cache or in_data or dn != "__pycache__")
            ]
            for fn in fns:
                if _is_atomic_temp_name(fn):
                    continue
                p = os.path.join(root, fn)
                if os.path.islink(p):
                    continue
                rel_out = os.path.relpath(p, out_root).replace(os.sep, "/")
                if not include_scratch_cache and is_scratch_cache_path(rel_out, protected_rels=protected_rels):
                    continue
                try:
                    s = os.stat(p)
                except OSError:
                    continue
                files[os.path.relpath(p, d)] = [s.st_size, s.st_mtime]
    tail = ""
    if "job.log" in files:
        with open(os.path.join(d, "job.log"), "rb") as f:
            f.seek(max(0, files["job.log"][0] - 2000))
            tail = f.read().decode("utf-8", "replace")
    return {"state": st, "files": files, "log_tail": tail}


def job_chunk(job_id, rel, offset, length):
    """Bytes of one job file: job.log or a file under out/ (no links, no path escapes)."""
    import os
    d = os.path.realpath(_job_dir(job_id))
    p = os.path.realpath(os.path.join(d, rel))
    if not (rel == "job.log" or p.startswith(os.path.join(d, "out") + os.sep)) or os.path.islink(os.path.join(d, rel)):
        raise ValueError(f"not a job output: {rel!r}")
    with open(p, "rb") as f:
        f.seek(offset)
        return f.read(length)
