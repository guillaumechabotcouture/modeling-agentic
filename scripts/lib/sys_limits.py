#!/usr/bin/env python3
"""Container-aware CPU & memory limit detection (Linux cgroup v2/v1, cpuset affinity, reclaimable cache).

    python3 scripts/lib/sys_limits.py --self-test

Shared by `scripts/compute_worker.py`, `toolkit/engines/built/worker.py`,
`toolkit/analysis/compute_router.py`, and `toolkit/analysis/factorized_calibration.py`
so nested cgroup containers never over-spawn host CPUs or ignore container RAM ceilings.
"""
from __future__ import annotations

import os
import sys
from collections.abc import Callable


def _read_text(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None


def _cgroup_v2_rel(proc_cgroup: str = "/proc/self/cgroup", reader: Callable[[str], str | None] = _read_text) -> str | None:
    """Return this process's cgroup v2 relative path (e.g. 'system.slice/docker-foo.scope'), or None."""
    txt = reader(proc_cgroup)
    if txt is None:
        return None
    for line in txt.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[0] == "0" and parts[1] == "":
            return parts[2].strip("/")
    return None


def _cgroup_v1_entry(
    controller: str,
    proc_cgroup: str = "/proc/self/cgroup",
    reader: Callable[[str], str | None] = _read_text,
) -> tuple[str | None, str | None]:
    """Return `(mount_subsys, rel_path)` for cgroup v1 `controller` (supporting combined mounts like `cpu,cpuacct`)."""
    txt = reader(proc_cgroup)
    if txt is None:
        return None, None
    for line in txt.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and controller in parts[1].split(","):
            return parts[1].strip("/"), parts[2].strip("/")
    return None, None


def _cgroup_v1_rel(controller: str, proc_cgroup: str = "/proc/self/cgroup", reader: Callable[[str], str | None] = _read_text) -> str | None:
    return _cgroup_v1_entry(controller, proc_cgroup, reader)[1]


def _cgroup_v1_roots(
    controller: str,
    mount_subsys: str | None,
    cgroup_root: str,
    reader: Callable[[str], str | None] = _read_text,
) -> list[str]:
    """Candidate cgroup v1 controller roots, honoring combined mounts (e.g. `cpu,cpuacct`) and `/proc/self/mountinfo`."""
    roots: list[str] = []
    mi = reader("/proc/self/mountinfo") if cgroup_root == "/sys/fs/cgroup" else None
    if mi:
        for line in mi.splitlines():
            if " - " not in line:
                continue
            left, right = line.split(" - ", 1)
            lparts, rparts = left.split(), right.split()
            if len(lparts) >= 5 and len(rparts) >= 3 and rparts[0] == "cgroup":
                opts = set(rparts[2].split(","))
                if controller in opts:
                    mp = lparts[4]
                    if mp not in roots:
                        roots.append(mp)
    for sub in dict.fromkeys(x for x in (mount_subsys, controller, f"{controller},cpuacct" if controller == "cpu" else None, f"cpuacct,{controller}" if controller == "cpu" else None) if x):
        cand = os.path.join(cgroup_root, sub)
        if cand not in roots:
            roots.append(cand)
    return roots


def _ancestor_dirs(root: str, rel: str | None) -> list[str]:
    """Return `[root/rel, ..., root]` (leaf to root, deduplicated) so ancestor quotas are always respected."""
    dirs: list[str] = []
    if rel:
        cur = rel.strip("/")
        while cur:
            dirs.append(os.path.join(root, cur))
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    dirs.append(root)
    return dirs


def _affinity_cpus() -> int | None:
    try:
        aff = os.sched_getaffinity(0)  # type: ignore[attr-defined]
        if aff:
            return max(1, len(aff))
    except (AttributeError, OSError):
        pass
    return None


def effective_cpu_count(
    *,
    cgroup_root: str = "/sys/fs/cgroup",
    proc_cgroup: str = "/proc/self/cgroup",
    host_cpus: int | None = None,
    affinity_cpus: int | None = None,
    _reader: Callable[[str], str | None] = _read_text,
) -> int:
    """Effective CPU count respecting `sched_getaffinity` and nested Linux cgroup v2/v1 CPU quotas."""
    bound = max(1, int(host_cpus if host_cpus is not None else (os.cpu_count() or 1)))
    aff = affinity_cpus if affinity_cpus is not None else _affinity_cpus()
    if aff is not None and aff > 0:
        bound = min(bound, int(aff))

    # cgroup v2: walk leaf -> root and take the tightest finite cpu.max quota
    v2_rel = _cgroup_v2_rel(proc_cgroup, _reader)
    found_v2 = False
    for d in _ancestor_dirs(cgroup_root, v2_rel):
        txt = _reader(os.path.join(d, "cpu.max"))
        if txt is None:
            continue
        found_v2 = True
        raw = txt.split()
        if len(raw) >= 2 and raw[0] != "max":
            try:
                q, p = int(raw[0]), int(raw[1])
            except ValueError:
                continue
            if q > 0 and p > 0:
                bound = min(bound, max(1, (q + p - 1) // p))

    # cgroup v1 fallback when v2 cpu.max is absent (supporting combined `cpu,cpuacct` mounts)
    if not found_v2:
        v1_sub, v1_rel = _cgroup_v1_entry("cpu", proc_cgroup, _reader)
        for v1_root in _cgroup_v1_roots("cpu", v1_sub, cgroup_root, _reader):
            for d in _ancestor_dirs(v1_root, v1_rel):
                qt = _reader(os.path.join(d, "cpu.cfs_quota_us"))
                pt = _reader(os.path.join(d, "cpu.cfs_period_us"))
                if qt is None or pt is None:
                    continue
                try:
                    q, p = int(qt.strip()), int(pt.strip())
                except ValueError:
                    continue
                if q > 0 and p > 0:
                    bound = min(bound, max(1, (q + p - 1) // p))

    return max(1, int(bound))


def _parse_stat_key(path: str, key: str, reader: Callable[[str], str | None] = _read_text) -> int:
    txt = reader(path)
    if not txt:
        return 0
    for line in txt.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == key:
            try:
                return max(0, int(parts[1]))
            except ValueError:
                return 0
    return 0


def cgroup_avail_mb(
    *,
    cgroup_root: str = "/sys/fs/cgroup",
    proc_cgroup: str = "/proc/self/cgroup",
    _reader: Callable[[str], str | None] = _read_text,
) -> float | None:
    """Remaining container memory headroom (MB) across nested cgroup v2/v1 ancestors, adding back
    reclaimable `inactive_file` page cache. Returns `0.0` when exhausted, or `None` if unconstrained."""
    tightest: float | None = None

    # cgroup v2: leaf -> root
    v2_rel = _cgroup_v2_rel(proc_cgroup, _reader)
    found_v2 = False
    for d in _ancestor_dirs(cgroup_root, v2_rel):
        lim_s = _reader(os.path.join(d, "memory.max"))
        cur_s = _reader(os.path.join(d, "memory.current"))
        if lim_s is None or cur_s is None:
            continue
        found_v2 = True
        lim_s = lim_s.strip()
        if lim_s == "max":
            continue
        try:
            lim = int(lim_s)
            cur = int(cur_s.strip())
        except ValueError:
            continue
        if lim <= 0 or lim >= (1 << 60):
            continue
        reclaimable = _parse_stat_key(os.path.join(d, "memory.stat"), "inactive_file", _reader)
        eff_used = max(0, cur - reclaimable)
        avail = max(0.0, (lim - eff_used) / float(1 << 20))
        tightest = avail if tightest is None else min(tightest, avail)

    # cgroup v1 fallback
    if not found_v2:
        v1_rel = _cgroup_v1_rel("memory", proc_cgroup, _reader)
        v1_root = os.path.join(cgroup_root, "memory")
        for d in _ancestor_dirs(v1_root, v1_rel):
            lim_s = _reader(os.path.join(d, "memory.limit_in_bytes"))
            cur_s = _reader(os.path.join(d, "memory.usage_in_bytes"))
            if lim_s is None or cur_s is None:
                continue
            try:
                lim = int(lim_s.strip())
                cur = int(cur_s.strip())
            except ValueError:
                continue
            if lim <= 0 or lim >= (1 << 60):
                continue
            reclaimable = _parse_stat_key(os.path.join(d, "memory.stat"), "total_inactive_file", _reader)
            eff_used = max(0, cur - reclaimable)
            avail = max(0.0, (lim - eff_used) / float(1 << 20))
            tightest = avail if tightest is None else min(tightest, avail)

    return tightest


def _self_test() -> int:
    fails: list[str] = []

    def ok(cond: bool, msg: str) -> None:
        print(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    fs = {
        "/proc/self/cgroup": "0::/slice/leaf\n",
        "/sys/fs/cgroup/cpu.max": "max 100000\n",
        "/sys/fs/cgroup/slice/cpu.max": "400000 100000\n",
        "/sys/fs/cgroup/slice/leaf/cpu.max": "200000 100000\n",
        "/sys/fs/cgroup/slice/leaf/memory.max": f"{4096 * (1 << 20)}\n",
        "/sys/fs/cgroup/slice/leaf/memory.current": f"{3596 * (1 << 20)}\n",
        "/sys/fs/cgroup/slice/leaf/memory.stat": f"anon 2596000000\ninactive_file {1000 * (1 << 20)}\n",
    }
    rd = fs.get
    c1 = effective_cpu_count(host_cpus=16, affinity_cpus=16, _reader=rd)
    c2 = effective_cpu_count(host_cpus=16, affinity_cpus=1, _reader=rd)
    ok(c1 == 2 and c2 == 1, f"SL1 nested cgroup v2 CPU quota + affinity ({c1}, {c2})")

    fs["/sys/fs/cgroup/slice/cpu.max"] = "300000 100000\n"
    fs["/sys/fs/cgroup/slice/leaf/cpu.max"] = "max 100000\n"
    c3 = effective_cpu_count(host_cpus=16, affinity_cpus=16, _reader=rd)
    ok(c3 == 3, f"SL2 ancestor cgroup v2 quota enforced when leaf is max ({c3})")

    m1 = cgroup_avail_mb(_reader=rd)
    ok(m1 is not None and abs(m1 - 1500.0) < 1.0, f"SL3 reclaimable inactive_file added back ({m1})")

    fs["/sys/fs/cgroup/slice/leaf/memory.current"] = f"{4096 * (1 << 20)}\n"
    fs["/sys/fs/cgroup/slice/leaf/memory.stat"] = "inactive_file 0\n"
    m0 = cgroup_avail_mb(_reader=rd)
    ok(m0 == 0.0, f"SL4 exhausted container memory returns 0.0 (not None) ({m0!r})")

    # cgroup v1 fallback
    fs_v1 = {
        "/proc/self/cgroup": "2:cpu,cpuacct:/pod1\n3:memory:/pod1\n",
        "/sys/fs/cgroup/cpu/pod1/cpu.cfs_quota_us": "200000\n",
        "/sys/fs/cgroup/cpu/pod1/cpu.cfs_period_us": "100000\n",
        "/sys/fs/cgroup/memory/pod1/memory.limit_in_bytes": f"{2048 * (1 << 20)}\n",
        "/sys/fs/cgroup/memory/pod1/memory.usage_in_bytes": f"{1536 * (1 << 20)}\n",
        "/sys/fs/cgroup/memory/pod1/memory.stat": f"total_inactive_file {256 * (1 << 20)}\n",
    }
    cv1 = effective_cpu_count(host_cpus=8, affinity_cpus=8, _reader=fs_v1.get)
    mv1 = cgroup_avail_mb(_reader=fs_v1.get)
    ok(cv1 == 2 and mv1 is not None and abs(mv1 - 768.0) < 1.0, f"SL5 nested cgroup v1 CPU + RAM ({cv1}, {mv1})")

    # Combined cgroup v1 `cpu,cpuacct` mount with no `cpu` alias
    fs_v1_comb = {
        "/proc/self/cgroup": "2:cpu,cpuacct:/pod2\n",
        "/sys/fs/cgroup/cpu,cpuacct/pod2/cpu.cfs_quota_us": "100000\n",
        "/sys/fs/cgroup/cpu,cpuacct/pod2/cpu.cfs_period_us": "100000\n",
    }
    cv1_comb = effective_cpu_count(host_cpus=8, affinity_cpus=8, _reader=fs_v1_comb.get)
    ok(cv1_comb == 1, f"SL6 combined cgroup v1 cpu,cpuacct mount enforces quota without cpu symlink ({cv1_comb})")

    if fails:
        print(f"FAILED: {len(fails)} case(s)")
        return 1
    print("OK: all self-test cases passed.")
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--self-test"]:
        sys.exit(_self_test())
    print(__doc__)
