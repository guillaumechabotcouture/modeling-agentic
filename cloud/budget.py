"""Cloud VM type pricing/resolution and read-only Coiled spend visibility.

No launch limits, no signed budget records, and no macOS Keychain dependency (Issue #567):
any contributor on macOS, Linux, or CI can launch Coiled VMs with any cluster name and no
private key or signed file.

What this module provides:
  1. VM pricing & type resolution (`cloud/vm_prices.yaml`): maps `--cpu` / `--memory` requests
     to known Azure VM types (`resolve_vm_types`, `vm_types_for`, `scheduler_vm_types`,
     `vm_table`, `load_prices`, `fallback_bound`, `unpriced`).
  2. Read-only Coiled spend accounting (`spend`, `job_meter`, `lifetime_meter`, `status` CLI):
     measures billed + live estimated USD for any cluster, prefix, optional scope in
     `cloud/budget_scopes.yaml`, or the entire workspace.
  3. Optional advisory projections & alerts (`cap_level`, `cap_projection`, `alert`,
     `read_alerts`): when a caller explicitly passes `--cap-usd`, crossings are logged as
     informational warnings in `spend_alerts.jsonl` — never launch refusals or cluster stops.

Usage:
    python3 cloud/budget.py status [--scope ev | --prefix my- | --days 14]
    python3 cloud/budget.py alerts [--last 50]
    python3 cloud/budget.py --self-test
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from worker_side import WORKSPACE, state_of  # noqa: E402

BUDGET_DIR = os.path.expanduser("~/.config/modeling-agentic")
SCOPES_FILE = os.path.join(HERE, "budget_scopes.yaml")
PRICES_FILE = os.path.join(HERE, "vm_prices.yaml")
USD_PER_CREDIT = 0.061
RATE_SAMPLE = 5
DEFAULT_FLOOR_USD_PER_HOUR = 1.0
DEFAULT_WINDOW_DAYS = 14.0
CAP_ALERT_MULTIPLE = 1.5
ALERTS_FILE = "spend_alerts.jsonl"
CLOCK_SKEW_S = 30
OBSERVED_VM_TYPES = ("Standard_D2_v5", "Standard_E8s_v5", "Standard_D32_v5", "Standard_D64_v5", "Standard_F8s_v2")
ENDED = ("stopped", "error")
SCHEDULER_CPU, SCHEDULER_MEMORY = 2, "8 GiB"


class BudgetError(Exception):
    """Raised on malformed VM pricing tables, invalid VM requests, or unreadable Coiled records."""


def _ts(v):
    """An ISO time as epoch seconds (UTC when it has no zone), or None."""
    import datetime as dt
    try:
        t = dt.datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return (t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)).timestamp()


def _iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def _num(x, what, minimum=None) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise BudgetError(f"{what} is not a number: {x!r}")
    if minimum is not None and x < minimum:
        raise BudgetError(f"{what} is below {minimum}: {x!r}")
    return float(x)


def _scope_name(scope) -> str:
    if not isinstance(scope, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,40}", scope):
        raise BudgetError(f"bad scope name {scope!r}")
    return scope


class _Env:
    """Where alerts live and what reads Coiled. Production uses defaults; --self-test swaps it."""

    def __init__(self, budget_dir=BUDGET_DIR, source=None, clock=time.time,
                 scopes=SCOPES_FILE, prices=PRICES_FILE):
        self.budget_dir = budget_dir
        self.source = source
        self.clock = clock
        self.scopes = scopes
        self.prices = prices

    def path(self, name):
        return os.path.join(self.budget_dir, name)

    def coiled(self):
        return self.source or CoiledSource()


_ENV = _Env()


# ---- advisory cap projections & alerts -------------------------------------------------------


def cap_level(usd, cap_usd) -> str:
    """'under_cap', 'over_cap' (at or past the cap) or 'far_over_cap' (at or past CAP_ALERT_MULTIPLE x it)."""
    return "far_over_cap" if usd >= CAP_ALERT_MULTIPLE * cap_usd else "over_cap" if usd >= cap_usd else "under_cap"


def alert(kind, **fields) -> dict:
    """Record an informational spend alert line in <budget dir>/spend_alerts.jsonl and print it. Never raises."""
    rec = {"at": _iso(time.time()), "kind": str(kind), **fields}
    path = _ENV.path(ALERTS_FILE)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
    except OSError as e:
        print(f"SPEND ALERT (not recorded: {type(e).__name__}: {e})", flush=True)
    print(f"SPEND ALERT {kind}: " + ", ".join(f"{k}={v}" for k, v in fields.items()), flush=True)
    return rec


def read_alerts(path=None) -> list:
    """Every recorded spend alert, oldest first; a line that does not parse is kept as {'unreadable': line}."""
    out = []
    try:
        with open(path or _ENV.path(ALERTS_FILE), encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    try:
                        out.append(json.loads(ln))
                    except ValueError:
                        out.append({"unreadable": ln.strip()[:200]})
    except OSError:
        pass
    return out


def cap_projection(readings, cap_usd, deadline=None) -> dict:
    """Advisory spend projection from [(unix time, usd), ...] readings."""
    t, usd = readings[-1]
    rate = None
    if len(readings) >= 2 and t > readings[0][0]:
        rate = max(0.0, (usd - readings[0][1]) / ((t - readings[0][0]) / 3600))

    def hours_to(x):
        return round(max(0.0, x - usd) / rate, 2) if rate else None

    return {
        "at": _iso(t),
        "usd": round(usd, 2),
        "cap_usd": round(float(cap_usd), 2),
        "level": cap_level(usd, cap_usd),
        "alert_multiple": CAP_ALERT_MULTIPLE,
        "usd_per_hour": round(rate, 4) if rate is not None else None,
        "hours_to_cap": hours_to(cap_usd),
        "hours_to_far_over_cap": hours_to(CAP_ALERT_MULTIPLE * cap_usd),
        "projected_usd_at_deadline": (
            round(usd + rate * max(0.0, deadline - t) / 3600, 2)
            if rate is not None and deadline
            else None
        ),
    }


# ---- optional scope prefixes & VM pricing table ----------------------------------------------


def load_scopes(path=SCOPES_FILE) -> dict:
    import yaml
    try:
        with open(path, encoding="utf-8") as f:
            y = yaml.safe_load(f)
        floor = _num(y["floor_usd_per_instance_hour"], "floor_usd_per_instance_hour")
        scopes = {_scope_name(k): list(v) for k, v in y["scopes"].items()}
    except BudgetError:
        raise
    except Exception as e:  # noqa: BLE001
        raise BudgetError(f"{path} cannot be read: {type(e).__name__}: {e}") from None
    if floor <= 0 or not all(v and all(isinstance(p, str) and p for p in v) for v in scopes.values()):
        raise BudgetError(f"{path}: the floor must be positive and every scope needs non-empty prefixes")
    return {"floor": floor, "scopes": scopes}


def scope_for_name(name, path=SCOPES_FILE):
    """The optional convenience scope whose prefix `name` starts with, else None (never required to launch)."""
    hits = [s for s, ps in load_scopes(path)["scopes"].items() if any(str(name).startswith(p) for p in ps)]
    return hits[0] if len(hits) == 1 else None


class Prices(dict):
    """{VM type: bound}, plus per_vcpu: highest listed USD/vCPU-hour x margin + credit term."""
    per_vcpu = None


def load_prices(path=PRICES_FILE) -> dict:
    """{VM type: upper-bound USD per instance-hour} (see cloud/vm_prices.yaml), as a Prices dict."""
    import yaml
    try:
        with open(path, encoding="utf-8") as f:
            y = yaml.safe_load(f)
        m = _num(y["margin"], "margin", 1.0)
        c = _num(y["credits_per_vcpu_hour"], "credits_per_vcpu_hour", 0.0)
        out = Prices({
            t: _num(v["usd_per_hour"], t, 0.0) * m + _num(v["vcpu"], t, 1) * c * USD_PER_CREDIT
            for t, v in y["types"].items()
        })
        out.per_vcpu = (
            max(_num(v["usd_per_hour"], t, 0.0) / _num(v["vcpu"], t, 1) for t, v in y["types"].items()) * m
            + c * USD_PER_CREDIT
        )
        return out
    except BudgetError:
        raise
    except Exception as e:  # noqa: BLE001
        raise BudgetError(f"{path} cannot be read: {type(e).__name__}: {e}") from None


_VCPU_RE = re.compile(r"^[A-Za-z]+_[A-Za-z]+([0-9]+)")


def fallback_bound(vm, prices) -> float:
    """Bound of `vm`: its table bound when listed; else highest per-vCPU bound x parsed vCPUs or table max."""
    if vm in prices:
        return prices[vm]
    m = _VCPU_RE.match(str(vm or ""))
    per = getattr(prices, "per_vcpu", None)
    return per * int(m.group(1)) if m and per and int(m.group(1)) > 0 else max(prices.values())


def _unpriced_note(vm, prices) -> str:
    return (
        f"WARNING: VM type {vm!r} is not in cloud/vm_prices.yaml: counted at the fallback bound "
        f"${fallback_bound(vm, prices):.3f} per hour; add it to the table"
    )


def vm_table(path=None) -> dict:
    """{VM type: {vcpu, memory_gib, bound}} from cloud/vm_prices.yaml."""
    import yaml
    path = path or PRICES_FILE
    bounds = load_prices(path)
    try:
        with open(path, encoding="utf-8") as f:
            types = yaml.safe_load(f)["types"]
        return {
            t: {"vcpu": int(_num(v["vcpu"], t, 1)), "memory_gib": _num(v["memory_gib"], t, 0.0), "bound": bounds[t]}
            for t, v in types.items()
        }
    except BudgetError:
        raise
    except Exception as e:  # noqa: BLE001
        raise BudgetError(f"{path}: every VM type needs vcpu and memory_gib: {type(e).__name__}: {e}") from None


_MEM_UNITS = {
    "": 2 ** 30, "b": 1, "kib": 2 ** 10, "mib": 2 ** 20, "gib": 2 ** 30, "tib": 2 ** 40,
    "kb": 1e3, "mb": 1e6, "gb": 1e9, "tb": 1e12, "k": 1e3, "m": 1e6, "g": 1e9, "t": 1e12,
}


def _gib(memory) -> float | None:
    if memory is None or memory == "":
        return None
    if isinstance(memory, (int, float)) and not isinstance(memory, bool) and memory > 0:
        return float(memory)
    m = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]*)\s*", str(memory))
    unit = m.group(2).lower() if m else None
    if not m or unit not in _MEM_UNITS or not float(m.group(1)) > 0:
        raise BudgetError(f"memory {memory!r} is not a size (e.g. '16 GiB')")
    return float(m.group(1)) * _MEM_UNITS[unit] / 2 ** 30


def vm_types_for(cpu, memory=None, path=None) -> list[str]:
    return resolve_vm_types(cpu, memory, path)[0]


def resolve_vm_types(cpu, memory=None, path=None) -> tuple[list[str], str | None]:
    """Return priced VM types satisfying `cpu` vCPUs and at least `memory` GiB (preferring observed families)."""
    tab, gib = vm_table(path), _gib(memory)
    try:
        n = int(cpu)
    except (TypeError, ValueError):
        raise BudgetError(f"cpu {cpu!r} is not a whole number of vCPUs") from None
    fit = {t: v for t, v in tab.items() if v["vcpu"] >= n and (gib is None or v["memory_gib"] >= gib)}
    if not fit:
        raise BudgetError(
            f"no VM type in {os.path.basename(path or PRICES_FILE)} has at least {n} vCPUs and "
            f"{memory or 'any'} memory: price one there (cloud/vm_prices.yaml) or change the request"
        )
    least = min(v["vcpu"] for v in fit.values())
    hits = [t for t, v in fit.items() if v["vcpu"] == least]
    note = None if least == n else (
        f"WARNING: no priced VM type has exactly {n} vCPUs with at least "
        f"{memory or 'any'} memory; using the closest that satisfies the request ({least} vCPUs)"
    )
    series = {re.sub(r"[0-9]+", "#", t, count=1) for t in OBSERVED_VM_TYPES}
    return (
        sorted(
            hits,
            key=lambda t: (
                t not in OBSERVED_VM_TYPES,
                re.sub(r"[0-9]+", "#", t, count=1) not in series,
                tab[t]["memory_gib"],
                tab[t]["bound"],
                t,
            ),
        ),
        note,
    )


def unpriced(types, path=None) -> list[str]:
    types = [types] if isinstance(types, str) else list(types or ())
    prices = load_prices(path or PRICES_FILE)
    return [t for t in types if t not in prices]


def scheduler_vm_types(path=None) -> list[str]:
    return vm_types_for(SCHEDULER_CPU, SCHEDULER_MEMORY, path)


# ---- read-only Coiled spend measurement ------------------------------------------------------


class CoiledSource:
    """Read-only Coiled cluster & cost queries for the configured workspace."""

    _LIST_BATCH = 8
    _DETAILS_CONCURRENCY = 16

    def list_clusters(self) -> list:
        import asyncio
        import coiled
        from coiled.v2.core import CloudV2
        if not hasattr(CloudV2, "_list_clusters_page"):
            cs = coiled.list_clusters(workspace=WORKSPACE, max_pages=None)
            return cs if isinstance(cs, list) else list(cs.values())
        with CloudV2() as cloud:
            async def _fetch_pages():
                out = {}
                page = 0
                page_size = None
                while True:
                    pages = await asyncio.gather(
                        *(cloud._list_clusters_page(p, workspace=WORKSPACE)
                          for p in range(page, page + self._LIST_BATCH))
                    )
                    done = False
                    for rows, has_more in pages:
                        if page_size is None and rows:
                            page_size = len(rows)
                        for c in rows:
                            out.setdefault(c["id"], c)
                        if not has_more or (page_size is not None and len(rows) < page_size):
                            done = True
                    if done:
                        break
                    page += self._LIST_BATCH
                return list(out.values())
            return cloud._sync(_fetch_pages)

    def details(self, cid) -> dict:
        from coiled.v2.core import CloudV2
        with CloudV2() as cloud:
            return cloud._get_cluster_details_synced(cluster_id=cid, workspace=WORKSPACE)

    def details_many(self, cids) -> dict:
        uniq = list(dict.fromkeys(cids))
        if not uniq:
            return {}
        import asyncio
        from coiled.v2.core import CloudV2
        if not hasattr(CloudV2, "_get_cluster_details"):
            return {cid: self.details(cid) for cid in uniq}
        with CloudV2() as cloud:
            async def _fetch_all():
                sem = asyncio.Semaphore(self._DETAILS_CONCURRENCY)
                async def _one(cid):
                    async with sem:
                        return cid, await cloud._get_cluster_details(cluster_id=cid, workspace=WORKSPACE)
                return dict(await asyncio.gather(*(_one(cid) for cid in uniq)))
            return cloud._sync(_fetch_all)


_RUNNING = ("started", "running", "ready")


def _never_ran(inst) -> bool:
    cs = inst.get("current_state") or {}
    return (
        state_of(inst) in ENDED
        and not inst.get("instance_type_id")
        and (
            str(cs.get("reason") or "").startswith("Failed to create")
            or _ts(cs.get("updated")) == _ts(inst.get("created"))
        )
    )


def _vm_type(p):
    inst = (p or {}).get("instance") if isinstance(p, dict) else None
    return (inst or {}).get("instance_type_id") or None


def _cluster_cost(d, now, start, median, prices, sched_bound=None) -> dict:
    """Measure one cluster's billed USD and conservative live estimate in [start, now]."""
    if (
        not isinstance(d, dict)
        or not {"scheduler", "workers", "total_cost", "cloud_total_cost", "created"} <= set(d)
        or not isinstance(d["workers"], list)
        or not isinstance(d["scheduler"], dict)
    ):
        raise BudgetError(f"cluster {d.get('id') if isinstance(d, dict) else '?'}: incomplete record")
    procs = [d["scheduler"]] + d["workers"]
    done = all(
        isinstance(p, dict)
        and state_of(p) in ENDED
        and _ts((p.get("current_state") or {}).get("updated")) is not None
        for p in procs
    )
    live, hours, est, untyped, failed, warn = 0, 0.0, 0.0, 0, 0, []
    top = max(prices.values())
    worker_typed = [fallback_bound(t, prices) for t in map(_vm_type, d["workers"]) if t]
    worker_bound = max(worker_typed) if worker_typed else top
    sched_bound = top if sched_bound is None else sched_bound
    for p in procs:
        inst = p.get("instance") if isinstance(p, dict) else None
        if not inst:
            if not isinstance(p, dict) or state_of(p) in _RUNNING or not state_of(p):
                raise BudgetError(f"cluster {d.get('id')}: a process without instance data")
            continue
        if _never_ran(inst):
            failed += 1
            continue
        t0, vm = _ts(inst.get("created")), inst.get("instance_type_id")
        ended = state_of(inst) in ENDED
        on = not done and not ended
        t1 = (
            now if on
            else _ts((inst.get("current_state") or {}).get("updated")) if ended
            else _ts(p["current_state"]["updated"])
        )
        if t0 is None or t1 is None or not state_of(inst):
            raise BudgetError(f"cluster {d.get('id')}: an instance has no state, start or stop time")
        if (not on and t1 < t0) or t0 > now + CLOCK_SKEW_S:
            raise BudgetError(f"cluster {d.get('id')}: an instance stopped before it started, or starts in the future")
        if vm is None or vm == "":
            bound = sched_bound if p is d["scheduler"] else worker_bound
            untyped += 1
        elif vm not in prices:
            bound = fallback_bound(vm, prices)
            if _unpriced_note(vm, prices) not in warn:
                warn.append(_unpriced_note(vm, prices))
        else:
            bound = prices[vm]
        hours += max(0.0, t1 - t0) / 3600
        est += max(0.0, t1 - max(t0, start)) / 3600 * max(median, bound)
        live += on
    tc, cc = d["total_cost"], d["cloud_total_cost"]
    partial = live and (tc is None or cc is None)
    if partial:
        tc, cc = (0.0 if tc is None else tc), (0.0 if cc is None else cc)
    fallback = done and (tc is None or cc is None)
    if fallback:
        billed = _num(tc, "total_cost", 0.0) * USD_PER_CREDIT if tc is not None else 0.0
        _num(cc, "cloud_total_cost", 0.0) if cc is not None else None
    else:
        billed = _num(tc, "total_cost", 0.0) * USD_PER_CREDIT + _num(cc, "cloud_total_cost", 0.0)
    count = billed if done and not fallback else max(billed, est)
    created = _ts(d["created"])
    if created is None:
        raise BudgetError(f"cluster {d.get('id')}: no valid creation time in its record")
    before = created < start
    return {
        "id": d.get("id"),
        "name": d.get("name"),
        "state": state_of(d),
        "created": created,
        "live_instances": live,
        "instance_hours": hours,
        "billed_usd": 0.0 if before else billed,
        "estimate_usd": est,
        "usd": est if before else count,
        "_billed_all": None if fallback or partial else billed,
        "assumptions": warn
        + ([f"{untyped} instance(s) provisioning without VM type yet"] if untyped else [])
        + ([f"{failed} instance(s) failed to create, counted $0"] if failed else [])
        + (["partial billing on live cluster; counted max(billed, estimate)"]
           if partial and (d["total_cost"] is not None or d["cloud_total_cost"] is not None) else []),
    }


def _floor_rate(env) -> float:
    try:
        return float(load_scopes(env.scopes)["floor"])
    except Exception:  # noqa: BLE001
        return DEFAULT_FLOOR_USD_PER_HOUR


def _resolve_filter_prefixes(scope, prefixes, env) -> tuple[str, tuple[str, ...]]:
    if prefixes:
        plist = tuple(str(p) for p in ([prefixes] if isinstance(prefixes, str) else prefixes) if str(p))
        return (scope or "custom"), plist
    if scope:
        sc = load_scopes(env.scopes)
        if scope in sc["scopes"]:
            return scope, tuple(sc["scopes"][scope])
        return scope, (f"{scope}-",)
    return "all", ()


def spend(scope=None, *, prefixes=None, days=DEFAULT_WINDOW_DAYS, env=None) -> dict:
    """Read-only Coiled spend summary over the last `days` for a scope, prefix(es), or all clusters.

    Requires no signed budget file and no keychain.
    """
    env = env or _ENV
    now = env.clock()
    window_days = _num(days, "days", 0.0)
    start = now - window_days * 86400.0
    label, pfxs = _resolve_filter_prefixes(scope, prefixes, env)
    src, prices = env.coiled(), load_prices(env.prices)
    items = src.list_clusters()
    if not isinstance(items, list):
        raise BudgetError("the cluster listing is not a list")
    mine = []
    for c in items:
        cname = str(c.get("name") or "")
        if pfxs and not cname.startswith(pfxs):
            continue
        t = _ts(c.get("created"))
        if t is None:
            raise BudgetError(f"cluster {c.get('id')} has no creation time")
        mine.append((t, c))
    mine.sort(key=lambda x: -x[0])

    def overlaps(t, c):
        upd = _ts((c.get("current_state") or {}).get("updated")) if isinstance(c.get("current_state"), dict) else None
        return t >= start or state_of(c) != "stopped" or upd is None or upd >= start

    counted = [c for t, c in mine if overlaps(t, c)]
    counted_ids = [c["id"] for c in counted]
    dets = (
        src.details_many(counted_ids)
        if hasattr(src, "details_many")
        else {cid: src.details(cid) for cid in counted_ids}
    )
    sample = []
    for _t, c in mine:
        if len(sample) >= RATE_SAMPLE:
            break
        if state_of(c) in ENDED:
            r = _cluster_cost(dets[c["id"]] if c["id"] in dets else src.details(c["id"]), now, -math.inf, 0.0, prices)
            if not r["live_instances"] and r["instance_hours"] >= 0.05 and r["_billed_all"] is not None:
                sample.append(r["_billed_all"] / r["instance_hours"])
    sample.sort()
    n = len(sample)
    median = 0.0 if not n else sample[n // 2] if n % 2 else (sample[n // 2 - 1] + sample[n // 2]) / 2
    median = max(median, _floor_rate(env))
    seen = [
        fallback_bound(t, prices)
        for t in (_vm_type(x.get("scheduler")) for x in dets.values() if isinstance(x, dict))
        if t
    ]
    sched_bound = max(seen) if seen else None
    rows = [_cluster_cost(dets[c["id"]], now, start, median, prices, sched_bound) for c in counted]
    for r, c in zip(rows, counted):
        r.pop("_billed_all")
        r["listed_state"] = state_of(c)
    return {
        "scope": label,
        "start_utc": _iso(start),
        "window_days": window_days,
        "prefixes": list(pfxs),
        "rate_usd_per_instance_hour": median,
        "rate_from_clusters": n,
        "billed_usd": sum(r["billed_usd"] for r in rows),
        "used_usd": sum(r["usd"] for r in rows),
        "clusters": rows,
    }


# ---- open (limit-free, keychain-free) launch helpers & single-cluster meters -----------------


def launch_budget_ok(scope=None, cap_usd=None, name=None, reserve=False, invocation=None,
                     clusters_file=None, warn_over=True) -> tuple[bool, str]:
    """Always admits launches: cloud budget limits and keychain signing have been removed (#567)."""
    if cap_usd is not None:
        if isinstance(cap_usd, bool) or not isinstance(cap_usd, (int, float)) or not math.isfinite(cap_usd) or cap_usd <= 0:
            return True, f"advisory metering disabled (invalid cap_usd={cap_usd!r}); no launch limit enforced"
        sc_lbl = f" (scope={scope})" if scope else ""
        return True, f"no budget limit enforced{sc_lbl}; advisory cap=${float(cap_usd):.2f} for {name or 'cluster'}"
    return True, f"no budget limit enforced for {name or 'cluster'}"


def reattach_budget_ok(scope=None, cap_usd=None, name=None, cluster_id=None, clusters_file=None,
                       invocation=None, warn_over=True) -> tuple[bool, str]:
    """Always admits re-attachment: cloud budget limits and keychain signing have been removed (#567)."""
    if cap_usd is not None:
        if isinstance(cap_usd, bool) or not isinstance(cap_usd, (int, float)) or not math.isfinite(cap_usd) or cap_usd <= 0:
            return True, f"advisory metering disabled (invalid cap_usd={cap_usd!r}) for cluster {cluster_id}"
        return True, f"advisory metering re-attached at cap=${float(cap_usd):.2f} for cluster {cluster_id} (no limit enforced)"
    return True, f"re-attached cluster {cluster_id} (no budget limit enforced)"


def release_reservation(*args, **kwargs) -> int:
    """No-op kept for backwards compatibility (reservation ledger removed in #567)."""
    return 0


def job_meter(scope=None):
    """Return fn(cluster_id) -> cluster's lifetime USD now (billed vs estimate), using vm_prices.yaml only."""
    env = _ENV
    prices = load_prices(env.prices)
    floor = _floor_rate(env)

    def meter(cid):
        return _cluster_cost(env.coiled().details(cid), env.clock(), -math.inf, floor, prices)["usd"]

    return meter


def lifetime_meter(scope=None):
    """Alias of `job_meter`: returns fn(cluster_id) -> cluster's lifetime USD without any budget file."""
    return job_meter(scope)


def status_lines(s) -> list[str]:
    pfxs = ", ".join(s["prefixes"]) if s["prefixes"] else "*"
    out = [
        f"spend ({s['scope']}, prefixes=[{pfxs}]): last {s['window_days']:g}d since {s['start_utc']} (no cap enforced)",
        f"total: ${s['used_usd']:.2f} (billed ${s['billed_usd']:.2f})",
        f"measured rate: ${s['rate_usd_per_instance_hour']:.2f} per instance-hour (median of "
        f"{s['rate_from_clusters']} stopped cluster(s), floor applied; each VM type's bound applies when higher)",
        f"{'cluster':<40} {'id':>9} {'state':<9} {'billed':>9} {'estimate':>9} {'counted':>9} {'live VMs':>8}",
    ]
    out += [
        f"{str(r['name']):<40} {str(r['id']):>9} {r['state']:<9} {r['billed_usd']:>9.2f} "
        f"{r['estimate_usd']:>9.2f} {r['usd']:>9.2f} {r['live_instances']:>8}"
        for r in s["clusters"]
    ]
    out += [f"  assumption, {r['name']}: {a}" for r in s["clusters"] for a in r.get("assumptions", [])]
    return out


# ---- self-test -------------------------------------------------------------------------------


class _FakeSource:
    def __init__(self, items, details):
        self.items, self.dets = items, details

    def list_clusters(self):
        return list(self.items)

    def details(self, cid):
        return self.dets[cid]


def _self_test() -> int:
    global _ENV
    import tempfile
    real_env = _ENV
    fails = []

    def ok(cond, msg):
        if not cond:
            fails.append(msg)
            print("FAIL:", msg)

    def case(name, fn):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            fails.append(f"{name}: {type(e).__name__}: {e}")
            print("FAIL:", f"{name}: {type(e).__name__}: {e}")

    t0 = 1_760_000_000.0

    def _item(cid, name, created, state, updated):
        return {"id": cid, "name": name, "created": _iso(created), "current_state": {"state": state, "updated": _iso(updated)}}

    def _det(cid, name, created, tc, cc, state, insts):
        mk = lambda a, b, vm: {  # noqa: E731
            "current_state": {"state": state, "updated": _iso(b)},
            "instance": {"created": _iso(a), "instance_type_id": vm, "current_state": {"state": state, "updated": _iso(b)}},
        }
        return {
            "id": cid, "name": name, "created": _iso(created), "total_cost": tc, "cloud_total_cost": cc,
            "current_state": {"state": state, "updated": _iso(insts[-1][1])},
            "scheduler": mk(*insts[0]), "workers": [mk(*x) for x in insts[1:]],
        }

    with tempfile.TemporaryDirectory() as d:
        prices_p = os.path.join(d, "prices.yaml")
        with open(prices_p, "w", encoding="utf-8") as f:
            f.write("margin: 1.25\ncredits_per_vcpu_hour: 1.5\ntypes:\n"
                    "  vmA: {vcpu: 4, memory_gib: 16, usd_per_hour: 0.4}\n"
                    "  vmB: {vcpu: 16, memory_gib: 64, usd_per_hour: 1.6}\n")
        scopes_p = os.path.join(d, "scopes.yaml")
        with open(scopes_p, "w", encoding="utf-8") as f:
            f.write("floor_usd_per_instance_hour: 1.0\nscopes:\n  ev: [ev-]\n  f6: [lw-smoke-]\n")

        def test_no_keychain_and_open_launch():
            ok(not os.path.exists(os.path.join(HERE, "budget_owner.pub")),
               "BR1 tracked cloud/budget_owner.pub is removed")
            src_txt = open(os.path.abspath(__file__), encoding="utf-8").read()
            ok(("find-generic-" + "password") not in src_txt and ("add-generic-" + "password") not in src_txt,
               "BR2 cloud/budget.py has zero macOS Keychain calls")
            g1 = launch_budget_ok()
            g2 = launch_budget_ok(scope=None, cap_usd=None, name="arbitrary-contributor-cluster")
            g3 = launch_budget_ok(scope="unlisted", cap_usd=5000.0, name="arbitrary-contributor-cluster")
            g4 = reattach_budget_ok(scope=None, cap_usd=100.0, name="arbitrary-contributor-cluster", cluster_id=42)
            ok(g1[0] and g2[0] and g3[0] and g4[0] and release_reservation("inv", "c") == 0,
               f"BR3 launch/reattach always admit with no signed budget or scope: {g1}, {g2}, {g3}, {g4}")
        case("BR1-3", test_no_keychain_and_open_launch)

        def test_spend_and_meters():
            global _ENV
            nonlocal t0
            items = [
                _item(101, "lw-smoke-1", t0 - 3600, "stopped", t0 - 1800),
                _item(102, "ev-run-1", t0 - 1800, "running", t0 - 60),
            ]
            dets = {
                101: _det(101, "lw-smoke-1", t0 - 3600, 10.0, 2.0, "stopped", [(t0 - 3600, t0 - 1800, "vmA")]),
                102: _det(102, "ev-run-1", t0 - 1800, 0.0, 0.5, "running", [(t0 - 1800, t0 - 60, "vmB")]),
            }

            class _BatchSource(_FakeSource):
                def __init__(self, its, dts):
                    super().__init__(its, dts)
                    self.batch_calls = 0

                def details_many(self, cids):
                    self.batch_calls += 1
                    return {cid: self.dets[cid] for cid in cids}

            bsrc = _BatchSource(items, dets)
            _ENV = _Env(budget_dir=d, source=bsrc, clock=lambda: t0, scopes=scopes_p, prices=prices_p)
            s_all = spend(days=7)
            s_ev = spend("ev", days=7)
            s_pfx = spend(prefixes=["lw-smoke-"], days=7)
            jm = job_meter()
            lm = lifetime_meter()
            c101 = jm(101)
            c102 = lm(102)
            ok(bsrc.batch_calls == 3 and len(s_all["clusters"]) == 2 and len(s_ev["clusters"]) == 1
               and len(s_pfx["clusters"]) == 1 and abs(c101 - (10.0 * USD_PER_CREDIT + 2.0)) < 1e-6 and c102 > 0.5,
               f"BR4 spend + job_meter + lifetime_meter work with zero budget files: all={s_all['used_usd']:.2f} "
               f"ev={s_ev['used_usd']:.2f} c101={c101:.2f} c102={c102:.2f}")
            # Alerts & cap_projection
            al = alert("over_cap", cluster_id=102, usd=12.5, cap_usd=10.0)
            pr = cap_projection([(t0 - 3600, 5.0), (t0, 11.0)], 10.0, deadline=t0 + 3600)
            ok(al["kind"] == "over_cap" and len(read_alerts()) == 1 and pr["level"] == "over_cap"
               and abs(pr["usd_per_hour"] - 6.0) < 1e-6,
               f"BR5 alerts & cap_projection work cleanly: {al} / {pr}")
        case("BR4-5", test_spend_and_meters)

        def test_vm_prices_and_br18():
            prices = load_prices(PRICES_FILE)
            tab = vm_table(PRICES_FILE)
            ok(prices and all(v > 0 for v in prices.values()) and "Standard_D8s_v5" in prices and set(tab) == set(prices),
               f"BR17 tracked price table loads ({len(prices)} VM types)")
            repo = os.path.dirname(HERE)
            files = [os.path.join(HERE, f) for f in os.listdir(HERE) if f.endswith(".py")]
            cfg_dir = os.path.join(HERE, "configs")
            if os.path.isdir(cfg_dir):
                files += [os.path.join(cfg_dir, f) for f in os.listdir(cfg_dir) if f.endswith(".py")]
            named = set()
            for fp in files + [os.path.join(repo, "scripts", "compute.py")]:
                if os.path.isfile(fp):
                    named |= set(re.findall(r"Standard_[A-Za-z0-9]+_v[0-9]+", open(fp, encoding="utf-8").read()))
            sized = {f"Standard_D{n}_v5" for n in (2, 4, 8, 16, 32, 48, 64, 96)}
            missing = sorted((named | sized | set(OBSERVED_VM_TYPES)) - set(prices))
            ok(not missing and {"Standard_D8s_v5", "Standard_E8s_v5"} <= named,
               f"BR18 every VM type named in cloud/ and vm_job sizing is priced: missing={missing}")
            # resolve_vm_types & fallback_bound
            vms, note = resolve_vm_types(32, "128 GiB")
            ok(vms and vms[0] == "Standard_D32_v5" and note is None, f"BR23 resolve_vm_types(32, 128 GiB)={vms}")
            unlisted_vm = "Standard_" + "X16_v99"
            fb = fallback_bound(unlisted_vm, prices)
            ok(fb > 0 and unpriced([unlisted_vm]) == [unlisted_vm], f"BR23b fallback_bound={fb}")
        case("BR17-23", test_vm_prices_and_br18)

    _ENV = real_env
    if fails:
        print(f"FAILED: {len(fails)} case(s)")
        return 1
    print("OK: all self-test cases passed.")
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--self-test"]:
        import no_cloud
        with no_cloud.refusing():
            return _self_test()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("status", help="read-only Coiled spend summary (no keys or signed budget needed)")
    st.add_argument("--scope", default=None, help="optional convenience scope name from cloud/budget_scopes.yaml")
    st.add_argument("--prefix", action="append", default=[], help="optional cluster name prefix filter (repeatable)")
    st.add_argument("--days", type=float, default=DEFAULT_WINDOW_DAYS, help="lookback window in days (default: 14)")
    sub.add_parser("alerts", help="every advisory spend alert recorded, oldest first").add_argument("--last", type=int, default=50)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "alerts":
            for r in read_alerts()[-a.last:]:
                print(json.dumps(r, sort_keys=True))
        else:
            s = spend(scope=a.scope, prefixes=a.prefix or None, days=a.days)
            print("\n".join(status_lines(s)))
    except (BudgetError, OSError) as e:
        print(f"error: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
