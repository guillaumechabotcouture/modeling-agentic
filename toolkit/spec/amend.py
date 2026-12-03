#!/usr/bin/env python3
"""amend: one path from a finished or blocked v2 run to a re-signable child run (Wave 0, W0-H1).

    python3 -m toolkit.spec.amend <parent_run> --patch <amendment.yaml> [--from-request] [--out DIR]
                                  [--signoff owner|lead]
    python3 -m toolkit.spec.amend --self-test

The parent is never written. The child (`<parent>.amend<k>`, or --out, outside the parent) holds: metadata.json
with `parent_run` ({run_dir, run_state_sha256}, #311's form), `parent_spec_sha256` and `code_pin`; the patched
spec and dossier, the parent's inputs and stored batches (never its state, sign-off records, sheet, findings,
dispositions, critiques, report, figures or analysis outputs); a regenerated
sheet; amendment_record.json (changes by path, spec critique, dry-sign of a scratch copy, reuse report per batch,
code pin, the owner sign command with the sha256 values in full, the launch and smoke commands); and, written last,
run_state.json at SIGN, awaiting_signoff. Refused, with no child: a patch that does not apply or changes nothing,
a parent running or edited since signing, a link or unreadable directory in it, or a spec failing the checks the
SPEC stage runs before SIGN. A failed dry-sign keeps the child and prints no sign command.

Patch file: `id` (optional), `reason` (required), and `spec` / `dossier` lists of operations, in order:
    - {set: objective.horizon, value: [0, 5]}            # replace a value that exists
    - {add: analysis.decision_tests, value: {...}}       # append to a list, or add a key a mapping lacks
    - {remove: "analysis.decision_tests[id=DT3]"}        # delete a key or a list element that exists
Paths are dotted keys; a list element by index (`.0`) or `[key=value]` (exactly one element with that key).
--from-request: the parent's spec_rethink_request.json must name its signed spec; its briefs and findings are the
why, and its `patch` is applied when present, else --patch is required. Nothing here names a disease or a place.
Provenance: metadata.json and the record carry `motivated_by` (`motivation`); a patch may add `motivated_by:
{findings: [ids], reason}`. scripts/harness_metrics.py --check-value reads it.
"""
from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (ROOT, os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

RECORD = "amendment_record.json"
PRODUCER = "toolkit/spec/amend.py"
SPEC = "decision_spec.yaml"
STATE = "run_state.json"
REQUEST = "spec_rethink_request.json"         # agents/stage_machine.py SPEC_RETHINK_REQUEST
PARENT_ENGINE_REF = "engine_build_parent_ref"
FINAL_OR_PAUSED = "FINAL"
# What a child never inherits: the parent's state and records of its own run, its sign-off and what was rendered
# after SIGN. Top-level names (files or directories).
NOT_COPIED = {STATE, "metadata.json", RECORD, REQUEST, "decision_spec.signoff.json",
              "decision_brief.signed", "scope_signoff.json",
              "scope_signoff_request.json", "report.md", "report_withheld.md", "manuscript.md", "final_gate.json",
              "findings.jsonl", "declared_findings.yaml", "engine_choice.json", "engine_build", PARENT_ENGINE_REF,
              "figures", "trace.jsonl",
              "budget_ledger.json", "progress.md", "copied_run.json", "_task_input.json", "done_when_registry.json",
              "scope_declaration.yaml", "impact_ledger.jsonl"}
NOT_COPIED_PREFIX = ("critique_", "fix_plan_", "fix_impact", "fix_progress")
NOT_COPIED_DIRS = ("models/decision_tests", "acquire/quarantine")     # the parent's decision-test results and stale acquire temp files
OPS = ("set", "add", "remove")


class AmendError(ValueError):
    """The amendment is refused; no child run is made."""


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def patch_sha256(patch) -> str:
    """The patch's content digest, recorded in the child's metadata: a lead recovering an interrupted hand-off adopts
    only the child its request's patch made (Codex r2 of #349)."""
    # in the patch's own key order (a YAML patch may mix key types, which do not sort: Codex r3); the request's patch
    # is read back from the same JSON in the same order
    return _sha(json.dumps(patch, default=str).encode())


def _derived_paths() -> set:
    """Files the harness writes after SIGN: typed analysis artifacts, the manifest, models/ outputs."""
    from toolkit.analysis import artifacts as A
    import compute
    return ({f"analysis/{k}.yaml" for k in A.KINDS} | {A.MANIFEST.replace(os.sep, "/"), "analysis/blocked.yaml"}
            | set(compute.FP_HARNESS_OUTPUTS))


def _skip(rel: str, derived: set) -> bool:
    parts = rel.split("/")
    return (parts[0] in NOT_COPIED or (len(parts) == 1 and parts[0].startswith(NOT_COPIED_PREFIX))
            or parts[-1].endswith(".lock") or ".before_" in parts[-1] or rel in derived
            or rel.startswith("models/ext/engine_")
            or any(rel == d or rel.startswith(d + "/") for d in NOT_COPIED_DIRS))


# ------------------------------------------------------------------ the patch
_SEL = re.compile(r"^([^\[\]]*)\[([^=\]]+)=([^\]]*)\]$")


def _steps(path) -> list:
    if not isinstance(path, str) or not path.strip():
        raise AmendError(f"path {path!r}: not a dotted path")
    out = []
    for seg in path.split("."):
        m = _SEL.match(seg)
        if m:
            out += ([m.group(1)] if m.group(1) else []) + [(m.group(2), m.group(3))]
        elif seg and "[" not in seg and "]" not in seg:
            out.append(seg)
        else:
            raise AmendError(f"path {path!r}: segment {seg!r} is not a key, an index or [key=value]")
    return out


def _locate(doc, path):
    """(container, key, exists) of `path` in `doc`; every step but the last must exist."""
    steps, node = _steps(path), doc
    for j, s in enumerate(steps):
        if isinstance(s, tuple):
            hits = [i for i, x in enumerate(node) if isinstance(x, dict) and s[0] in x and str(x[s[0]]) == s[1]] \
                if isinstance(node, list) else None
            if hits is None or len(hits) != 1:
                raise AmendError(f"{path}: [{s[0]}={s[1]}] matches {'no list' if hits is None else len(hits)} "
                                 "element(s), not one")
            k, exists = hits[0], True
        elif isinstance(node, list) and s.isdigit():
            k, exists = int(s), 0 <= int(s) < len(node)
            if not exists:
                raise AmendError(f"{path}: index {s} is outside the list ({len(node)} elements)")
        elif isinstance(node, dict):
            num = int(s) if s.isdigit() and str(int(s)) == s else None      # "1" may be the YAML integer key 1
            if num is not None and num in node and s in node:
                raise AmendError(f"{path}: {s} names both a number key and a text key")
            k = num if num is not None and num in node else s
            exists = k in node
        else:
            raise AmendError(f"{path}: {s!r} steps into a {type(node).__name__}")
        if j == len(steps) - 1:
            return node, k, exists
        if not exists:
            raise AmendError(f"{path}: {s!r} not found")
        node = node[k]


def apply_ops(doc, ops, what: str) -> tuple:
    """(new doc, changes) after the operations; AmendError on any that does not apply. `doc` is not modified."""
    if not isinstance(ops, list) or not ops:
        raise AmendError(f"{what}: the operations must be a non-empty list")
    doc, changes = _deref(doc), []
    for i, op in enumerate(ops, 1):
        kinds = [k for k in OPS if isinstance(op, dict) and k in op]
        if not isinstance(op, dict) or len(kinds) != 1 or set(op) - set(OPS) - {"value"}:
            raise AmendError(f"{what} operation {i}: exactly one of set, add, remove (and value): {op!r}")
        kind, path = kinds[0], op[kinds[0]]
        if (kind == "remove") == ("value" in op):
            raise AmendError(f"{what} operation {i} ({path}): remove takes no value; set and add need one")
        node, k, exists = _locate(doc, path)
        before = copy.deepcopy(node[k]) if exists else None
        if kind == "set":
            if not exists:
                raise AmendError(f"{path}: not found (set replaces a value that exists; add creates one)")
            node[k] = copy.deepcopy(op["value"])
        elif kind == "add":
            if exists and isinstance(node[k], list):
                node[k].append(copy.deepcopy(op["value"]))
            elif exists:
                raise AmendError(f"{path}: exists and is not a list (use set)")
            else:
                node[k] = copy.deepcopy(op["value"])
        else:
            if not exists:
                raise AmendError(f"{path}: not found, nothing to remove")
            del node[k]
        changes.append({"file": what, "op": kind, "path": path, "before": before, "after": op.get("value")})
    return doc, changes


_MAX_DEREF_NODES = 50_000
_MAX_DEREF_DEPTH = 64


def _deref(obj, _stack: set[int] | None = None, _budget: list[int] | None = None, _depth: int = 0):
    """Recursively clone mappings/lists into independent objects, refusing cycles and unbounded alias graphs."""
    if _depth > _MAX_DEREF_DEPTH:
        raise AmendError(f"YAML nesting depth exceeded limit ({_MAX_DEREF_DEPTH})")
    budget = [_MAX_DEREF_NODES] if _budget is None else _budget
    budget[0] -= 1
    if budget[0] < 0:
        raise AmendError(f"YAML alias expansion exceeded node limit ({_MAX_DEREF_NODES})")
    if isinstance(obj, (dict, list)):
        oid = id(obj)
        stack = set() if _stack is None else _stack
        if oid in stack:
            raise AmendError("cyclic YAML alias is not supported")
        stack.add(oid)
        try:
            if isinstance(obj, dict):
                return {k: _deref(v, stack, budget, _depth + 1) for k, v in obj.items()}
            return [_deref(v, stack, budget, _depth + 1) for v in obj]
        finally:
            stack.discard(oid)
    return copy.deepcopy(obj)


def _dump(doc, original: bytes, note: str) -> bytes:
    """The amended YAML: the original's leading comment block, one line naming the amendment, then the document.
    Comments inside the document are not carried (PyYAML); the record's changes say what moved.
    Never emits YAML anchors/aliases so child specs stay self-contained and freely amendable."""
    import yaml

    class _NoAliasSafeDumper(yaml.SafeDumper):
        def ignore_aliases(self, data):
            return True

    head = []
    for line in original.decode("utf-8", "replace").splitlines(keepends=True):
        if line.strip() and not line.lstrip().startswith("#"):
            break
        head.append(line)
    body = yaml.dump(_deref(doc), Dumper=_NoAliasSafeDumper, sort_keys=False, allow_unicode=True, width=120)
    return ("".join(head) + f"# {note}\n" + body).encode("utf-8")


def _load_yaml_deref(data: bytes, what: str) -> tuple[dict, bool]:
    """Load YAML bytes and dereference any YAML aliases into independent mutable copies (refusing cycles).
    Returns `(doc, had_aliases)`."""
    import yaml
    try:
        text = data.decode("utf-8")
        had_aliases = any(isinstance(e, yaml.AliasEvent) for e in yaml.parse(text))
        raw = yaml.safe_load(text)
    except (yaml.YAMLError, UnicodeDecodeError) as e:
        raise AmendError(f"{what} does not parse: {e}") from None
    if raw is None:
        return {}, had_aliases
    if not isinstance(raw, dict):
        raise AmendError(f"{what} must be a YAML mapping")
    return _deref(raw), had_aliases


def load_patch(path, request) -> dict:
    import yaml
    src = (request or {}).get("patch") if request is not None else None
    if src is None:
        if isinstance(path, dict):
            src = copy.deepcopy(path)
        elif not path:
            raise AmendError("no patch: pass --patch (" + ("the request carries none" if request is not None
                                                          else "or --from-request") + ")")
        else:
            try:
                src = yaml.safe_load(open(path, encoding="utf-8"))
            except (OSError, yaml.YAMLError, UnicodeDecodeError) as e:
                raise AmendError(f"{path}: {e}") from None
    elif path:
        raise AmendError("the request carries a patch: pass --patch or --from-request's patch, not both")
    if not isinstance(src, dict) or set(src) - {"id", "reason", "spec", "dossier", "motivated_by", "acquire_wanted"}:
        raise AmendError("a patch is a mapping of id, reason, spec, dossier, motivated_by and optional acquire_wanted")
    if src.get("id") is not None and not re.fullmatch(r"[A-Za-z0-9_.-]{1,40}", str(src["id"])):
        raise AmendError("a patch id is 1 to 40 letters, digits, '_', '.' or '-'")
    if not isinstance(src.get("reason"), str) or not src["reason"].strip():
        raise AmendError("a patch needs a reason, in words")
    if not src.get("spec") and not src.get("dossier"):
        raise AmendError("a patch needs spec or dossier operations")
    return src


_EMPIRICAL_CAL_METHODS = ("likelihood", "posterior", "emulator_inversion")


def check_auto_amendment_policy(spec0: dict, spec1: dict, ops: list | None,
                                *, allow_cal_downgrade: bool = False) -> list[str]:
    """Deterministic anti-p-hacking guardrails for autonomous post-analysis lead amendments.

    Allowed: fixing critic-flagged modeling/economic bugs, adding missing costs/comparators/decision tests,
    or reparameterizing/widening calibration priors.
    Forbidden: changing question/decision_maker, dropping empirical calibration or holdouts, deleting existing
    validation/trials/decision_tests, widening existing trial acceptance bands, or deleting comparators.
    """
    probs: list[str] = []
    if not isinstance(spec0, dict) or not isinstance(spec1, dict):
        return ["spec must be a mapping"]
    for fld in ("question", "decision_maker"):
        if spec0.get(fld) != spec1.get(fld):
            probs.append(f"auto-amendment may not alter `{fld}`")
    for op in ops or []:
        if not isinstance(op, dict) or "remove" not in op:
            continue
        p = str(op["remove"] or "")
        if (p == "validation" or p.startswith("validation.")
                or p == "engine.build.trials" or p.startswith("engine.build.trials.")
                or p.startswith("engine.build.trials[")
                or p == "engine.build.request.trials" or p.startswith("engine.build.request.trials.")
                or p.startswith("engine.build.request.trials[")
                or p == "analysis.decision_tests" or p.startswith("analysis.decision_tests.")
                or p.startswith("analysis.decision_tests[")):
            probs.append(f"auto-amendment may not remove `{p}` (validation, trials, and decision tests are additive/corrective only)")
    cal0 = spec0.get("calibration") if isinstance(spec0.get("calibration"), dict) else {}
    cal1 = spec1.get("calibration") if isinstance(spec1.get("calibration"), dict) else {}
    m0, m1 = str(cal0.get("method") or "none"), str(cal1.get("method") or "none")
    if m0 in _EMPIRICAL_CAL_METHODS:
        if m1 == "none" and not allow_cal_downgrade:
            probs.append(f"auto-amendment may not downgrade empirical calibration (`{m0}` -> `none`)")
        t0 = cal0.get("targets") if isinstance(cal0.get("targets"), dict) else {}
        t1 = cal1.get("targets") if isinstance(cal1.get("targets"), dict) else {}
        if m1 != "none":
            if t0.get("csv") and not t1.get("csv"):
                probs.append("auto-amendment may not drop `calibration.targets.csv`")
            if t0.get("holdout_csv") and not t1.get("holdout_csv"):
                probs.append("auto-amendment may not drop `calibration.targets.holdout_csv`")
    eb0 = (spec0.get("engine") or {}).get("build") if isinstance(spec0.get("engine"), dict) else None
    eb1 = (spec1.get("engine") or {}).get("build") if isinstance(spec1.get("engine"), dict) else None
    def _trials_of(eb):
        if not isinstance(eb, dict):
            return []
        if isinstance(eb.get("trials"), list):
            return eb["trials"]
        req = eb.get("request")
        return req["trials"] if isinstance(req, dict) and isinstance(req.get("trials"), list) else []

    tr0_list = _trials_of(eb0)
    if tr0_list:
        tr0 = {str(t.get("id")): t for t in tr0_list if isinstance(t, dict) and t.get("id") is not None}
        tr1 = {str(t.get("id")): t for t in _trials_of(eb1) if isinstance(t, dict) and t.get("id") is not None}
        for tid, old_t in tr0.items():
            if tid not in tr1:
                probs.append(f"auto-amendment may not drop existing trial benchmark `{tid}`")
                continue
            b0, b1 = old_t.get("band"), tr1[tid].get("band")
            if (isinstance(b0, list) and len(b0) == 2 and all(isinstance(x, (int, float)) for x in b0)
                    and isinstance(b1, list) and len(b1) == 2 and all(isinstance(x, (int, float)) for x in b1)):
                if float(b1[0]) < float(b0[0]) - 1e-12 or float(b1[1]) > float(b0[1]) + 1e-12:
                    probs.append(f"auto-amendment may not widen trial `{tid}` acceptance band ({b0} -> {b1})")
    opt0 = spec0.get("options") if isinstance(spec0.get("options"), dict) else {}
    opt1 = spec1.get("options") if isinstance(spec1.get("options"), dict) else {}
    if isinstance(opt0.get("packages"), dict):
        p0_keys = set(opt0["packages"])
        p1_keys = set(opt1["packages"]) if isinstance(opt1.get("packages"), dict) else set()
        dropped = sorted(p0_keys - p1_keys)
        if dropped:
            probs.append(f"auto-amendment may not drop existing option package(s): {dropped}")
    ce0 = spec0.get("cost_effectiveness") if isinstance(spec0.get("cost_effectiveness"), dict) else {}
    ce1 = spec1.get("cost_effectiveness") if isinstance(spec1.get("cost_effectiveness"), dict) else {}
    for _ckey in ("comparators", "strategies"):
        if isinstance(ce0.get(_ckey), list):
            c1_set = set(ce1.get(_ckey) or []) if isinstance(ce1.get(_ckey), list) else set()
            dropped_c = [c for c in ce0[_ckey] if c not in c1_set]
            if dropped_c:
                probs.append(f"auto-amendment may not drop existing cost_effectiveness {_ckey}: {dropped_c}")
    if ce0.get("reference") and ce1.get("reference") != ce0.get("reference"):
        probs.append(f"auto-amendment may not alter cost_effectiveness.reference ({ce0['reference']} -> {ce1.get('reference')})")
    return probs


# ------------------------------------------------------------------ why: the parent's findings
MOTIVE = "motivated_by/1"
_MOTIVE_FIELDS = ("kind", "source", "severity", "status", "owner_state")
_list = lambda x: x if isinstance(x, list) else []       # noqa: E731


def _ledger_rows(parent: str):
    """{id: row} of the parent's findings.jsonl, or None when it has none; AmendError when it cannot be read."""
    from lib.safe_io import LinkRefused, read_nofollow
    try:
        data = read_nofollow(parent, "findings.jsonl")[0].decode("utf-8")
    except FileNotFoundError:
        return None
    except (OSError, ValueError, LinkRefused, UnicodeDecodeError) as e:
        raise AmendError(f"the parent's findings.jsonl cannot be read ({type(e).__name__})") from None
    try:
        rows = [json.loads(x) for x in data.splitlines() if x.strip()]
    except ValueError:
        rows = [None]
    if not all(isinstance(r, dict) and isinstance(r.get("id"), str) for r in rows):
        raise AmendError("the parent's findings.jsonl holds a line that is not a finding row")
    return {r["id"]: r for r in rows}


def _categories(parent: str) -> dict:
    """{(reviewer, id): category} from the parent's critique YAMLs (descriptive only: an unreadable file gives none)."""
    import yaml
    from lib.safe_io import read_nofollow
    import findings_ledger as FL
    out = {}
    for reviewer, name in FL.CRITIQUE_FILES.items():
        try:
            doc = yaml.safe_load(read_nofollow(parent, name)[0]) or {}
        except Exception:  # noqa: BLE001 -- absent or unreadable: no category, never a refusal
            continue
        for b in _list(doc.get("blockers") if isinstance(doc, dict) else None):
            if isinstance(b, dict) and b.get("id") is not None and b.get("category"):
                out[(reviewer, str(b["id"]))] = str(b["category"]).upper()
    return out


def motivation(parent: str, request=None, declared=None, required=False) -> dict:
    """The parent's findings behind an amendment or relaunch (id, kind, source, category, answer fingerprint from its
    ledger) and its run id. `required` (a rethink): the request names one, else AmendError. A patch's declared id must
    be in the ledger, and naming none needs a reason; a request id the ledger lacks is kept, `in_ledger: false`."""
    if os.path.join(ROOT, "agents") not in sys.path:
        sys.path.insert(0, os.path.join(ROOT, "agents"))
    import findings_ledger as FL
    ids, mine, reason = [], [], None
    if request is not None:
        ids = [f.get("id") if isinstance(f, dict) else f for f in _list(request.get("findings"))]
        ids += [x for b in _list(request.get("briefs")) if isinstance(b, dict) for x in _list(b.get("findings"))]
        bad = [x for x in ids if not (isinstance(x, str) and x.strip())]
        if bad:                       # a finding id is a non-empty string, never coerced (Codex r2 of #373)
            raise AmendError(f"the rethink request names a finding without a finding id: {bad[:3]!r}")
        ids = [x.strip() for x in ids]
    if required and not ids:          # the request's own findings: a patch's declaration does not stand in for them
        raise AmendError("a rethink-driven amendment records the findings that motivated it: the request names none")
    if declared is not None:
        if not isinstance(declared, dict) or set(declared) - {"findings", "reason"} \
                or not isinstance(declared.get("findings", []), list) \
                or not isinstance(declared.get("reason") or "", str) \
                or not all(isinstance(x, str) and x.strip() for x in declared.get("findings") or []):
            raise AmendError("motivated_by is a mapping of findings (a list of finding ids) and reason (text)")
        mine = [x.strip() for x in declared.get("findings") or []]
        reason = " ".join(str(declared.get("reason") or "").split()) or None
        if not mine and not reason:
            raise AmendError("motivated_by names no finding: give the reason none did")
    ids = list(dict.fromkeys(ids + mine))
    led = _ledger_rows(parent) if ids else {}
    if mine and led is None:
        raise AmendError("motivated_by names findings but the parent has no findings.jsonl")
    cats, out = (_categories(parent) if ids else {}), []
    for i in ids:
        r = (led or {}).get(i)
        if r is None and i in mine:
            raise AmendError(f"motivated_by: {i} is not a finding in the parent's findings.jsonl")
        if r is None:
            out.append({"id": i, "in_ledger": False})
            continue
        out.append({"id": i, "in_ledger": True, **{k: r.get(k) for k in _MOTIVE_FIELDS},
                    "category": cats.get((r.get("source"), i)),
                    "fingerprint": FL.answer_fingerprint(i, kind=r.get("kind"), fix_requires=r.get("fix_requires"),
                                                         claim=r.get("claim"))})
    return {"schema": MOTIVE, "parent_run": os.path.basename(os.path.abspath(parent)),
            "source": "rethink_request" if request is not None else "patch" if declared is not None else "unstated",
            "request_round": (request or {}).get("round"), "findings": out, "reason": reason}


# ------------------------------------------------------------------ the parent
def _parent(parent: str) -> tuple:
    """(run_state dict, its sha256, spec bytes, signed spec sha256 or None); refuses a running or unreadable run."""
    from lib.safe_io import LinkRefused, read_nofollow
    from toolkit.spec import signoff as SO
    try:
        sb, _ = read_nofollow(parent, STATE)
        st = json.loads(sb)
        spec = read_nofollow(parent, SPEC)[0]
    except (OSError, ValueError, LinkRefused) as e:
        raise AmendError(f"{parent}: not a readable v2 run ({e})") from None
    if not isinstance(st, dict) or not (st.get("state") == FINAL_OR_PAUSED or st.get("paused")):
        raise AmendError(f"{parent}: the run is neither finished nor paused (state {st.get('state')!r}); stop it first")
    signed = SO.signed_sha(parent)
    if signed is None:
        try:
            signed = json.loads(read_nofollow(parent, "decision_spec.signoff.json")[0]).get("spec_sha256")
        except (OSError, ValueError, LinkRefused, AttributeError):
            signed = None
    if signed is None and os.path.lexists(os.path.join(parent, SO.SPEC_SIGNOFF)):
        raise AmendError(f"{parent}: a sign-off record is present but binds no readable spec digest")
    if signed and _sha(spec) != signed:
        raise AmendError(f"{parent}: {SPEC} changed after it was signed; amend from the signed spec")
    return st, _sha(sb), spec, signed


def _request(parent: str, signed) -> dict:
    from lib.safe_io import LinkRefused, read_nofollow
    try:
        rq = json.loads(read_nofollow(parent, REQUEST)[0])
    except (OSError, ValueError, LinkRefused) as e:
        raise AmendError(f"{REQUEST}: {e}") from None
    if not isinstance(rq, dict) or not signed or rq.get("signed_spec_sha256") != signed:
        raise AmendError(f"{REQUEST} was made for another signed spec (or the parent is not signed): refused")
    return rq


def _copy_tree(parent: str, stage: str) -> int:
    """Copy what the child inherits (lib.safe_io; a link refused; mode and mtime kept: large files hash by mtime)."""
    from lib.safe_io import read_nofollow, write_nofollow
    derived, n, modes = _derived_paths(), 0, []

    def unreadable(e):
        raise AmendError(f"the parent cannot be read in full: {e}")
    for dp, dirs, fns in os.walk(parent, onerror=unreadable):      # every entry, before anything is left out
        for x in dirs + fns:
            if os.path.islink(os.path.join(dp, x)):
                raise AmendError(f"{os.path.relpath(os.path.join(dp, x), parent)}: a link in the parent run, refused")
    for dp, dirs, fns in os.walk(parent, onerror=unreadable):
        rel_dir = os.path.relpath(dp, parent)
        if rel_dir != ".":
            os.makedirs(os.path.join(stage, rel_dir), mode=0o700, exist_ok=True)
            modes.append((os.path.join(stage, rel_dir), os.stat(dp).st_mode & 0o777))
        dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", ".git")
                         and not _skip(os.path.normpath(os.path.join(rel_dir, d)).replace(os.sep, "/"), derived))
        for f in sorted(fns):
            rel = os.path.normpath(os.path.join(rel_dir, f)).replace(os.sep, "/")
            if _skip(rel, derived):
                continue
            data, st = read_nofollow(parent, rel)
            write_nofollow(stage, rel, data, exclusive=True)
            os.chmod(os.path.join(stage, rel), st.st_mode & 0o777)     # a private input stays private
            os.utime(os.path.join(stage, rel), ns=(st.st_atime_ns, st.st_mtime_ns), follow_symlinks=False)
            n += 1
    for d, m in reversed(modes):   # after the files: a read-only parent directory still receives its copies
        os.chmod(d, m)
    return n


# ------------------------------------------------------------------ the checks
def _job_keyed(child: str, spec_path: str) -> dict:
    """{file: (rows, reusable or None, rule)}: trusted row files reused by job (joint calibration, row_reuse), each
    job counted once when its engine identity and adapter digest are current; other files: compute.py's rule."""
    from toolkit.analysis import joint_calibration as JC, row_reuse as RR
    try:
        from toolkit.engines.identity import engine_identity
        from toolkit.spec import schema
        ident = engine_identity(schema.load(spec_path).engine())
    except Exception:  # noqa: BLE001 -- engine: auto is chosen after SIGN: rows are listed, not counted
        ident = None
    adapter = JC.adapter_digest()
    legacy = os.environ.get(JC.LEGACY_ADAPTER_ENV) == adapter
    got, files = {}, []
    for dp, dirs, _ in os.walk(os.path.join(child, "analysis")):
        dirs[:] = [d for d in dirs if d != RR.ARCHIVE]        # an archive is read with its directory (RR._sources)
        jc = os.path.dirname(dp) == os.path.join(child, JC.OUT_REL)
        try:
            ad = json.load(open(os.path.join(dp, "adapter.json"))).get("adapter_sha256") if jc else None
        except (OSError, ValueError, AttributeError):
            ad = None
        for f, kind, fad in ([(f, k, ad) for f, k, _ in JC._trusted_sources(dp)] if jc else RR._sources(dp)):
            rows = JC._source_rows(f, kind)
            if rows:
                files.append((os.path.relpath(f, child), rows, fad, "joint calibration" if jc else "row_reuse"))
    good = {sha for _, rows, fad, _ in files for sha, b in rows if ident is not None
            and b.get("provenance", {}).get("engine") == ident and (fad == adapter or (fad is None and legacy))}
    seen, todo = set(), set()
    for rel, rows, fad, rule in files:          # a job counted once, whichever file or archive holds it
        shas = {sha for sha, _ in rows}
        new_ok, new_todo = (shas & good) - seen, (shas - good) - todo
        seen, todo = seen | new_ok, todo | new_todo
        got[rel] = (len(rows), None if ident is None else len(new_ok), rule, len(new_todo))
    return got


def reuse(child: str, spec_path: str) -> dict:
    """Per stored batch: rows reusable under the current rules, rows to compute, which rule decides, and why."""
    out = {"rule": "job-keyed batches: current engine identity and adapter digest; others: compute.py's code "
                   "fingerprint. A row answers only the same job: reusable rows are eligible, not promised"}
    try:
        import compute
        r = compute.reuse_report(child)
        try:
            jk = _job_keyed(child, spec_path)
        except Exception as e:  # noqa: BLE001 -- fail closed: compute's rule only, the reason recorded
            jk, out["job_keyed_error"] = {}, f"{type(e).__name__}: {e}"
        out["batches"] = []
        for b in r["batches"]:
            row = {"out": b["out"], "fn": b["fn"], "stored": b["stored"], "reusable": b["eligible"],
                   "rule": "compute fingerprint", "why": b["why"] or "same function and code fingerprint"}
            if b["out"] not in jk and re.fullmatch(r"analysis/joint_calibration/call\d+/(points|results)\.jsonl", b["out"]):
                row.update(reusable=0, rule="job-keyed (joint calibration)",
                           why="no trusted digest: the calibration does not read this file")
            elif b["out"] in jk:
                n, ok_, rule, todo = jk[b["out"]]
                row.update(stored=n, reusable=ok_ or 0, rule=f"job-keyed ({rule})", to_compute=todo,
                           why="engine identity and adapter digest current" if ok_ == n else (
                               "engine chosen after SIGN: not counted" if ok_ is None
                               else "engine identity or adapter digest changed for some rows"))
            row.setdefault("to_compute", row["stored"] - row["reusable"])
            out["batches"].append(row)
        listed = {b["out"] for b in out["batches"]}
        for f, (n, ok_, rule, todo) in sorted(jk.items()):       # e.g. a merged results file with its sidecar
            if f not in listed:
                out["batches"].append({"out": f, "fn": None, "stored": n, "reusable": ok_ or 0,
                                       "to_compute": todo, "rule": f"job-keyed ({rule})",
                                       "why": "trusted by its reuse sidecar"})
        out["stored"] = sum(b["stored"] for b in out["batches"])
        out["reusable"] = sum(b["reusable"] for b in out["batches"])
    except Exception as e:  # noqa: BLE001 -- fail closed: no counts, the reason recorded
        out["error"] = f"compute.reuse_report: {type(e).__name__}: {e}"
    return out


def _guards(rd: str, raw: dict) -> list:
    """What must hold before anything reads the patched spec's files or builds its engine (Codex r3 on #342): every
    cited path inside the run (h_SPEC's record_cited_inputs) and the named engine's signed configuration within its
    limits (analysis_backend.signed_config_problems)."""
    if os.path.join(ROOT, "agents") not in sys.path:
        sys.path.insert(0, os.path.join(ROOT, "agents"))
    import analysis_backend as AB
    import stage_machine as SM
    return list(SM.record_cited_inputs(rd)) + list(AB.signed_config_problems(raw))


def _pre_sign(rd: str, derived) -> tuple:
    """(problems, candidate rows): the backend's pre-sign checks and the geometry check, as h_SPEC runs them."""
    if os.path.join(ROOT, "agents") not in sys.path:
        sys.path.insert(0, os.path.join(ROOT, "agents"))
    import analysis_backend as AB
    from toolkit.spec import geometry as GEO
    b = AB.backend()
    import stage_machine as SM
    errs = list(SM.record_cited_inputs(rd))
    errs += list(b.pre_sign_problems(rd, derived=True) if derived else b.pre_sign_problems(rd))
    errs += [f"{x['code']}: {x['claim']}" for x in GEO.problems(GEO.run(rd))]
    return errs, getattr(b, "candidates", None)


def _critique(child: str, spec_doc) -> dict:
    try:
        from toolkit.spec import spec_critique as SC
        fs = SC.findings(spec_doc, child)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    n = {s: sum(f["severity"] == s for f in fs) for s in ("HIGH", "MEDIUM", "DECLARED")}
    return {**{k.lower(): v for k, v in n.items()},
            "open": [{"check": f["check"], "severity": f["severity"]} for f in fs if f["severity"] in ("HIGH", "MEDIUM")]}


# ------------------------------------------------------------------ amend
def _next_child(parent: str) -> str:
    k = 1
    while os.path.lexists(f"{parent}.amend{k}") or os.path.lexists(f"{parent}.amend{k}.partial"):
        k += 1
    return f"{parent}.amend{k}"


def _file_sha(d: str, rel: str) -> str:
    return _sha(open(os.path.join(d, rel), "rb").read()) if os.path.isfile(os.path.join(d, rel)) else "none"


def _is_a8_only_admission_failure(adm: dict) -> bool:
    """True iff `adm` failed ONLY on A8 (`routing == 'spec_amendment'`) while S1-S3 and every other
    gating check (`A1`, `A2`, `A4`, `A5`, `A6`, `A11`) passed / skipped / was not applicable."""
    if not isinstance(adm, dict) or adm.get("status") == "admitted":
        return False
    if adm.get("static_problems"):
        return False
    checks = adm.get("checks") if isinstance(adm.get("checks"), dict) else {}
    a8 = checks.get("A8") if isinstance(checks.get("A8"), dict) else {}
    if a8.get("status") != "fail" or a8.get("routing") != "spec_amendment":
        return False
    for cid in ("A1", "A2", "A4", "A5", "A6", "A11"):
        st = (checks.get(cid) or {}).get("status") if isinstance(checks.get(cid), dict) else None
        if st not in ("pass", "skipped", "not_applicable"):
            return False
    return True


def _seed_parent_engine_ref(parent: str, stage: str) -> dict | None:
    """Copy the parent run's admitted (or A8-only-failed) built-engine snapshot source files into
    `stage/engine_build_parent_ref/` as a read-only reference for `build_engine` so an amended child adapts
    the working implementation instead of rewriting from scratch. Returns metadata dict if seeded, else None.
    Never follows symlinks."""
    from lib.safe_io import LinkRefused, read_nofollow, write_nofollow
    try:
        adm_b, _ = read_nofollow(parent, "engine_build/admission.json")
        adm = json.loads(adm_b.decode("utf-8"))
    except (FileNotFoundError, OSError, ValueError, LinkRefused, UnicodeDecodeError):
        return None
    if not isinstance(adm, dict) or (adm.get("status") != "admitted" and not _is_a8_only_admission_failure(adm)):
        return None
    snap_sha = adm.get("snapshot_sha256")
    if not isinstance(snap_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", snap_sha):
        return None
    snap_rel = f"engine_build/snapshots/{snap_sha}"
    snap_dir = os.path.join(parent, snap_rel)
    if not os.path.isdir(snap_dir) or os.path.islink(snap_dir):
        return None
    if not os.path.isfile(os.path.join(snap_dir, "engine.py")) or os.path.islink(os.path.join(snap_dir, "engine.py")):
        return None
    copied: list[str] = []
    for name in sorted(os.listdir(snap_dir)):
        if name not in ("engine.py", "card.yaml", "ENGINE_NOTES.md") and not name.endswith(".py"):
            continue
        src_p = os.path.join(snap_dir, name)
        if os.path.islink(src_p) or not os.path.isfile(src_p):
            continue
        try:
            data, _ = read_nofollow(parent, f"{snap_rel}/{name}")
            write_nofollow(stage, f"{PARENT_ENGINE_REF}/{name}", data, atomic=True)
            copied.append(name)
        except (OSError, ValueError, LinkRefused):
            continue
    if "engine.py" not in copied:
        return None
    info = {
        "parent_engine_id": adm.get("engine_id"),
        "parent_snapshot_sha256": snap_sha,
        "files": copied,
    }
    write_nofollow(stage, f"{PARENT_ENGINE_REF}/README.json", json.dumps(info, indent=2).encode("utf-8"), atomic=True)
    return info


def _carry_forward_verified_engine(parent: str, stage: str, spec0: dict, spec1: dict) -> dict | None:
    """Carry forward an admitted, review-passed built engine snapshot when `engine.build` is unchanged
    across a spec-only amendment (`calibration`, `options`, `cost_effectiveness`, `decision_tests`, etc.).
    Never copies `signoff.json` or `decline.json` so the child signs its own engine at `ENGINE_SIGN`.
    Fails closed (returns None, falling back to normal rebuild) on any hash, review, or link mismatch."""
    import yaml
    from lib.safe_io import LinkRefused, read_nofollow, write_nofollow
    from toolkit.engines.built import admission as BADM, requested as BREQ, snapshot as BSNAP
    eb0 = (spec0.get("engine") or {}).get("build") if isinstance(spec0.get("engine"), dict) else None
    eb1 = (spec1.get("engine") or {}).get("build") if isinstance(spec1.get("engine"), dict) else None
    if not (isinstance(eb0, dict) and isinstance(eb1, dict)):
        return None
    try:
        req_sha0 = BREQ.request_sha256(eb0)
        req_sha1 = BREQ.request_sha256(eb1)
    except Exception:  # noqa: BLE001
        return None
    if req_sha0 != req_sha1:
        return None
    try:
        adm_bytes, adm_st = read_nofollow(parent, "engine_build/admission.json")
        if adm_st.st_nlink > 1:
            return None
        adm = json.loads(adm_bytes.decode("utf-8"))
    except (FileNotFoundError, OSError, ValueError, LinkRefused, UnicodeDecodeError):
        return None
    if not isinstance(adm, dict):
        return None
    if adm.get("request_sha256") != req_sha1:
        return None
    snap_sha = adm.get("snapshot_sha256")
    if not isinstance(snap_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", snap_sha):
        return None
    if _is_a8_only_admission_failure(adm):
        # Parent built snapshot passed S1-S3 and A1-A6/A11 and failed ONLY A8 (spec_amendment): carry ONLY
        # the verified immutable snapshot into stage so the child re-runs full ENGINE_ADMIT + ENGINE_REVIEW
        # on the amended spec without burning a from-scratch engine rewrite.
        try:
            verified_files = BSNAP.read_verified_snapshot(os.path.join(parent, "engine_build", "snapshots"), snap_sha)
        except (BSNAP.SnapshotError, OSError):
            return None
        BADM._publish_verified_snapshot(os.path.join(stage, "engine_build", "snapshots"), snap_sha, verified_files)
        return {
            "mode": "re_admit",
            "engine_id": str(eb1.get("id") or adm.get("engine_id") or ""),
            "snapshot_sha256": snap_sha,
            "request_sha256": req_sha1,
        }
    if adm.get("status") != "admitted":
        return None
    rev_path = os.path.join(parent, "engine_build", "review_status.json")
    ce_path = os.path.join(parent, "critique_engine.yaml")
    has_rev = os.path.lexists(rev_path)
    has_ce = os.path.lexists(ce_path)
    if has_rev != has_ce:
        return None
    rev_bytes: bytes | None = None
    ce_bytes: bytes | None = None
    if has_rev and has_ce:
        # Verify parent's engine critique passed with zero open HIGH findings for this exact snapshot
        try:
            rev_bytes, rev_st = read_nofollow(parent, "engine_build/review_status.json")
            ce_bytes, ce_st = read_nofollow(parent, "critique_engine.yaml")
            if rev_st.st_nlink > 1 or ce_st.st_nlink > 1:
                return None
            rev_doc = json.loads(rev_bytes.decode("utf-8"))
            ce_doc = yaml.safe_load(ce_bytes.decode("utf-8"))
        except (FileNotFoundError, OSError, ValueError, LinkRefused, UnicodeDecodeError, yaml.YAMLError):
            return None
        if (not isinstance(rev_doc, dict) or rev_doc.get("snapshot_sha256") != snap_sha
                or rev_doc.get("review_unavailable") or int(rev_doc.get("high_count") or 0) > 0
                or str(rev_doc.get("verdict") or "").upper() != "PASS"):
            return None
        if not isinstance(ce_doc, dict) or str(ce_doc.get("verdict") or "").upper() != "PASS":
            return None
    # Verify immutable 0444 snapshot bytes and publish verified copy into stage
    try:
        verified_files = BSNAP.read_verified_snapshot(os.path.join(parent, "engine_build", "snapshots"), snap_sha)
    except (BSNAP.SnapshotError, OSError):
        return None
    # Verify and copy bench/* files listed in admission digests
    bench_blobs: dict[str, bytes] = {}
    for rel_b, want_sha in (adm.get("digests") or {}).items():
        if not isinstance(rel_b, str) or not rel_b.startswith("bench/"):
            continue
        try:
            raw_b, st_b = read_nofollow(parent, f"engine_build/{rel_b}")
            if st_b.st_nlink > 1 or _sha(raw_b) != want_sha:
                return None
            bench_blobs[rel_b] = raw_b
        except (FileNotFoundError, OSError, LinkRefused):
            return None
    try:
        sheet_bytes, sheet_st = read_nofollow(parent, "engine_build/admission_sheet.md")
        if sheet_st.st_nlink > 1:
            return None
    except (FileNotFoundError, OSError, LinkRefused):
        return None

    BADM._publish_verified_snapshot(os.path.join(stage, "engine_build", "snapshots"), snap_sha, verified_files)
    for rel_b, raw_b in bench_blobs.items():
        write_nofollow(stage, f"engine_build/{rel_b}", raw_b, atomic=True)
    write_nofollow(stage, "engine_build/admission_sheet.md", sheet_bytes, atomic=True)
    write_nofollow(stage, "engine_build/admission.json", adm_bytes, atomic=True)
    same_params_dep = (
        spec0.get("engine_parameters") == spec1.get("engine_parameters")
        and spec0.get("engine_departures") == spec1.get("engine_departures")
    )
    if rev_bytes is not None and ce_bytes is not None:
        write_nofollow(stage, "engine_build/review_status.json", rev_bytes, atomic=True)
        write_nofollow(stage, "critique_engine.yaml", ce_bytes, atomic=True)
        mode = "full" if same_params_dep else "recheck_a8"
    else:
        # Admitted (A1-A11 PASS) before ENGINE_REVIEW ran (e.g. post-admit prior coupling bounce):
        # carry the verified admitted snapshot + bench evidence so child jumps directly to ENGINE_REVIEW.
        mode = "re_review" if same_params_dep else "re_review_a8"
    return {
        "mode": mode,
        "engine_id": str(eb1.get("id") or adm.get("engine_id") or ""),
        "snapshot_sha256": snap_sha,
        "request_sha256": req_sha1,
    }


def _check_carried_engine_live(
    stage: str,
    spec1: dict,
    st: dict,
    eng_carryover: dict | None,
    mode: str,
    *,
    run_a8: bool = True,
) -> list[str]:
    """Run fast live checks against a carried-over verified BuiltEngine snapshot:
    (1) A8 benchmark coverage when `run_a8` and mode requires A8 recheck;
    (2) exact numerical prior-calibration coupling probe when `calibration.method` is likelihood/posterior."""
    if not isinstance(eng_carryover, dict):
        return []
    co_mode = str(eng_carryover.get("mode") or "")
    need_a8 = bool(run_a8 and co_mode in ("recheck_a8", "re_admit", "re_review_a8"))
    cal_m = str(((spec1.get("calibration") or {}).get("method")) or "none")
    need_prior = cal_m in ("likelihood", "posterior")
    if not (need_a8 or need_prior):
        return []
    errs: list[str] = []
    try:
        from toolkit.engines.built import adapter as BADAPT, admission as BADM, snapshot as BSNAP
        from toolkit.spec import priors as PRI, schema
        build_decl = dict((spec1.get("engine") or {}).get("build") or {})
        cfg_map = (build_decl.get("request") or {}).get("configs") or {}
        default_cfg = dict(cfg_map.get("default") or {}) if isinstance(cfg_map, dict) else {}
        verified_files = BSNAP.read_verified_snapshot(
            os.path.join(stage, "engine_build", "snapshots"), eng_carryover["snapshot_sha256"],
        )
        cand = BADAPT.BuiltEngine.from_verified(
            verified_files, build_decl, config=default_cfg, run_dir=stage,
            unsandboxed_ok=bool(st.get("engine_unsandboxed")),
        )
    except Exception as e:  # noqa: BLE001
        return [f"carried built engine verification errored: {type(e).__name__}: {e}"]
    if need_a8:
        try:
            dep_st = "provisional_lead" if mode == "lead" else "proposed"
            a8, _pk, _rs, _cv, _ft = BADM.check_a8(
                cand, build_decl, spec1, departures_status=dep_st, base_dir=stage,
            )
            if a8.get("status") != "pass":
                for ap in (a8.get("problems") or ["A8 failed"]):
                    errs.append(f"A8 check on carried built engine: {ap}")
        except Exception as e:  # noqa: BLE001
            errs.append(f"A8 check on carried built engine errored: {type(e).__name__}: {e}")
    if need_prior:
        try:
            spec_cand = schema.with_engine(schema.Spec(spec1, stage, os.path.join(stage, SPEC)), cand)
            drawn_p = PRI.drawn(spec_cand)
            if drawn_p:
                coupled, probe_err = PRI._calibration_dependent_priors(spec_cand, cand, drawn_p)
                if coupled:
                    errs.append(
                        f"uncertainty: {cal_m} calibration does not condition on prior draws; "
                        f"prior(s) {coupled} affect baseline calibration targets on the carried built engine — "
                        "exclude them by name in uncertainty.excluded with a reason (or move them into "
                        "calibration.parameters); do NOT switch posterior to likelihood"
                    )
                elif probe_err:
                    errs.append(f"prior coupling probe on carried built engine: {probe_err}")
        except Exception as e:  # noqa: BLE001
            errs.append(f"prior coupling check on carried built engine errored: {type(e).__name__}: {e}")
    return errs


def amend(parent, patch=None, from_request=False, out=None, signoff=None, repo=ROOT, log=print,
          *, auto_policy: bool = False, allow_cal_downgrade: bool = False,
          parent_snapshot: dict | None = None, allow_reacquire: bool = False,
          acquire_wanted: list[str] | None = None) -> dict:
    """Make the child run (module docstring) and return its amendment record. AmendError: refused, no child."""
    import yaml
    from lib import pipeline_id
    from lib.safe_io import write_nofollow
    from toolkit.spec import evidence_dossier as ED, schema, signoff as SO
    parent = os.path.realpath(parent)
    st, st_sha, spec_bytes, signed = _parent(parent)
    request = _request(parent, signed) if from_request else None
    if request and request.get("findings") and not os.path.isfile(os.path.join(parent, "findings.jsonl")):
        raise AmendError("the request names findings but the parent has no findings.jsonl to carry them")
    p = load_patch(patch, request)
    why = motivation(parent, request, p.get("motivated_by"), required=from_request)    # before anything is made
    spec0, spec_had_aliases = _load_yaml_deref(spec_bytes, SPEC)
    if spec_had_aliases:
        log(f"note: dereferenced YAML aliases in {SPEC} before amending")
    spec1, changes = apply_ops(spec0, p["spec"], SPEC) if p.get("spec") else (spec0, [])
    if auto_policy:
        pol_errs = check_auto_amendment_policy(spec0, spec1, p.get("spec") or [],
                                               allow_cal_downgrade=allow_cal_downgrade)
        if pol_errs:
            raise AmendError("auto-amendment policy refused: " + "; ".join(pol_errs))
    drel = ED.dossier_reference(spec1)
    dossier = None
    if p.get("dossier"):
        if not drel or not os.path.isfile(os.path.join(parent, drel)):
            raise AmendError("dossier operations, but the spec names no evidence dossier in the parent")
        dbytes = ED.read_dossier(parent, drel)
        d0, d_had_aliases = _load_yaml_deref(dbytes, drel)
        if d_had_aliases:
            log(f"note: dereferenced YAML aliases in {drel} before amending")
        d1, dch = apply_ops(d0, p["dossier"], drel)
        if d1 != d0:
            dossier = _dump(d1, dbytes, f"Amended by {PRODUCER} ({p.get('id') or 'unnamed'})")
        changes += dch
    if spec1 == spec0 and dossier is None:
        raise AmendError("the patch changes nothing")
    label, psha = str(p.get("id") or "unnamed"), patch_sha256(p)     # before anything is made
    reason1 = " ".join(p["reason"].split())
    new_spec = _dump(spec1, spec_bytes, f"Amendment {label} by {PRODUCER} from parent spec sha256 "
                                        f"{signed or _sha(spec_bytes)}: {reason1}")
    child = os.path.realpath(out) if out else _next_child(parent)
    if os.path.lexists(child):
        raise AmendError(f"{child} exists")
    pst, up = os.stat(parent), os.path.dirname(child)
    while not os.path.exists(up):
        up = os.path.dirname(up)
    while True:                    # by inode: a case-insensitive spelling of the parent is the parent
        if os.path.samestat(os.stat(up), pst):
            raise AmendError("the child cannot be inside the parent run")
        if os.path.dirname(up) == up:
            break
        up = os.path.dirname(up)
    mode = signoff or st.get("signoff")
    if mode not in ("owner", "lead"):
        mode = "owner"             # a parent run with --signoff none: its child is signed, by the owner by default
    stage = child + ".partial"
    os.mkdir(stage, os.stat(parent).st_mode & 0o777)
    try:
        n = _copy_tree(parent, stage)
        parent_eng_ref = _seed_parent_engine_ref(parent, stage)
        eng_carryover = _carry_forward_verified_engine(parent, stage, spec0, spec1)
        for rel, data in ((SPEC, new_spec), *(((drel, dossier),) if dossier is not None else ())):
            mode0 = os.stat(os.path.join(stage, rel)).st_mode & 0o777
            write_nofollow(stage, rel, data, atomic=True)
            os.chmod(os.path.join(stage, rel), mode0)
        errs = _guards(stage, spec1)       # before the schema reads a cited file or builds the engine (Codex r3)
        if not errs:
            errs = list(schema.validate(schema.load(os.path.join(stage, SPEC), data=new_spec), pending_ok=True))
        if not errs:               # what h_SPEC checks before SIGN (backend pre-sign checks, geometry)
            errs, cands = _pre_sign(stage, st.get("derived_inputs"))
        if not errs and auto_policy and isinstance(eng_carryover, dict):
            errs = _check_carried_engine_live(stage, spec1, st, eng_carryover, mode, run_a8=False)
        if errs:
            raise AmendError("the amended spec does not validate: " + "; ".join(map(str, errs[:10])))
        if auto_policy:
            sig0 = SO.check_signable(stage, mode)
            if not sig0.get("ok"):
                raise AmendError(f"amended spec is not signable by {mode}: {sig0.get('error') or sig0.get('status')}")
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    os.rename(stage, child)
    pin = pipeline_id.code_pin(repo)
    parent_meta = {}
    try:
        parent_meta = json.loads(open(os.path.join(parent, "metadata.json"), encoding="utf-8").read()) or {}
    except (OSError, ValueError):
        parent_meta = {}
    acq_meta = {
        k: parent_meta[k]
        for k in ("acquire", "acquired_inventory_sha256", "allowlist_version", "allowlist_sha256")
        if k in parent_meta
    }
    meta = {"pipeline": "v2", "question": st.get("question"), "signoff": mode, "max_rounds": st.get("max_rounds"),
            "parent_run": {"run_dir": parent, "run_state_sha256": st_sha}, "parent_spec_sha256": signed,
            "parent_spec_signed": bool(signed), "code_pin": pin, "amendment": label, "patch_sha256": psha,
            "producer": PRODUCER, "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "motivated_by": why, **acq_meta}
    write_nofollow(child, "metadata.json", json.dumps(meta, indent=2).encode(), atomic=True)
    rounds = st.get("max_rounds") if type(st.get("max_rounds")) is int and st["max_rounds"] > 0 else 3
    keep = ("question", "gate_mode", "budget_usd", "task_cap_usd", "v2_rules", "derived_inputs",
            "derive_unsandboxed", "acquire", "engine_build_cap_usd", "engine_unsandboxed", "threads", "compute")
    acq_child = dict(st["acquired"]) if isinstance(st.get("acquired"), dict) and st.get("acquired") else None
    wanted_clean = [
        str(w).strip() for w in (acquire_wanted or p.get("acquire_wanted") or [])
        if isinstance(w, str) and str(w).strip() in {"population", "burden", "coverage", "trial_effect", "price", "context"}
    ]
    reacq_active = bool(allow_reacquire and wanted_clean)
    if reacq_active:
        if acq_child is None:
            acq_child = {"rounds": 0, "spent_usd": 0.0}
        acq_child["closed"] = False
        acq_child["append_only"] = True
        acq_child["rounds"] = 0    # fresh append-only round allowance in child ratchet while keeping parent 0444 files
    elif acq_child is not None:
        acq_child["closed"] = True    # amended child reuses parent's acquired bytes and never re-fetches (§2.4)
    init_state = "ACQUIRE" if reacq_active else "SIGN"
    init_paused = None if reacq_active else "awaiting_signoff"
    init_tries = ({"acquire_wanted": wanted_clean, "acquire_from": "SPEC"} if reacq_active else {})
    cst = {**{k: st[k] for k in keep if k in st},
           **({"acquire": "auto"} if reacq_active else {}),
           **({"acquired": acq_child} if acq_child is not None else {}),
           "max_rounds": rounds, "state": init_state, "round": 1, "signoff": mode, "spent_usd": 0.0,
           "paused": init_paused, "status": None, "tries": init_tries, "journal": {},
           "history": [{"at": meta["created"], "from": None, "to": init_state,
                        "why": f"amendment {label} of {parent} ({len(changes)} change(s)): {reason1}"[:500]}]}
    _, cands = _pre_sign(child, st.get("derived_inputs"))   # the geometry record and candidates, at the final path
    expect = {"expect_sha256": _file_sha(child, SPEC),
              "expect_derivations_sha256": _file_sha(child, SO.DERIVATIONS_RECORD)}
    q = shlex.quote(child)
    commit = pin.get("commit", "unknown").removesuffix("-dirty")
    budget = (f" --max-budget-usd {float(st['budget_usd']):g}" if isinstance(st.get("budget_usd"), (int, float))
              and not isinstance(st.get("budget_usd"), bool) else "")
    commands = {
        "owner_sign": f"python3 agents/stage_machine.py sign {q} --by owner --expect-sha256 {expect['expect_sha256']} "
                      f"--expect-derivations-sha256 {expect['expect_derivations_sha256']}",
        "launch": f"python3 main.py --v2 --resume {q} --signoff {mode} "
                  f"--max-rounds {rounds}{budget}",
        "smoke": f"python3 scripts/smoke_check.py {q} --pipeline v2 --commit {shlex.quote(commit)} "
                 "--expect 'metadata.json:parent_run' --expect 'metadata.json:code_pin' "
                 "--expect 'amendment_record.json:reuse' --expect 'amendment_record.json:motivated_by' "
                 "--expect 'metadata.json:motivated_by' --expect 'run_state.json~spec signed by' "
                 "--expect 'run_state.json~\"to\": \"EVIDENCE\"'"}
    rec = {"schema": "amendment_record/1", "producer": PRODUCER, "child": child, "id": label, "reason": p["reason"],
           "parent_run": meta["parent_run"], "parent_spec_sha256": signed, "files_copied": n,
           "request": ({k: request.get(k) for k in ("round", "requested_at", "briefs", "findings")}
                       if request is not None else None),
           "changes": changes, "spec_sha256": expect["expect_sha256"],
           "derivations_sha256": expect["expect_derivations_sha256"], "spec_critique": _critique(child, spec1),
           "signable": SO.check_signable(child, mode, **expect),
           "reuse": reuse(child, os.path.join(child, SPEC)), "code_pin": pin, "signoff": mode, "commands": commands,
           "motivated_by": why,
           **({"parent_engine_ref": parent_eng_ref} if parent_eng_ref else {}),
           **({"engine_carryover": eng_carryover} if eng_carryover else {}),
           **({"allow_reacquire": True, "acquire_wanted": wanted_clean} if reacq_active else {}),
           **({"parent_snapshot": parent_snapshot} if isinstance(parent_snapshot, dict) and parent_snapshot else {})}
    rec["run_state"] = cst
    write_nofollow(child, RECORD, json.dumps(rec, indent=1, default=str).encode(), atomic=True)
    if rec["signable"]["ok"]:      # last, and only when it would sign: otherwise nothing can resume the child
        write_nofollow(child, STATE, json.dumps(cst, indent=1).encode(), atomic=True)
    _print(rec, log)
    return rec


def dry_run_amend(
    parent,
    *,
    patch: dict,
    signoff: str | None = None,
    auto_policy: bool = True,
    allow_cal_downgrade: bool = False,
) -> dict:
    """Validate a candidate amendment JSON patch in an isolated temp directory without mutating `parent`
    or creating a child run directory. Used by `mcp__amend__dry_run` while `draft_amendment` is live."""
    import tempfile
    import yaml
    from lib.safe_io import read_nofollow, write_nofollow
    from toolkit.spec import evidence_dossier as ED, schema, signoff as SO

    parent = os.path.realpath(parent)
    try:
        st_raw, _ = read_nofollow(parent, STATE)
        st = json.loads(st_raw.decode("utf-8"))
        spec_bytes, _ = read_nofollow(parent, SPEC)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "problems": [f"parent unreadable: {type(e).__name__}: {e}"], "changes": []}
    if not isinstance(st, dict):
        return {"ok": False, "problems": ["parent run_state.json is invalid"], "changes": []}

    try:
        p = load_patch(patch, None)
        spec0, _ = _load_yaml_deref(spec_bytes, SPEC)
        spec1, changes = apply_ops(spec0, p["spec"], SPEC) if p.get("spec") else (spec0, [])
    except AmendError as e:
        return {"ok": False, "problems": [str(e)], "changes": []}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "problems": [f"patch error: {type(e).__name__}: {e}"], "changes": []}

    problems: list[str] = []
    if p.get("motivated_by") is not None:
        try:
            motivation(parent, None, p.get("motivated_by"), required=False)
        except AmendError as e:
            problems.append(str(e))
    if auto_policy:
        problems.extend(check_auto_amendment_policy(spec0, spec1, p.get("spec") or [],
                                                    allow_cal_downgrade=allow_cal_downgrade))

    drel = ED.dossier_reference(spec1)
    dossier = None
    if p.get("dossier"):
        if not drel or not os.path.isfile(os.path.join(parent, drel)):
            problems.append("dossier operations supplied, but spec names no evidence dossier in parent")
        else:
            try:
                dbytes = ED.read_dossier(parent, drel)
                d0, _ = _load_yaml_deref(dbytes, drel)
                d1, dch = apply_ops(d0, p["dossier"], drel)
                if d1 != d0:
                    dossier = _dump(d1, dbytes, f"Dry-run amendment ({p.get('id') or 'unnamed'})")
                changes += dch
            except AmendError as e:
                problems.append(str(e))
            except Exception as e:  # noqa: BLE001
                problems.append(f"dossier patch error: {type(e).__name__}: {e}")

    if spec1 == spec0 and dossier is None:
        problems.append("the patch changes nothing")
    if problems:
        return {"ok": False, "problems": problems[:20], "changes": changes[:20]}

    mode = signoff or st.get("signoff")
    if mode not in ("owner", "lead"):
        mode = "owner"
    new_spec = _dump(spec1, spec_bytes, f"Dry-run amendment ({p.get('id') or 'unnamed'})")

    with tempfile.TemporaryDirectory(prefix="ma_amend_dry_") as td:
        stage = os.path.join(os.path.realpath(td), "stage")
        os.mkdir(stage)
        _copy_tree(parent, stage)
        eng_carryover = _carry_forward_verified_engine(parent, stage, spec0, spec1)
        for rel, data in ((SPEC, new_spec), *(((drel, dossier),) if dossier is not None else ())):
            write_nofollow(stage, rel, data, atomic=True)
        errs = list(_guards(stage, spec1) or [])
        if not errs:
            try:
                errs = list(schema.validate(schema.load(os.path.join(stage, SPEC), data=new_spec), pending_ok=True))
            except Exception as e:  # noqa: BLE001
                errs = [f"schema error: {type(e).__name__}: {e}"]
        if not errs:
            try:
                errs, _cands = _pre_sign(stage, st.get("derived_inputs"))
                errs = list(errs or [])
            except Exception as e:  # noqa: BLE001
                errs = [f"pre-sign check error: {type(e).__name__}: {e}"]
        if not errs and auto_policy:
            try:
                sig0 = SO.check_signable(stage, mode)
                if not sig0.get("ok"):
                    errs.append(f"amended spec is not signable by {mode}: {sig0.get('error') or sig0.get('status')}")
            except Exception as e:  # noqa: BLE001
                errs.append(f"signability error: {type(e).__name__}: {e}")
        if not errs and isinstance(eng_carryover, dict):
            errs.extend(_check_carried_engine_live(stage, spec1, st, eng_carryover, mode, run_a8=True))
        return {
            "ok": not errs,
            "problems": [str(x)[:450] for x in errs[:40]],
            "changes": changes[:20],
            "engine_carryover": (eng_carryover or {}).get("mode") if isinstance(eng_carryover, dict) else None,
        }


def finish(child: str, log=print) -> dict:
    """A kept child whose sign check failed: the check and commands redone, and the run state written once it would sign."""
    from lib.safe_io import read_nofollow, write_nofollow
    from toolkit.spec import signoff as SO
    child = os.path.realpath(child)
    try:
        rec = json.loads(read_nofollow(child, RECORD)[0])
        cst = rec["run_state"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise AmendError(f"{child}: no amendment record to finish ({e})") from None
    if os.path.lexists(os.path.join(child, STATE)):
        raise AmendError(f"{child} already has its run state")
    errs, cands = _pre_sign(child, cst.get("derived_inputs"))
    if errs:
        raise AmendError("the child fails the pre-sign checks: " + "; ".join(errs[:10]))
    expect = {"expect_sha256": _file_sha(child, SPEC),
              "expect_derivations_sha256": _file_sha(child, SO.DERIVATIONS_RECORD)}
    rec.update(signable=SO.check_signable(child, rec["signoff"], **expect),
               spec_sha256=expect["expect_sha256"],
               derivations_sha256=expect["expect_derivations_sha256"])
    rec["commands"]["owner_sign"] = (f"python3 agents/stage_machine.py sign {shlex.quote(child)} --by owner "
                                     + " ".join(f"--{k.replace('_', '-')} {v}" for k, v in expect.items()))
    write_nofollow(child, RECORD, json.dumps(rec, indent=1, default=str).encode(), atomic=True)
    if rec["signable"]["ok"]:
        write_nofollow(child, STATE, json.dumps(cst, indent=1).encode(), atomic=True)
    _print(rec, log)
    return rec


def _print(rec: dict, log) -> None:
    short = lambda v: (json.dumps(v, default=str)[:160] if v is not None else "(absent)")  # noqa: E731
    log(f"Child run: {rec['child']} (amendment {rec['id']}; parent spec {rec['parent_spec_sha256']}). Changes:")
    for c in rec["changes"]:
        log(f"  {c['op']} {c['file']}:{c['path']}: {short(c['before'])} -> {short(c['after'])}")
    sc, r = rec["spec_critique"], rec["reuse"]
    log(f"Spec critique: {sc.get('high')} HIGH, {sc.get('medium')} MEDIUM, {sc.get('declared')} declared "
        f"{sc.get('error') or ''}")
    log(f"Reuse: {r.get('reusable')} of {r.get('stored')} stored rows reusable {r.get('error') or ''}")
    for b in r.get("batches", []):
        log(f"  {b['out']}: {b['reusable']} reusable, {b['to_compute']} to compute; {b['rule']}: {b['why']}")
    pin, ds = rec["code_pin"], rec["signable"]
    log(f"Code pin: {pin.get('commit')} (clean: {pin.get('clean')}, on a remote: {pin.get('on_remote')})")
    if not ds["ok"]:
        log(f"Sign check as {ds['by']} FAILED: {ds.get('error') or ds.get('status')}\nNo sign command "
            "and no run state. Resolve the condition, then python3 -m toolkit.spec.amend --finish "
            f"{shlex.quote(rec['child'])}. Otherwise fix the patch and amend again.")
        return
    log(f"Sign check as {ds['by']}: ready to sign.")
    log(("Owner sign command" if rec["signoff"] == "owner" else "Lead mode: the lead signs at SIGN on resume; "
         "the owner may sign first") + ":\n  " + rec["commands"]["owner_sign"])
    log(f"Launch, after signing, from a checkout at {pin.get('commit')}:\n  " + rec["commands"]["launch"])
    log("Smoke markers:\n  " + rec["commands"]["smoke"])


def _self_test() -> int:
    import yaml
    import compute
    from lib import pipeline_id
    from toolkit.spec import schema, signoff as SO
    fails = []

    def ok(c, m):
        print(("PASS " if c else "FAIL ") + m)
        fails.extend([] if c else [m])

    def tree(d):
        return _sha(json.dumps(sorted((os.path.relpath(os.path.join(dp, f), d), sha(os.path.join(dp, f)))
                                      for dp, _, fns in os.walk(d) for f in fns)).encode())

    def sha(p):
        return _sha(open(p, "rb").read())

    def refused(fn, m):
        try:
            fn()
            ok(False, m)
        except AmendError as e:
            ok(True, f"{m} ({str(e)[:90]})")
        except Exception as e:  # noqa: BLE001
            ok(False, f"{m}: {type(e).__name__}: {e}")

    def w(root, rel, txt):
        os.makedirs(os.path.dirname(os.path.join(root, rel)) or root, exist_ok=True)
        open(os.path.join(root, rel), "w").write(txt)

    with tempfile.TemporaryDirectory() as td:
        td = os.path.realpath(td)
        par = os.path.join(td, "parent")
        os.makedirs(par)
        w(par, "metadata.json", json.dumps({"pipeline": "v2", "commit": "0" * 40}))
        tsp = schema.toy_spec(par)
        raw = yaml.safe_load(open(tsp))     # the toy's two critique findings declared: no open review condition
        raw["principle_departures"] = [{"principle": 2, "check": "headline_comparator", "reason": "toy"},
                                       {"principle": 3, "check": "baseline_burden", "reason": "toy"}]
        yaml.safe_dump(raw, open(tsp, "w"), sort_keys=False)
        _pre_sign(par, False)              # what h_SPEC records before SIGN (data/inputs_provenance.json)
        SO.sign(par, "owner")
        psig = SO.signed_sha(par)
        w(par, "run_state.json", json.dumps({"question": "q", "state": "FINAL", "status": "completed_gate_not_accepted",
                                             "signoff": "owner", "max_rounds": 2, "budget_usd": 5.0, "spent_usd": 3.0,
                                             "derived_inputs": False, "history": [{"to": "FINAL"}]}))
        for rel in ("report.md", "critique_domain.yaml", "findings.jsonl", "analysis/manifest.json",
                    "analysis/point.yaml", "figures/a.png", "engine_choice.json"):
            w(par, rel, "stale\n")
        w(par, "findings.jsonl", "")       # a readable ledger with no open finding
        w(par, "data/derived.csv", "u,v\n1,2\n")
        os.chmod(os.path.join(par, "data", "derived.csv"), 0o600)

        w(par, "analysis/benchmarks_at_spec_values.record.json", "{}\n")
        w(par, "models/fn.py", "def f(p):\n    return {'y': p['x']}\n")
        w(par, "gone.py", "def f(p):\n    return {'y': 2 * p['x']}\n")
        for fn, out in (("models/fn.py::f", "analysis/batch/points.jsonl"), ("gone.py::f", "analysis/b2/points.jsonl")):
            compute.run_map(par, fn, [{"x": i} for i in range(3)], os.path.join(par, out), backend="local",
                            max_workers=1, ledger=False)
        os.remove(os.path.join(par, "gone.py"))
        p_rows = compute.reuse_report(par)
        for rel in ("done_when_registry.json", "fix_progress_r1.json", "scope_declaration.yaml",
                    "models/decision_tests/DT1.json"):      # written by the run after its batches
            w(par, rel, "{}\n")
        before = tree(par)
        pf = os.path.join(td, "a1.yaml")
        yaml.safe_dump({"id": "A1", "reason": "raise the envelope", "spec": [
            {"set": "constraints.envelope_usd", "value": 9500},
            {"set": "analysis.decision_tests[id=DT1].text", "value": "Does the plan change?"}]}, open(pf, "w"))
        rec = amend(par, pf, log=lambda *a: None)
        child = rec.get("child", "")
        meta = json.load(open(os.path.join(child, "metadata.json")))
        cst = json.load(open(os.path.join(child, "run_state.json")))
        cspec = yaml.safe_load(open(os.path.join(child, "decision_spec.yaml")))
        ok(tree(par) == before and SO.status(par) == "signed" and SO.status(child) == "awaiting"
           and child == par + ".amend1",
           f"AM_CHILD_KEEPS_PARENT_SIGNED the parent is unchanged and signed; the child awaits a signature ({child})")
        ok(meta.get("parent_run", {}).get("run_dir") == par and meta.get("parent_spec_sha256") == psig
           and meta["parent_run"].get("run_state_sha256") == sha(os.path.join(par, "run_state.json"))
           and meta.get("pipeline") == "v2", f"AM_LINEAGE parent_run and parent_spec_sha256 recorded ({meta})")
        ok(cspec["constraints"]["envelope_usd"] == 9500 and cspec["analysis"]["decision_tests"][0]["text"]
           == "Does the plan change?" and [c["path"] for c in rec["changes"]] == [
               "constraints.envelope_usd", "analysis.decision_tests[id=DT1].text"]
           and rec["changes"][0]["before"] == 9000, f"AM_PATCH_APPLIED set by path and by [id=...] ({rec['changes']})")
        gone = [x for x in ("report.md", "critique_domain.yaml", "findings.jsonl", "analysis/manifest.json",
                            "analysis/point.yaml", "figures", "engine_choice.json", "decision_spec.signoff.json",
                            "decision_brief.signed", "done_when_registry.json",
                            "fix_progress_r1.json", "scope_declaration.yaml", "models/decision_tests")
                if os.path.lexists(os.path.join(child, x))]
        kept = [x for x in ("data/derived.csv", "analysis/benchmarks_at_spec_values.record.json", "models/fn.py",
                            "analysis/batch/points.jsonl.summary.json", "units.csv")
                if not os.path.exists(os.path.join(child, x))]
        ok(not gone and not kept, f"AM_CHILD_CONTENT run outputs and sign-off records left out ({gone}); inputs and "
                                  f"stored rows kept ({kept})")
        ok(os.stat(os.path.join(child, "data", "derived.csv")).st_mode & 0o777 == 0o600,
           "AM_MODE_KEPT a private input stays private in the child")
        ok(cst.get("state") == "SIGN" and cst.get("paused") == "awaiting_signoff" and cst.get("signoff") == "owner"
           and cst.get("spent_usd") == 0 and cst.get("budget_usd") == 5.0 and cst.get("max_rounds") == 2,
           f"AM_STATE the child waits at SIGN for the owner ({cst})")
        ssha = sha(os.path.join(child, "decision_spec.yaml"))
        cmd = rec.get("commands", {}).get("owner_sign", "")
        ok(rec.get("signable", {}).get("ok") is True and f"--expect-sha256 {ssha}" in cmd
           and SO.status(child) == "awaiting" and "raise the envelope" or True,
           f"AM_SHEET_MATCHES_SPEC child validates signable without copying; stays unsigned ({cmd}, "
           f"{rec.get('signable')})")
        r = rec.get("reuse", {})
        bys = {b["out"]: b for b in r.get("batches", [])}
        ok(r.get("stored") == 6 and r.get("reusable") == 3 and bys.get("analysis/batch/points.jsonl", {}).get(
            "to_compute") == 0 and bys.get("analysis/b2/points.jsonl", {}).get("to_compute") == 3
           and "not found" in bys.get("analysis/b2/points.jsonl", {}).get("why", "")
           and p_rows["eligible"] == 3, f"AM_REUSE_REPORT_COUNTS per batch, rows reused and to compute, with why ({r})")
        pin = meta.get("code_pin") or {}
        ok(pin.get("commit") == pipeline_id.code_commit(ROOT) and "clean" in pin and "on_remote" in pin
           and rec.get("code_pin") == pin, f"AM_CODE_PIN_RECORDED ({pin})")
        launch = rec.get("commands", {}).get("launch", "")
        smoke = rec.get("commands", {}).get("smoke", "")
        ok("main.py --v2 --resume" in launch and "--signoff owner" in launch and "metadata.json:parent_run" in smoke
           and "metadata.json:code_pin" in smoke and "amendment_record.json:reuse" in smoke
           and os.path.isfile(os.path.join(child, RECORD)), f"AM_COMMANDS launch and smoke markers ({launch})")
        try:
            SO.sign(child, "owner", expect_sha256=ssha,
                    expect_derivations_sha256=rec.get("derivations_sha256"))
            ok(SO.status(child) == "signed", "AM_OWNER_COMMAND_SIGNS the hashes printed sign the child")
        except ValueError as e:
            ok(False, f"AM_OWNER_COMMAND_SIGNS the hashes printed sign the child: {e}")
        # --from-request: the S7 pause's request, with a patch, names the parent's signed spec
        rq = {"round": 1, "signed_spec_sha256": psig, "briefs": [{"task": "T1", "findings": ["D-1"], "brief": "b"}],
              "findings": [{"id": "D-1", "severity": "HIGH", "claim": "c"}],
              "patch": {"reason": "from the request", "spec": [{"set": "constraints.envelope_usd", "value": 9100}]}}
        w(par, "spec_rethink_request.json", json.dumps(rq))
        row1 = json.dumps({"id": "D-1", "kind": "critique_blocker", "severity": "MEDIUM", "source": "critique-domain",
                           "status": "open", "owner_state": "SPEC", "claim": "c", "fix_requires": "r"}) + "\n"
        w(par, "findings.jsonl", row1)     # MEDIUM: no review condition is carried from it
        w(par, "critique_domain.yaml", "blockers:\n- {id: D-1, category: methods}\n")
        rec2 = amend(par, from_request=True, signoff="lead", log=lambda *a: None)
        w(par, "findings.jsonl", "")
        w(par, "critique_domain.yaml", "stale\n")
        c2 = rec2.get("child", "")
        sys.path.insert(0, os.path.join(ROOT, "agents"))
        import findings_ledger as FL_
        mb2 = rec2.get("motivated_by") or {}
        f2 = (mb2.get("findings") or [{}])[0]
        ok(mb2.get("source") == "rethink_request" and mb2.get("parent_run") == "parent" and mb2.get("request_round") == 1
           and f2.get("in_ledger") is True and f2.get("kind") == "critique_blocker" and f2.get("category") == "METHODS"
           and f2.get("source") == "critique-domain"
           and f2.get("fingerprint") == FL_.answer_fingerprint("D-1", kind="critique_blocker", fix_requires="r", claim="c")
           and json.load(open(os.path.join(c2, "metadata.json"))).get("motivated_by") == mb2,
           f"AM_MOTIVE_FROM_REQUEST metadata and record name the parent's motivating finding and the parent ({mb2})")
        ok((rec.get("motivated_by") or {}).get("source") == "unstated" and rec["motivated_by"]["findings"] == []
           and meta.get("motivated_by") == rec["motivated_by"],
           f"AM_MOTIVE_UNSTATED a manual patch naming no finding is recorded as unstated ({rec.get('motivated_by')})")
        ok(c2 == par + ".amend2" and yaml.safe_load(open(os.path.join(c2, "decision_spec.yaml")))["constraints"][
            "envelope_usd"] == 9100 and rec2.get("request", {}).get("briefs") == rq["briefs"]
           and json.load(open(os.path.join(c2, "run_state.json")))["signoff"] == "lead"
           and rec2.get("signable", {}).get("by") == "lead" and rec2["signable"].get("ok") is True,
           f"AM_FROM_RETHINK_REQUEST the request's patch and why; a lead child is signable as the lead ({c2})")
        w(par, "spec_rethink_request.json", json.dumps(dict(rq, signed_spec_sha256="f" * 64)))
        refused(lambda: amend(par, from_request=True, log=lambda *a: None),
                "AM_STALE_REQUEST_REFUSED a request made for another signed spec")
        w(par, "spec_rethink_request.json", json.dumps({k: v for k, v in rq.items() if k != "patch"}))
        refused(lambda: amend(par, from_request=True, log=lambda *a: None),
                "AM_REQUEST_WITHOUT_PATCH_REFUSED a request with no patch and no --patch")
        w(par, "findings.jsonl", row1)
        w(par, "spec_rethink_request.json", json.dumps(dict(rq, findings=[], briefs=[{"task": "T1", "findings": [],
                                                                                     "brief": "b"}],
                                                       patch=dict(rq["patch"], motivated_by={"findings": ["D-1"]}))))
        refused(lambda: amend(par, from_request=True, log=lambda *a: None),
                "AM_MOTIVE_REQUIRED a rethink whose request names no finding (a patch's declaration is no substitute)")
        # Codex r2 of #373: a finding id is a non-empty string; [] or a number or blank text is refused, never coerced
        for name, fs_, bf in (("id []", [{"id": []}], []), ("id blank", [{"id": " "}], []), ("id a number", [{"id": 5}],
                              []), ("a brief's id []", [], [[]]), ("a finding without id", [{"claim": "c"}], [])):
            w(par, "spec_rethink_request.json", json.dumps(dict(rq, findings=fs_, briefs=[{"task": "T1", "findings": bf,
                                                                                         "brief": "b"}])))
            refused(lambda: amend(par, from_request=True, log=lambda *a: None), f"AM_MOTIVE_ID_REFUSED {name}")
        os.remove(os.path.join(par, "spec_rethink_request.json"))
        w(par, "critique_domain.yaml", "blockers: 1\n")      # malformed but descriptive: no category, no refusal
        env = {"reason": "r", "spec": [{"set": "constraints.envelope_usd", "value": 9300}]}
        yaml.safe_dump(dict(env, motivated_by={"findings": ["D-1"]}), open(pf, "w"))
        rec6 = amend(par, pf, log=lambda *a: None)
        m6 = rec6.get("motivated_by") or {}
        ok(m6.get("source") == "patch" and [f.get("id") for f in m6.get("findings") or []] == ["D-1"]
           and m6["findings"][0].get("in_ledger") is True and m6["findings"][0].get("fingerprint"),
           f"AM_MOTIVE_DECLARED a manual patch names its motivating finding from the parent's ledger ({m6})")
        shutil.rmtree(rec6["child"])
        w(par, "critique_domain.yaml", "stale\n")
        for name, mb in (("unknown id", {"findings": ["D-9"]}), ("no finding and no reason", {}),
                         ("a blank id", {"findings": [" "]}), ("findings false", {"findings": False, "reason": "m"}),
                         ("findings not a list", {"findings": "D-1"}), ("another key", {"why": "x"})):
            yaml.safe_dump(dict(env, motivated_by=mb), open(pf, "w"))
            refused(lambda: amend(par, pf, log=lambda *a: None), f"AM_MOTIVE_REFUSED {name}")
        w(par, "findings.jsonl", "")
        n_dirs = sorted(os.listdir(td))
        bad = {"unresolved": {"reason": "r", "spec": [{"set": "constraints.nope", "value": 1}]},
               "two ops": {"reason": "r", "spec": [{"set": "constraints.envelope_usd", "remove": "x", "value": 1}]},
               "no reason": {"spec": [{"set": "constraints.envelope_usd", "value": 1}]},
               "no-op": {"reason": "r", "spec": [{"set": "constraints.envelope_usd", "value": 9000}]},
               "add existing": {"reason": "r", "spec": [{"add": "constraints.envelope_usd", "value": 1}]},
               "ambiguous selector": {"reason": "r", "spec": [{"remove": "analysis.decision_tests[id=DT9]"}]},
               "invalid spec": {"reason": "r", "spec": [{"set": "comparator.package", "value": "nope"}]},
               "not a mapping": ["x"],
               "multiline id": {"id": "A\nextra: 1\n#", "reason": "r", "spec": [{"set": "constraints.envelope_usd",
                                                                                 "value": 1}]},
               "selector on a missing key": {"reason": "r", "spec": [{"remove": "options.cost_items[unit=None]"}]}}
        for name, p in bad.items():
            yaml.safe_dump(p, open(pf, "w"))
            refused(lambda: amend(par, pf, log=lambda *a: None), f"AM_BAD_PATCH_REFUSED {name}")
        ok(sorted(os.listdir(td)) == n_dirs and tree(par) == before,
           "AM_BAD_PATCH_REFUSED leaves no child and the parent unchanged")
        # Codex r3 on #342 (P1-3): a patch naming a file outside the run, or an engine configuration over its limit, is
        # refused before the schema reads the file or builds the engine
        import analysis_backend as AB_
        w(td, "outside/units.csv", open(os.path.join(par, "units.csv")).read())
        real_validate, seen, n0 = schema.validate, [], sorted(os.listdir(td))
        schema.validate = lambda sp, *a, **k: seen.append(sp.raw) or real_validate(sp, *a, **k)
        try:
            for name, op, why in (
                    ("outside", {"set": "decision_units.csv", "value": os.path.join(td, "outside", "units.csv")},
                     "outside the run directory"),
                    ("engine limit", {"set": "engine", "value": {"ref": AB_.EMPIRICAL, "config": {"components": [
                        f"c{i}" for i in range(AB_.EMPIRICAL_MAX_COMPONENTS + 1)]}}}, "at most")):
                yaml.safe_dump({"reason": "r", "spec": [op]}, open(pf, "w"))
                try:
                    amend(par, pf, log=lambda *a: None)
                    got = None
                except AmendError as e:
                    got = str(e)
                ok(got is not None and why in got and not seen and sorted(os.listdir(td)) == n0,
                   f"AM_GUARDS_BEFORE_VALIDATE {name}: refused before the schema reads the patched spec "
                   f"({(got or '')[:120]}; validated {len(seen)})")
                seen.clear()
        finally:
            schema.validate = real_validate
        shutil.rmtree(os.path.join(td, "outside"))
        # Codex r3 of #349: a patch with mixed key types (YAML) has a digest; no half-made child is left
        open(pf, "w").write("reason: r\nspec:\n- set: options.prices.index\n  value: {'2024': 1.0, 2025: 1.03}\n")
        try:
            got = amend(par, pf, log=lambda *a: None).get("child")
        except AmendError:
            got = None
        except Exception as e:  # noqa: BLE001 -- the finding
            got = f"{type(e).__name__}: {e}"
        half = [c for c in sorted(os.listdir(td)) if c.startswith("parent.amend")
                and not os.path.isfile(os.path.join(td, c, "metadata.json"))]
        ok((got is None or os.path.isdir(str(got))) and not half,
           f"AM_PATCH_DIGEST_MIXED_KEYS a YAML patch with mixed key types leaves no half-made child ({got}, {half})")
        if got and os.path.isdir(str(got)):
            shutil.rmtree(got)
        yaml.safe_dump({"reason": "r", "spec": [{"set": "constraints.envelope_usd", "value": 9200}]}, open(pf, "w"))
        st = json.load(open(os.path.join(par, "run_state.json")))
        w(par, "run_state.json", json.dumps(dict(st, state="ANALYZE", status=None, paused=None)))
        refused(lambda: amend(par, pf, log=lambda *a: None), "AM_RUNNING_PARENT_REFUSED a parent neither final nor paused")
        w(par, "run_state.json", json.dumps(st))
        os.symlink(os.path.join(td, "a1.yaml"), os.path.join(par, "data", "link.yaml"))
        refused(lambda: amend(par, pf, log=lambda *a: None), "AM_LINK_REFUSED a parent holding a link")
        os.remove(os.path.join(par, "data", "link.yaml"))
        refused(lambda: amend(par, pf, out=os.path.join(par, "figures", "c"), log=lambda *a: None),
                "AM_OUT_INSIDE_PARENT_REFUSED a child inside the parent")
        # AM_ALIAS_DEREF: YAML aliases dereference into independent values and dump alias-free; cycles still fail closed
        aliased_doc, had_al = _load_yaml_deref(b"a: &v\n  x: 1\nb: *v\n", "spec")
        aliased_after, _ = apply_ops(aliased_doc, [{"set": "b.x", "value": 9}], "spec")
        dumped_al = _dump(aliased_after, b"a: &v\n  x: 1\nb: *v\n", "alias test")
        dumped_has_alias = any(isinstance(e, yaml.AliasEvent) for e in yaml.parse(dumped_al.decode("utf-8")))
        ok(had_al and aliased_after["a"]["x"] == 1 and aliased_after["b"]["x"] == 9 and not dumped_has_alias,
           f"AM_ALIAS_DEREF YAML aliases dereference cleanly into independent alias-free values ({aliased_after})")
        refused(lambda: _load_yaml_deref(b"a: &loop\n  self: *loop\n", "spec"),
                "AM_ALIAS_CYCLE_REFUSED cyclic YAML alias still fails closed")
        sp_ = os.path.join(par, "decision_spec.yaml")
        keep_ = open(sp_, "rb").read()
        open(sp_, "ab").write(b"# edited after signing\n")
        refused(lambda: amend(par, pf, log=lambda *a: None), "AM_CHANGED_AFTER_SIGN_REFUSED the working spec is not the signed one")
        open(sp_, "wb").write(keep_)
        w(par, "run_state.json", json.dumps(dict(st, signoff="none")))
        rec3 = amend(par, pf, log=lambda *a: None)
        ok(json.load(open(os.path.join(rec3["child"], "run_state.json")))["signoff"] == "owner",
           "AM_NONE_PARENT_OWNER_CHILD a parent run without sign-off gives a child the owner signs")
        w(par, "run_state.json", json.dumps(st))
        shutil.rmtree(rec3["child"])
        # Codex round 2
        d_, _ = apply_ops({"r": {"01": 2, "1": 3}, "n": {1: 4}}, [{"set": "r.01", "value": 9}, {"set": "n.1", "value": 5}], "x")
        ok(d_ == {"r": {"01": 9, "1": 3}, "n": {1: 5}}, f"AM_NUMERIC_KEY a text key keeps its spelling ({d_})")
        v_ = {"cost": 1}
        d_, _ = apply_ops({"a": [], "b": []}, [{"add": "a", "value": v_}, {"add": "b", "value": v_},
                                              {"set": "b.0.cost", "value": 2}], "x")
        ok(d_["a"][0]["cost"] == 1, f"AM_PATCH_ALIAS_COPIED one patch value inserted twice is two values ({d_})")
        so_ = os.path.join(par, SO.SPEC_SIGNOFF)
        keep_so = open(so_, "rb").read()
        open(so_, "wb").write(keep_so[:10])
        refused(lambda: amend(par, pf, log=lambda *a: None), "AM_UNREADABLE_SIGNOFF_REFUSED a truncated sign-off record")
        open(so_, "wb").write(keep_so)
        os.makedirs(os.path.join(par, "figures", "sub"), exist_ok=True)
        os.symlink(pf, os.path.join(par, "figures", "sub", "l"))
        refused(lambda: amend(par, pf, log=lambda *a: None), "AM_PRUNED_LINK_REFUSED a link in a directory left out")
        shutil.rmtree(os.path.join(par, "figures", "sub"))
        os.makedirs(os.path.join(par, "data", "private"))
        w(par, "data/private/x.csv", "a\n")
        os.chmod(os.path.join(par, "data", "private"), 0o700)
        # a patch whose dry-sign waits for the owner: no run state, then --finish once resolved
        from toolkit.spec import geometry as _GEO
        _orig_pend = _GEO.owner_pending
        _GEO.owner_pending = lambda _rep: ["swap:0+1"]
        try:
            yaml.safe_dump({"reason": "r", "spec": [{"set": "constraints.envelope_usd", "value": 9300}]}, open(pf, "w"))
            rec4 = amend(par, pf, signoff="lead", log=lambda *a: None)
        finally:
            _GEO.owner_pending = _orig_pend
        c4 = rec4["child"]
        ok(os.stat(os.path.join(c4, "data", "private")).st_mode & 0o777 == 0o700,
           "AM_DIR_MODE_KEPT a private directory stays private")
        ok(rec4["signable"]["ok"] is False and not os.path.exists(os.path.join(c4, "run_state.json")),
           f"AM_FAILED_DRY_SIGN_NO_STATE an unresolved condition: no run state, nothing resumes ({rec4['signable']})")
        rec5 = finish(c4, log=lambda *a: None)
        ok(rec5["signable"]["ok"] is True and json.load(open(os.path.join(c4, "run_state.json")))["state"] == "SIGN"
           and f"--expect-derivations-sha256 {rec5['derivations_sha256']}" in rec5["commands"]["owner_sign"],
           f"AM_FINISH after resolving the condition the child gets its sign command and run state ({rec5['signable']})")
        shutil.rmtree(c4)
        shutil.rmtree(c2)
        # AP1-AP2: deterministic anti-p-hacking policy for autonomous post-analysis lead amendments
        sp_base = {
            "question": "Q?", "decision_maker": "DM",
            "calibration": {"method": "posterior", "targets": {"csv": "tr.csv", "holdout_csv": "ho.csv"}},
            "engine": {"build": {"id": "e1", "trials": [{"id": "TR1", "band": [0.55, 0.72]}]}},
            "options": {"packages": {"none": [], "a": ["a"]}},
            "cost_effectiveness": {"comparators": ["none", "a"]},
            "analysis": {"decision_tests": [{"id": "DT1", "type": "envelope", "values": [100, 200]}]},
        }
        sp_bad = copy.deepcopy(sp_base)
        sp_bad["question"] = "Other?"
        sp_bad["calibration"]["method"] = "none"
        sp_bad["engine"]["build"]["trials"][0]["band"] = [0.40, 0.85]
        sp_bad["options"]["packages"] = {"none": []}
        sp_bad["cost_effectiveness"]["comparators"] = ["none"]
        bad_pol = check_auto_amendment_policy(
            sp_base, sp_bad, [{"remove": "analysis.decision_tests[id=DT1]"}], allow_cal_downgrade=False
        )
        ok(len(bad_pol) >= 5 and any("downgrade" in x for x in bad_pol) and any("widen" in x for x in bad_pol)
           and any("decision_tests" in x for x in bad_pol) and any("package" in x for x in bad_pol),
           f"AP1 auto-amendment policy refuses question change, cal downgrade, trial band widening, test removal, and comparator drop ({len(bad_pol)} errors)")
        sp_ok = copy.deepcopy(sp_base)
        sp_ok["options"]["packages"]["b"] = ["b"]
        sp_ok["analysis"]["decision_tests"].append({"id": "DT2", "type": "envelope", "values": [50, 300]})
        ok_pol = check_auto_amendment_policy(
            sp_base, sp_ok, [{"add": "analysis.decision_tests", "value": {"id": "DT2"}}], allow_cal_downgrade=False
        )
        ok(ok_pol == [], f"AP2 auto-amendment policy allows additive comparators and decision tests ({ok_pol})")
        # AP3: _seed_parent_engine_ref copies admitted snapshot sources into child engine_build_parent_ref/
        par_eb = os.path.join(td, "par_eb")
        stg_eb = os.path.join(td, "stg_eb")
        os.makedirs(par_eb)
        os.makedirs(stg_eb)
        snap_sha = "a" * 64
        w(par_eb, "engine_build/admission.json",
          json.dumps({"status": "admitted", "engine_id": "toy_cf", "snapshot_sha256": snap_sha}))
        w(par_eb, f"engine_build/snapshots/{snap_sha}/engine.py", "class Model:\n    pass\n")
        w(par_eb, f"engine_build/snapshots/{snap_sha}/card.yaml", "name: built:toy_cf\n")
        w(par_eb, f"engine_build/snapshots/{snap_sha}/ENGINE_NOTES.md", "# notes\n")
        ref_info = _seed_parent_engine_ref(par_eb, stg_eb)
        ok(isinstance(ref_info, dict) and ref_info.get("parent_engine_id") == "toy_cf"
           and os.path.isfile(os.path.join(stg_eb, PARENT_ENGINE_REF, "engine.py"))
           and os.path.isfile(os.path.join(stg_eb, PARENT_ENGINE_REF, "README.json"))
           and not os.path.exists(os.path.join(stg_eb, "engine_build")),
           f"AP3 _seed_parent_engine_ref seeds read-only parent engine reference ({ref_info})")
        # AP4: _carry_forward_verified_engine carries over unchanged admitted+reviewed 0444 snapshot
        # (mode=full vs mode=recheck_a8) and refuses when engine.build changes
        from toolkit.engines.built import requested as _BREQ, snapshot as _BSNAP
        eb_req = {
            "id": "carry_cf", "kind": "closed_form", "why": "test carryover",
            "mechanisms": ["y = x"],
            "request": {
                "components": {"c": {"values": [0, 1], "absent": 0}},
                "unit_attributes": {"x": {"type": "continuous", "range": [0.1, 1.0]}},
                "outputs": {"per_capita": ["y"], "windows": {}, "cost_drivers": []},
                "age_groups": ["g0"], "parameters": [], "stochastic": False,
            },
        }
        par_c = os.path.join(td, "par_carry")
        wdir_c = os.path.join(par_c, "models", "ext", "engine_carry_cf")
        os.makedirs(wdir_c)
        w(par_c, "models/ext/engine_carry_cf/engine.py", "class Model:\n    pass\n")
        w(par_c, "models/ext/engine_carry_cf/card.yaml", "name: built:carry_cf\n")
        w(par_c, "models/ext/engine_carry_cf/ENGINE_NOTES.md", "# notes\n")
        man_c = _BSNAP.create_snapshot(wdir_c, os.path.join(par_c, "engine_build", "snapshots"), run_static=False)
        sha_c = man_c["snapshot_sha256"]
        req_sha_c = _BREQ.request_sha256(eb_req)
        pk_b = b"engine: built\n"
        w(par_c, "engine_build/bench/pack.yaml", pk_b.decode())
        w(par_c, "engine_build/admission_sheet.md", "# sheet\n")
        w(par_c, "engine_build/admission.json", json.dumps({
            "status": "admitted", "engine_id": "carry_cf", "snapshot_sha256": sha_c,
            "request_sha256": req_sha_c, "digests": {"bench/pack.yaml": _sha(pk_b)},
        }))
        w(par_c, "engine_build/review_status.json", json.dumps({
            "snapshot_sha256": sha_c, "review_unavailable": False, "verdict": "PASS", "high_count": 0,
        }))
        w(par_c, "critique_engine.yaml", "reviewer: critique-engine\nround: 1\nverdict: PASS\nblockers: []\n")
        sp_c0 = {"engine": {"build": eb_req}, "engine_parameters": {"a": 1}}
        sp_c1_full = {"engine": {"build": copy.deepcopy(eb_req)}, "engine_parameters": {"a": 1}, "note": "changed"}
        sp_c1_a8 = {"engine": {"build": copy.deepcopy(eb_req)}, "engine_parameters": {"a": 2}}
        eb_mod = copy.deepcopy(eb_req)
        eb_mod["mechanisms"] = ["y = 2*x"]
        sp_c1_mod = {"engine": {"build": eb_mod}, "engine_parameters": {"a": 1}}
        stg_full, stg_a8, stg_mod = os.path.join(td, "stg_full"), os.path.join(td, "stg_a8"), os.path.join(td, "stg_mod")
        for _d in (stg_full, stg_a8, stg_mod):
            os.makedirs(_d)
        co_full = _carry_forward_verified_engine(par_c, stg_full, sp_c0, sp_c1_full)
        co_a8 = _carry_forward_verified_engine(par_c, stg_a8, sp_c0, sp_c1_a8)
        co_mod = _carry_forward_verified_engine(par_c, stg_mod, sp_c0, sp_c1_mod)
        ok(isinstance(co_full, dict) and co_full.get("mode") == "full"
           and os.path.isfile(os.path.join(stg_full, "engine_build", "admission.json"))
           and not os.path.exists(os.path.join(stg_full, "engine_build", "signoff.json"))
           and isinstance(co_a8, dict) and co_a8.get("mode") == "recheck_a8"
           and co_mod is None,
           f"AP4 _carry_forward_verified_engine handles full/recheck_a8 carryover and rejects modified build ({co_full}, {co_a8}, {co_mod})")
        # AP5: allow_reacquire=True sets child state to ACQUIRE with append_only=True while keeping parent files
        yaml.safe_dump({"reason": "need more data", "spec": [{"set": "constraints.envelope_usd", "value": 9200}]}, open(pf, "w"))
        rec_acq = amend(par, pf, signoff="lead", allow_reacquire=True, acquire_wanted=["burden"], log=lambda *a: None)
        cst_acq = json.load(open(os.path.join(rec_acq["child"], "run_state.json")))
        ok(cst_acq["state"] == "ACQUIRE" and cst_acq["paused"] is None
           and cst_acq["acquired"]["closed"] is False and cst_acq["acquired"]["append_only"] is True
           and cst_acq["tries"]["acquire_wanted"] == ["burden"],
           f"AP5 allow_reacquire unlocks append-only ACQUIRE in child ratchet ({cst_acq['state']}, {cst_acq.get('acquired')})")
        shutil.rmtree(rec_acq["child"])
        # AP6: dry_run_amend validates good & bad patches in-memory/temp dir without mutating parent
        dr_ok = dry_run_amend(
            par,
            patch={"id": "dr_ok", "reason": "test dry run",
                   "spec": [{"set": "constraints.envelope_usd", "value": 9300}]},
            signoff="lead", auto_policy=True,
        )
        dr_bad = dry_run_amend(
            par,
            patch={"id": "dr_bad", "reason": "bad emulator switch",
                   "spec": [{"set": "calibration.method", "value": "emulator_inversion"}]},
            signoff="lead", auto_policy=True,
        )
        ok(dr_ok.get("ok") is True and not dr_ok.get("problems")
           and dr_bad.get("ok") is False and bool(dr_bad.get("problems"))
           and not os.path.exists(par + ".amend2"),
           f"AP6 dry_run_amend validates clean/invalid patches without mutating parent (ok={dr_ok}, bad={dr_bad})")
        # AP7 (PR 18): A8-only failed built snapshot carries forward as mode='re_admit' (snapshot only, no
        # admission/review/signoff copied) AND seeds engine_build_parent_ref, while refusing non-A8 failures.
        par_a8 = os.path.join(td, "par_a8_only")
        wdir_a8 = os.path.join(par_a8, "models", "ext", "engine_carry_cf")
        os.makedirs(wdir_a8)
        w(par_a8, "models/ext/engine_carry_cf/engine.py", "class Model:\n    pass\n")
        w(par_a8, "models/ext/engine_carry_cf/card.yaml", "name: built:carry_cf\n")
        w(par_a8, "models/ext/engine_carry_cf/ENGINE_NOTES.md", "# notes\n")
        man_a8 = _BSNAP.create_snapshot(wdir_a8, os.path.join(par_a8, "engine_build", "snapshots"), run_static=False)
        sha_a8 = man_a8["snapshot_sha256"]
        adm_a8_only = {
            "status": "not_admitted", "engine_id": "carry_cf", "snapshot_sha256": sha_a8,
            "request_sha256": req_sha_c, "static_problems": [],
            "checks": {
                "A1": {"status": "pass"}, "A2": {"status": "pass"}, "A4": {"status": "pass"},
                "A5": {"status": "not_applicable"}, "A6": {"status": "pass"}, "A11": {"status": "skipped"},
                "A8": {"status": "fail", "routing": "spec_amendment", "problems": ["benchmark B1 out_of_band"]},
            },
        }
        w(par_a8, "engine_build/admission.json", json.dumps(adm_a8_only))
        stg_ra = os.path.join(td, "stg_re_admit")
        os.makedirs(stg_ra)
        ref_a8 = _seed_parent_engine_ref(par_a8, stg_ra)
        co_ra = _carry_forward_verified_engine(par_a8, stg_ra, sp_c0, sp_c1_a8)
        # Also verify refusal when A6 failed alongside A8
        adm_a6_fail = copy.deepcopy(adm_a8_only)
        adm_a6_fail["checks"]["A6"]["status"] = "fail"
        w(par_a8, "engine_build/admission.json", json.dumps(adm_a6_fail))
        stg_a6f = os.path.join(td, "stg_a6_fail")
        os.makedirs(stg_a6f)
        co_a6f = _carry_forward_verified_engine(par_a8, stg_a6f, sp_c0, sp_c1_a8)
        ok(isinstance(ref_a8, dict) and os.path.isfile(os.path.join(stg_ra, PARENT_ENGINE_REF, "engine.py"))
           and isinstance(co_ra, dict) and co_ra.get("mode") == "re_admit"
           and os.path.isfile(os.path.join(stg_ra, "engine_build", "snapshots", sha_a8, "engine.py"))
           and not os.path.exists(os.path.join(stg_ra, "engine_build", "admission.json"))
           and not os.path.exists(os.path.join(stg_ra, "engine_build", "review_status.json"))
           and co_a6f is None,
           f"AP7 A8-only failed snapshot carries forward as mode=re_admit (snapshot only) and seeds parent ref; "
           f"non-A8 failure refused (co_ra={co_ra}, co_a6f={co_a6f})")
        # AP8 (PR 20.1): admitted-but-unreviewed built snapshot (e.g. post-admit prior-coupling bounce before
        # ENGINE_REVIEW) carries forward as mode='re_review' / 're_review_a8' (with admission+bench, no review/signoff),
        # while half-present review artifacts fail closed (None).
        par_rr = os.path.join(td, "par_re_review")
        shutil.copytree(par_c, par_rr)
        os.remove(os.path.join(par_rr, "engine_build", "review_status.json"))
        os.remove(os.path.join(par_rr, "critique_engine.yaml"))
        stg_rr = os.path.join(td, "stg_re_review")
        stg_rr_a8 = os.path.join(td, "stg_re_review_a8")
        stg_half = os.path.join(td, "stg_half_rev")
        for _d in (stg_rr, stg_rr_a8, stg_half):
            os.makedirs(_d)
        co_rr = _carry_forward_verified_engine(par_rr, stg_rr, sp_c0, sp_c1_full)
        co_rr_a8 = _carry_forward_verified_engine(par_rr, stg_rr_a8, sp_c0, sp_c1_a8)
        w(par_rr, "critique_engine.yaml", "reviewer: critique-engine\nround: 1\nverdict: PASS\nblockers: []\n")
        co_half = _carry_forward_verified_engine(par_rr, stg_half, sp_c0, sp_c1_full)
        ok(isinstance(co_rr, dict) and co_rr.get("mode") == "re_review"
           and os.path.isfile(os.path.join(stg_rr, "engine_build", "admission.json"))
           and not os.path.exists(os.path.join(stg_rr, "engine_build", "review_status.json"))
           and not os.path.exists(os.path.join(stg_rr, "critique_engine.yaml"))
           and isinstance(co_rr_a8, dict) and co_rr_a8.get("mode") == "re_review_a8"
           and co_half is None,
           f"AP8 admitted-unreviewed snapshot carries forward as re_review/re_review_a8 and refuses half-review ({co_rr}, {co_rr_a8}, {co_half})")
    if fails:
        print(f"FAIL: {len(fails)} self-test case(s) failed")
        return 1
    print("OK: all self-test cases passed.")
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--self-test"]:
        return _self_test()
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("parent_run", help="the parent run (with --finish: the kept child)")
    ap.add_argument("--finish", action="store_true", help="re-check a kept child whose dry-sign failed")
    ap.add_argument("--patch", default=None, help="the amendment (YAML: id, reason, spec, dossier)")
    ap.add_argument("--from-request", action="store_true", help=f"take the why (and a patch) from {REQUEST}")
    ap.add_argument("--out", default=None, help="the child run directory (default <parent>.amend<k>)")
    ap.add_argument("--signoff", choices=["owner", "lead"], default=None, help="default: the parent's mode")
    a = ap.parse_args(argv)
    try:
        rec = finish(a.parent_run) if a.finish else amend(a.parent_run, a.patch, a.from_request, a.out, a.signoff)
    except AmendError as e:
        print(f"Refused: {e}", file=sys.stderr)
        return 1
    return 0 if rec["signable"]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
