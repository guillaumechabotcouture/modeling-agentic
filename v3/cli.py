#!/usr/bin/env python3
"""CLI entrypoint for modeling-agentic v3 (`python -m v3.cli` or `python main.py`)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

from v3.adapters.codex_cli import DEFAULT_CODEX_FALLBACK_MODEL, DEFAULT_CODEX_MODEL
from v3.lib.acquire_cache import validate_cache_dir
from v3.orchestrator import CHECKPOINTS, STOP_AFTER_POINTS, V3Config, V3Orchestrator

DEFAULT_CLAUDE_MODEL = "claude-fable-5-2"
_PREVIEW_MODEL_IDS = frozenset({"claude-fable-5-2", "gpt-rosalind-astra", "gpt-6.2-sol-healthcare"})


def load_dotenv_files(env_files: Sequence[str | Path] | None = None) -> list[str]:
    """Load KEY=VALUE pairs from explicit --env-file paths and local .env files without overwriting exported env vars."""
    repo_root = Path(__file__).resolve().parents[1]
    candidates = [Path(raw).expanduser() for raw in (env_files or ()) if raw]
    for auto_p in (Path.cwd() / ".env", repo_root / ".env"):
        if auto_p not in candidates:
            candidates.append(auto_p)

    loaded_paths: list[str] = []
    seen: set[Path] = set()
    for path in candidates:
        try:
            rp = path.resolve()
        except OSError:
            continue
        if rp in seen or not rp.is_file():
            continue
        seen.add(rp)
        try:
            lines = rp.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("export "):
                s = s[7:].strip()
            if "=" not in s:
                continue
            key, val = (part.strip() for part in s.split("=", 1))
            if not key or not key.replace("_", "").isalnum():
                continue
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            os.environ.setdefault(key, val)
        loaded_paths.append(str(rp))
    return loaded_paths


def _probe_cli(binary: str) -> tuple[str | None, str]:
    """Locate a CLI binary on PATH (plus common local bin dirs) and read its --version string."""
    search_path = os.environ.get("PATH", "")
    extra = [str(Path.home() / ".local" / "bin"), "/opt/homebrew/bin", "/usr/local/bin"]
    existing = search_path.split(os.pathsep) if search_path else []
    combined = os.pathsep.join([p for p in extra if p and p not in existing] + ([search_path] if search_path else []))
    found = shutil.which(binary, path=combined)
    if not found:
        return None, ""
    try:
        cp = subprocess.run([found, "--version"], capture_output=True, text=True, timeout=8)
        ver = (cp.stdout or cp.stderr or "").strip().splitlines()
        return found, (ver[0].strip() if ver else "")
    except Exception:
        return found, ""


def _probe_claude_isolated_auth(claude_bin: str | None, env: dict[str, str]) -> tuple[bool, str]:
    """Check whether `claude` can authenticate inside a fresh, empty CLAUDE_CONFIG_DIR (matching run_claude)."""
    if not claude_bin or not Path(claude_bin).is_file():
        return False, "claude binary unavailable for isolated auth check"
    with tempfile.TemporaryDirectory(prefix="ma_claude_auth_check_") as td:
        probe_env = dict(env)
        probe_env["IS_SANDBOX"] = "1"
        probe_env["CLAUDE_CONFIG_DIR"] = td
        probe_env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        try:
            cp = subprocess.run(
                [claude_bin, "auth", "status", "--json"],
                env=probe_env,
                capture_output=True,
                text=True,
                timeout=8,
            )
        except Exception as exc:
            return False, f"isolated auth probe error ({type(exc).__name__})"
        raw = (cp.stdout or "").strip() or (cp.stderr or "").strip()
        try:
            data = json.loads(raw) if raw else {}
        except Exception:
            data = {}
        if cp.returncode == 0 and isinstance(data, dict) and data.get("loggedIn") is True:
            method = str(data.get("authMethod") or "isolated").strip()
            return True, f"isolated CLAUDE_CONFIG_DIR auth ({method})"
        return False, "not logged in inside isolated CLAUDE_CONFIG_DIR"


def _has_provider_auth(
    cli_name: str,
    env: dict[str, str],
    home: Path,
    *,
    cli_path: str | None = None,
    claude_auth_prober: Any = None,
) -> tuple[bool, str]:
    """Detect whether runtime-usable credentials are available for a provider."""
    if cli_name == "claude":
        for var in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_AUTH_TOKEN"):
            if env.get(var, "").strip():
                return True, var
        for backend_var in ("CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY"):
            if env.get(backend_var, "").strip().lower() in ("1", "true", "yes"):
                return True, backend_var
        prober = claude_auth_prober or _probe_claude_isolated_auth
        iso_ok, iso_desc = prober(cli_path, env)
        if iso_ok:
            return True, iso_desc
        claude_dir = home / ".claude"
        has_host_dir = claude_dir.is_dir() and any(
            (claude_dir / f).is_file() for f in (".credentials.json", "credentials.json", "settings.json")
        )
        if has_host_dir:
            return (
                False,
                "not available inside isolated per-run CLAUDE_CONFIG_DIR (`claude login` is not inherited by "
                "isolated runs; set ANTHROPIC_API_KEY in .env — or ANTHROPIC_AUTH_TOKEN when using a gateway/proxy "
                "with ANTHROPIC_BASE_URL — or set CLAUDE_CODE_OAUTH_TOKEN via `claude setup-token`)",
            )
        return (
            False,
            "missing (set ANTHROPIC_API_KEY in .env, or ANTHROPIC_AUTH_TOKEN when using a gateway/proxy with "
            "ANTHROPIC_BASE_URL; note: `claude login` is not inherited by isolated per-run CLAUDE_CONFIG_DIR)",
        )
    if cli_name == "codex":
        if env.get("OPENAI_API_KEY", "").strip():
            return True, "OPENAI_API_KEY"
        codex_auth = home / ".codex" / "auth.json"
        if codex_auth.is_file() and codex_auth.stat().st_size > 0:
            return True, "~/.codex/auth.json login"
        return False, "missing (set OPENAI_API_KEY or run `codex login`)"
    return False, "unknown provider"


def run_preflight_check(
    *,
    builder: str,
    builder_model: str,
    critic: str,
    critic_model: str,
    critic_fallback_model: str | None,
    loaded_env_files: Sequence[str] = (),
    env: dict[str, str] | None = None,
    home: Path | None = None,
    cli_prober: Any = None,
    claude_auth_prober: Any = None,
) -> tuple[bool, list[str]]:
    """Run a zero-dollar (<2s) environment pre-flight check for the autonomous multi-model CLI."""
    env_map = env if env is not None else dict(os.environ)
    home_dir = home if home is not None else Path.home()
    probe = cli_prober or _probe_cli

    lines = ["modeling-agentic v4.1 — Pre-Flight Environment Check", "=" * 54]
    py_ok = sys.version_info >= (3, 10)
    ok = py_ok
    lines.append(f"[{'PASS' if py_ok else 'FAIL'}] Python: {sys.version.split()[0]} (requires >= 3.10)")
    if loaded_env_files:
        lines.append(f"[INFO] Loaded .env file(s): {', '.join(loaded_env_files)}")

    required_mods = (("numpy", "numpy"), ("scipy", "scipy"), ("pandas", "pandas"), ("matplotlib", "matplotlib"), ("yaml", "PyYAML"), ("requests", "requests"))
    missing = [pkg for mod, pkg in required_mods if importlib.util.find_spec(mod) is None]
    if missing:
        ok = False
        lines.append(f"[FAIL] Missing Python packages: {', '.join(missing)} -> run: pip install -r requirements.txt")
    else:
        lines.append("[PASS] Core scientific Python packages installed (numpy, scipy, pandas, matplotlib, PyYAML, requests)")

    if importlib.util.find_spec("docx") is not None:
        lines.append("[PASS] Optional Word export package installed (python-docx)")
    else:
        lines.append("[WARN] Optional python-docx not installed (--export-docx will skip .docx rendering; pip install python-docx)")

    for cli_name in dict.fromkeys((builder, critic)):
        path_found, ver = probe(cli_name)
        if path_found:
            lines.append(f"[PASS] CLI `{cli_name}`: {path_found}" + (f" ({ver})" if ver else ""))
        else:
            ok = False
            hint = "curl -fsSL https://claude.ai/install.sh | bash" if cli_name == "claude" else "npm install -g @openai/codex"
            lines.append(f"[FAIL] CLI `{cli_name}` not found on PATH -> install: {hint}")
        auth_ok, auth_desc = _has_provider_auth(
            cli_name,
            env_map,
            home_dir,
            cli_path=path_found,
            claude_auth_prober=claude_auth_prober,
        )
        ok = ok and auth_ok
        lines.append(f"[{'PASS' if auth_ok else 'FAIL'}] Auth for `{cli_name}`: {auth_desc}")
        if (
            cli_name == "claude"
            and env_map.get("ANTHROPIC_BASE_URL", "").strip()
            and env_map.get("ANTHROPIC_API_KEY", "").strip()
        ):
            if env_map.get("ANTHROPIC_AUTH_TOKEN", "").strip():
                lines.append(
                    "[WARN] Both `ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_TOKEN` are set with `ANTHROPIC_BASE_URL`: "
                    "`ANTHROPIC_API_KEY` takes precedence in Claude Code and gateway/proxy keys in `ANTHROPIC_API_KEY` "
                    "can fail with `Not logged in` inside isolated per-run `CLAUDE_CONFIG_DIR` sessions — unset "
                    "`ANTHROPIC_API_KEY` and keep the gateway key only in `ANTHROPIC_AUTH_TOKEN`."
                )
            else:
                lines.append(
                    "[WARN] `ANTHROPIC_BASE_URL` is set with `ANTHROPIC_API_KEY` (`ANTHROPIC_AUTH_TOKEN` unset): "
                    "gateway/proxy keys in `ANTHROPIC_API_KEY` can pass `claude auth status` yet fail with "
                    "`Not logged in` inside isolated per-run `CLAUDE_CONFIG_DIR` sessions — move gateway keys to "
                    "`ANTHROPIC_AUTH_TOKEN` and unset `ANTHROPIC_API_KEY`."
                )

    lines.append(
        f"[INFO] Configured models: builder={builder}:{builder_model} | critic={critic}:{critic_model}"
        + (f" (fallback={critic_fallback_model})" if critic_fallback_model else "")
    )
    preview_used = sorted(m for m in {builder_model, critic_model, critic_fallback_model or ""} if m in _PREVIEW_MODEL_IDS)
    if preview_used:
        lines.append(
            f"[NOTE] Preview/org model ID(s) configured ({', '.join(preview_used)}). "
            "If your account uses standard public models, set V3_BUILDER_MODEL / V3_CRITIC_MODEL in .env "
            "or pass e.g. --builder-model claude-opus-4-6 --critic-model gpt-5.2 --critic-fallback-model gpt-5.2"
        )
    lines.append("=" * 54)
    lines.append("[READY] Environment is ready for autonomous multi-model CLI runs." if ok else "[NOT READY] Fix the [FAIL] items above and re-run `python main.py --check`.")
    return ok, lines


def _set_orchestrator_process_name(name: str = "v3-orch") -> bool:
    """Rename Linux /proc/self/comm so builder `pkill -x python3` / `killall python3` cannot kill the orchestrator."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        raw = name.encode("ascii", errors="ignore")[:15] + b"\x00"
        return libc.prctl(15, ctypes.c_char_p(raw), 0, 0, 0) == 0
    except Exception:
        return False


def main(argv: list[str] | None = None) -> int:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--env-file", action="append", default=[])
    pre_args, _ = pre.parse_known_args(argv)
    loaded_env = load_dotenv_files(pre_args.env_file)

    ap = argparse.ArgumentParser(description="Run modeling-agentic v3 autonomous multi-model scientist pipeline")
    ap.add_argument("--check", action="store_true", help="Run a zero-dollar pre-flight environment & CLI check and exit")
    ap.add_argument("--env-file", action="append", default=[], help="Optional .env file(s) with API keys / model defaults")
    ap.add_argument("--instruction-file", help="Path to commission / task instruction markdown file (required unless --check)")
    ap.add_argument("--app-dir", default=os.environ.get("V3_APP_DIR", "/app"), help="Workspace root directory")
    ap.add_argument("--log-dir", default="", help="Directory for stage logs and run metadata (default: <app-dir>/v3_logs)")
    ap.add_argument("--state-dir", type=Path, help="Private directory outside workspace and logs for resume checkpoints")
    ap.add_argument("--resume-from", choices=CHECKPOINTS)
    ap.add_argument("--prepared-intake", action="store_true", help="Use staged inputs and seal them before any agent access")
    ap.add_argument("--builder", choices=["claude", "codex"], default=os.environ.get("V3_BUILDER", "claude"))
    ap.add_argument("--builder-model", default=os.environ.get("V3_BUILDER_MODEL", DEFAULT_CLAUDE_MODEL))
    ap.add_argument("--critic", choices=["codex", "claude"], default=os.environ.get("V3_CRITIC", "codex"))
    ap.add_argument("--critic-model", default=os.environ.get("V3_CRITIC_MODEL", DEFAULT_CODEX_MODEL))
    ap.add_argument("--critic-fallback-model", default=os.environ.get("V3_CRITIC_FALLBACK_MODEL", DEFAULT_CODEX_FALLBACK_MODEL))
    ap.add_argument("--mode", choices=["standard", "deep"], default="standard")
    cons_grp = ap.add_mutually_exclusive_group()
    cons_grp.add_argument("--consortium-boxloop", dest="consortium_boxloop", action="store_true", default=None)
    cons_grp.add_argument("--no-consortium-boxloop", dest="consortium_boxloop", action="store_false")
    ap.add_argument("--consortium-timeout", type=int, default=int(os.environ["V3_CONSORTIUM_TIMEOUT_S"]) if os.environ.get("V3_CONSORTIUM_TIMEOUT_S") else None)
    lab_grp = ap.add_mutually_exclusive_group()
    lab_grp.add_argument("--enable-upfront-lab", dest="enable_upfront_lab", action="store_true", default=True)
    lab_grp.add_argument("--no-upfront-lab", dest="enable_upfront_lab", action="store_false")
    ap.add_argument("--max-upfront-lab-rounds", type=int, default=1, help="Maximum conditional Upfront Lab waves (0-2)")
    ap.add_argument("--stop-after", choices=STOP_AFTER_POINTS, default=None, help="Stop cleanly after a pipeline phase (holdout remains sealed)")
    ap.add_argument("--compute", choices=["local", "auto", "coiled"], default="auto")
    ap.add_argument("--compute-cap-core-hours", type=float, default=None)
    ap.add_argument("--max-cal-repairs", type=int, default=4)
    ap.add_argument("--max-verify-repairs", type=int, default=3)
    ap.add_argument("--idle-timeout", type=int, default=int(os.environ.get("V3_IDLE_TIMEOUT_S", "480")))
    ap.add_argument("--run-deadline", type=int, default=int(os.environ["V3_RUN_DEADLINE_S"]) if os.environ.get("V3_RUN_DEADLINE_S") else None)
    ap.add_argument("--max-budget-usd", type=float, default=None)
    ap.add_argument("--disable-holdout-seal", action="store_true", help="Disable host-managed pre-holdout tabular seal")
    ap.add_argument("--enable-g1-autopsy", action="store_true", default=False, help="Enable legacy opt-in G0->G1 cross-model structural autopsy pass (retired by default)")
    ap.add_argument("--disable-g1-autopsy", action="store_true", help="Compatibility flag (G1 autopsy is disabled by default; overrides --enable-g1-autopsy)")
    ap.add_argument("--disable-stage2a5-mech-gate", action="store_true")
    ap.add_argument("--acquire-cache-dir", type=Path, default=None, help="Directory for Stage-1 HTTP acquisition cache (MA_ACQUIRE_CACHE_DIR)")
    ap.add_argument("--no-acquire-cache", action="store_true", help="Disable Stage-1 HTTP acquisition cache (MA_ACQUIRE_CACHE=off)")
    ap.add_argument("--local-data-dir", type=Path, default=None, help="Optional local data directory to auto-ingest before Stage 1")
    ap.add_argument("--local-data-exclude-regex", default=None, help="Optional case-insensitive regex to exclude matching files/content during --local-data-dir auto-ingest")
    ap.add_argument("--pre-access-holdout-seal", type=Path, default=None, help="Optional YAML/JSON holdout_seal spec applied by host BEFORE Stage 1 agent access")
    ap.add_argument("--intervention-contract", type=Path, default=None, help="Optional shared intervention_contract.yaml defining common eligibility, costing, and study phase")
    ap.add_argument("--export-docx", action="store_true", help="Also render publication_brief.docx if python-docx is installed")
    ap.add_argument("--repro-timeout", type=int, default=int(os.environ.get("V3_REPRO_TIMEOUT_S", "420")))
    ap.add_argument("--v3", action="store_true", help="Explicit pipeline declaration alias for cloud launchers")
    ap.add_argument("--launcher", default=os.environ.get("MA_LAUNCHER", ""), help="Optional launcher identifier for run metadata")
    ap.add_argument("--allow-unverified-exit0", action="store_true", help="Exit 0 even if final verification fails")
    args = ap.parse_args(argv)

    if args.check:
        ready, report_lines = run_preflight_check(
            builder=args.builder, builder_model=args.builder_model,
            critic=args.critic, critic_model=args.critic_model,
            critic_fallback_model=args.critic_fallback_model or None, loaded_env_files=loaded_env,
        )
        print("\n".join(report_lines), flush=True)
        return 0 if ready else 1

    if not args.instruction_file:
        ap.error("--instruction-file is required (or pass --check to verify your environment)")
    if args.resume_from and args.stop_after is not None:
        ap.error("Cannot combine --resume-from with --stop-after")
    if (args.resume_from or args.prepared_intake) and args.state_dir is None:
        ap.error("--resume-from and --prepared-intake require --state-dir")
    for flag, val in (("--compute-cap-core-hours", args.compute_cap_core_hours), ("--max-budget-usd", args.max_budget_usd)):
        if val is not None and not (math.isfinite(val) and val > 0):
            ap.error(f"{flag} must be a finite positive number")
    if args.max_upfront_lab_rounds < 0:
        ap.error("--max-upfront-lab-rounds must be >= 0")

    app_dir = Path(args.app_dir).expanduser().resolve()
    log_dir = Path(args.log_dir).expanduser().resolve() if args.log_dir else (app_dir / "v3_logs")
    state_dir = args.state_dir.expanduser().resolve() if args.state_dir else None

    if args.local_data_exclude_regex:
        try:
            re.compile(args.local_data_exclude_regex, re.I)
        except re.error as exc:
            ap.error(f"--local-data-exclude-regex invalid regex: {exc}")

    validated_cache_dir: Path | None = None
    if args.acquire_cache_dir is not None:
        forbidden = tuple(d for d in (app_dir, log_dir, state_dir) if d is not None)
        try:
            validated_cache_dir = validate_cache_dir(args.acquire_cache_dir, forbidden_dirs=forbidden)
        except ValueError as exc:
            ap.error(f"--acquire-cache-dir invalid: {exc}")

    validated_local_dir: Path | None = None
    if args.local_data_dir is not None:
        if args.prepared_intake:
            ap.error("--local-data-dir cannot be combined with --prepared-intake")
        raw_local = args.local_data_dir.expanduser()
        if raw_local.is_symlink():
            ap.error(f"--local-data-dir must not be a symlink: {raw_local}")
        if not raw_local.exists() or not raw_local.is_dir():
            ap.error(f"--local-data-dir must exist and be a directory: {raw_local}")
        local_res = raw_local.resolve()
        data_res = (app_dir / "data_collected").resolve()
        if (
            local_res == app_dir
            or local_res == data_res
            or data_res in local_res.parents
            or local_res in data_res.parents
            or app_dir in local_res.parents
        ):
            ap.error(
                f"--local-data-dir ({local_res}) must not overlap workspace ({app_dir}) or data_collected ({data_res})"
            )
        validated_local_dir = local_res

    validated_pre_seal: Path | None = None
    if args.pre_access_holdout_seal is not None:
        if args.disable_holdout_seal:
            raise SystemExit("--pre-access-holdout-seal cannot be combined with --disable-holdout-seal")
        if args.prepared_intake:
            raise SystemExit("--pre-access-holdout-seal cannot be combined with --prepared-intake")
        raw_seal = Path(args.pre_access_holdout_seal).expanduser()
        if raw_seal.is_symlink() or (raw_seal.parent.exists() and (raw_seal.parent.resolve() / raw_seal.name) != raw_seal.resolve()):
            raise SystemExit(f"--pre-access-holdout-seal must not be a symlink: {raw_seal}")
        if not raw_seal.is_file():
            raise SystemExit(f"--pre-access-holdout-seal does not exist: {raw_seal}")
        validated_pre_seal = raw_seal.resolve()

    validated_ic: Path | None = None
    if args.intervention_contract is not None:
        raw_ic = Path(args.intervention_contract).expanduser()
        cur_p = raw_ic if raw_ic.is_absolute() else (Path.cwd() / raw_ic)
        _mac_sys_links = frozenset({"/var", "/tmp", "/etc"})
        check_p = cur_p
        while True:
            if check_p.is_symlink() and str(check_p) not in _mac_sys_links:
                raise SystemExit(f"--intervention-contract must not be or traverse a symlink: {raw_ic}")
            if check_p.parent == check_p:
                break
            check_p = check_p.parent
        if not raw_ic.is_file():
            raise SystemExit(f"--intervention-contract does not exist: {raw_ic}")
        from v3 import verifier as _v3_verifier
        try:
            ic_doc = _v3_verifier._load_yaml_strict_unique(raw_ic.read_text(encoding="utf-8"))
        except Exception as exc:
            raise SystemExit(f"--intervention-contract parse error ({raw_ic}): {exc}") from exc
        ic_hard, _, _ = _v3_verifier.validate_intervention_contract_doc(ic_doc)
        if ic_hard:
            raise SystemExit(f"--intervention-contract schema invalid: {'; '.join(ic_hard)}")
        validated_ic = raw_ic.resolve()

    app_dir.mkdir(parents=True, exist_ok=True)
    instruction = Path(args.instruction_file).expanduser().read_text(encoding="utf-8").strip()
    cfg = V3Config(
        app_dir=app_dir, log_dir=log_dir,
        state_dir=state_dir,
        resume_from=args.resume_from, prepared_intake=args.prepared_intake,
        builder=args.builder, builder_model=args.builder_model,
        critic=args.critic, critic_model=args.critic_model,
        critic_fallback_model=args.critic_fallback_model or None,
        mode=args.mode, consortium_boxloop=args.consortium_boxloop,
        consortium_timeout_s=args.consortium_timeout,
        enable_upfront_lab=args.enable_upfront_lab,
        max_upfront_lab_rounds=args.max_upfront_lab_rounds,
        stop_after=args.stop_after,
        compute_mode=args.compute, compute_cap_core_hours=args.compute_cap_core_hours,
        max_cal_repairs=args.max_cal_repairs, max_verify_repairs=args.max_verify_repairs,
        idle_timeout_s=args.idle_timeout, run_deadline_s=args.run_deadline,
        max_budget_usd=args.max_budget_usd,
        enable_holdout_seal=not args.disable_holdout_seal,
        enable_g1_structural_autopsy=bool(args.enable_g1_autopsy and not args.disable_g1_autopsy),
        enable_stage2a5_mech_gate=not args.disable_stage2a5_mech_gate,
        export_docx=args.export_docx, repro_timeout_s=args.repro_timeout,
        extra_pythonpath=str(Path(__file__).resolve().parents[1]),
        launcher=args.launcher or None,
        acquire_cache_mode="off" if args.no_acquire_cache else "",
        acquire_cache_dir=validated_cache_dir,
        local_data_dir=validated_local_dir,
        local_data_exclude_regex=args.local_data_exclude_regex,
        pre_access_holdout_seal=validated_pre_seal,
        intervention_contract=validated_ic,
    )
    _set_orchestrator_process_name("v3-orch")
    meta = V3Orchestrator(cfg).run(instruction)
    print(
        f"[v3] status={meta['status']} total=${meta['total_cost_usd']:.2f} "
        f"(builder=${meta['builder_cost_usd']:.2f}, critic=${meta['critic_cost_usd']:.2f}) "
        f"wall={meta['total_seconds']}s verify_ok={meta.get('verify_ok')} "
        f"pub_brief_ok={meta.get('stage5_pub_brief_ok')} ({meta.get('stage5_pub_brief_bytes', 0)}B)",
        flush=True,
    )
    status = str(meta.get("status") or "")
    if status == "consortium_execution_failed":
        return 1
    stopped_clean = status in ("stopped_after_intake", "stopped_after_consortium")
    return 0 if (meta.get("verify_ok") or stopped_clean or args.allow_unverified_exit0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
