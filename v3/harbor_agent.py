"""Harbor benchmark agent adapter for production modeling-agentic v3/v5.

Uploads the entire `v3/` package cleanly into `/opt/modeling-agentic-v3/v3/`, registers it on
Python's site-packages path so models can `import v3.lib.{acquire,calib,cea,plots,compute}`,
and executes `python3 -m v3.cli` inside the task container.

Requires `harbor` only when instantiating `V3Agent` (pure helpers remain importable without `harbor`).
"""
from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import re
import shlex
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, ClassVar, Mapping

from v3.adapters.codex_cli import DEFAULT_CODEX_FALLBACK_MODEL, DEFAULT_CODEX_MODEL
from v3.lib.dmb_format import format_validated_v5_harbor_flag

V3_PKG_DIR = Path(__file__).resolve().parent
CONTAINER_V3_ROOT = "/opt/modeling-agentic-v3"
CLAUDE_RELEASES_BASE_URL = "https://downloads.claude.ai/claude-code-releases"
_SAFE_PLATFORM_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,31}$")
_SAFE_VERSION_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9._-]+)?$")
_SHA256_HEX_RE = re.compile(r"^[a-f0-9]{64}$")
_ARCH_PROBE_CMD = (
    'export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"; '
    'a=$(uname -m); case "$a" in x86_64|amd64) a=x64;; aarch64|arm64) a=arm64;; esac; '
    'musl=""; if [ -f /lib/libc.musl-x86_64.so.1 ] || [ -f /lib/libc.musl-aarch64.so.1 ]; then musl="-musl"; fi; '
    'if command -v claude >/dev/null 2>&1; then echo "PRESENT"; else echo "linux-${a}${musl}"; fi'
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _newest_cached_binary(root: Path, plat: str) -> Path | None:
    cands = [
        p for p in root.glob(f"claude-*-{plat}")
        if p.is_file() and not p.is_symlink() and p.stat().st_size > 0
    ]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def _fetch_claude_manifest_info(base_url: str, plat: str, timeout_s: float) -> tuple[str, str, str] | None:
    with urllib.request.urlopen(f"{base_url}/latest", timeout=timeout_s) as r_ver:
        version = r_ver.read().decode("utf-8", errors="ignore").strip()
    if not _SAFE_VERSION_RE.match(version):
        return None
    with urllib.request.urlopen(f"{base_url}/{version}/manifest.json", timeout=timeout_s) as r_man:
        manifest = json.loads(r_man.read().decode("utf-8", errors="replace"))
    plat_info = (manifest.get("platforms") or {}).get(plat) if isinstance(manifest, dict) else None
    if not isinstance(plat_info, dict):
        return None
    expected_sha = str(plat_info.get("checksum") or "").strip().lower()
    if not _SHA256_HEX_RE.match(expected_sha):
        return None
    bin_name = Path(str(plat_info.get("binary") or "claude").strip()).name or "claude"
    return version, expected_sha, bin_name


def _download_verified_binary(url: str, target: Path, expected_sha: str, timeout_s: float) -> Path | None:
    tmp_p = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as r_bin, tmp_p.open("wb") as out_f:
            while blk := r_bin.read(1024 * 1024):
                out_f.write(blk)
        if _sha256_file(tmp_p) != expected_sha:
            tmp_p.unlink(missing_ok=True)
            return None
        os.chmod(tmp_p, 0o755)
        os.replace(tmp_p, target)
        return target
    except Exception:
        tmp_p.unlink(missing_ok=True)
        return None


def ensure_cached_claude_binary(
    platform: str,
    *,
    cache_dir: Path | None = None,
    base_url: str = CLAUDE_RELEASES_BASE_URL,
    timeout_s: float = 15.0,
    download_timeout_s: float = 900.0,
) -> Path | None:
    """Host-side SHA-256-verified cache of the Linux Claude CLI binary so concurrent containers never
    re-download >300 MB over the network. Returns None cleanly on failure so container bootstrap can run."""
    plat = str(platform or "").strip()
    if not _SAFE_PLATFORM_RE.match(plat):
        return None
    root = Path(
        cache_dir
        or os.environ.get("V3_CLAUDE_BIN_CACHE_DIR")
        or (Path.home() / ".cache" / "modeling-agentic-v3" / "claude_bins")
    )
    try:
        root.mkdir(parents=True, exist_ok=True)
        lock_p = root / f".claude_{plat}.lock"
        with lock_p.open("a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                info = _fetch_claude_manifest_info(base_url, plat, timeout_s)
                if info is None:
                    return _newest_cached_binary(root, plat)
                version, expected_sha, bin_name = info
                target = root / f"claude-{version}-{plat}"
                if target.is_file() and not target.is_symlink() and _sha256_file(target) == expected_sha:
                    return target
                url = f"{base_url}/{version}/{plat}/{bin_name}"
                downloaded = _download_verified_binary(url, target, expected_sha, download_timeout_s)
                return downloaded if downloaded is not None else _newest_cached_binary(root, plat)
            except Exception:
                return _newest_cached_binary(root, plat)
    except OSError:
        return _newest_cached_binary(root, plat)


def collect_v3_package_files(pkg_dir: Path = V3_PKG_DIR) -> list[tuple[Path, str]]:
    """Return `(host_path, container_rel_path)` for every tracked `.py` file under `v3/`."""
    out: list[tuple[Path, str]] = []
    for p in sorted(pkg_dir.rglob("*.py")):
        if not p.is_file() or p.is_symlink() or "__pycache__" in p.parts:
            continue
        rel = p.relative_to(pkg_dir.parent).as_posix()
        out.append((p, rel))
    return out


def load_dotenv_keys(paths: tuple[str, ...]) -> dict[str, str]:
    """Read API keys from optional dotenv paths without overriding explicit environment vars."""
    wanted = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_BASE_URL", "OPENAI_BASE_URL")
    out: dict[str, str] = {}
    for raw_p in paths:
        fp = Path(raw_p)
        if not fp.is_file():
            continue
        for raw in fp.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = raw.strip()
            if not ln or ln.startswith("#") or "=" not in ln:
                continue
            k, v = ln.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k in wanted and v:
                out.setdefault(k, v)
    return out


def build_setup_install_command(builder: str, critic: str) -> str:
    """Build container setup command installing only required provider CLIs and registering v3."""
    needed = {str(builder or "").strip(), str(critic or "").strip()}
    parts = [
        "set -euo pipefail;",
        'export PATH="$HOME/.local/bin:/usr/local/bin:$PATH";',
    ]
    if "claude" in needed:
        parts.append(
            "if ! command -v claude >/dev/null 2>&1; then "
            "curl -fsSL https://downloads.claude.ai/claude-code-releases/bootstrap.sh | bash -s -- latest; fi;"
        )
    if "codex" in needed:
        parts.append(
            "if ! command -v codex >/dev/null 2>&1; then "
            "npm install -g @openai/codex@latest --no-audit --no-fund; fi;"
        )
    pth_py = (
        "import site, pathlib; "
        f"[pathlib.Path(d, 'modeling_agentic_v3.pth').write_text('{CONTAINER_V3_ROOT}\\n') "
        "for d in site.getsitepackages() if pathlib.Path(d).is_dir()]"
    )
    smoke_py = "import v3.lib.acquire, v3.lib.calib, v3.lib.cea, v3.lib.ensemble, v3.lib.plots, v3.verifier; print('v3 OK')"
    checks = [f'python3 -c "{pth_py}"', f'python3 -c "{smoke_py}"']
    if "claude" in needed:
        checks.append("claude --version")
    if "codex" in needed:
        checks.append("codex --version")
    parts.append(" && ".join(checks))
    return " ".join(parts)


def resolve_run_env(
    opts: Any,
    extra_env: Mapping[str, str],
    env_keys: Mapping[str, str],
) -> dict[str, str]:
    """Assemble container runtime env and verify API keys required by builder/critic providers."""
    run_env: dict[str, str] = {
        "IS_SANDBOX": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": CONTAINER_V3_ROOT,
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2",
    }
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_BASE_URL", "OPENAI_BASE_URL"):
        v = extra_env.get(k) or os.environ.get(k) or env_keys.get(k)
        if v:
            run_env[k] = v
    needed_providers = {opts.builder, opts.critic}
    missing_keys: list[str] = []
    if "claude" in needed_providers and not run_env.get("ANTHROPIC_API_KEY"):
        missing_keys.append("ANTHROPIC_API_KEY")
    if ("codex" in needed_providers or "openai_api" in needed_providers) and not run_env.get("OPENAI_API_KEY"):
        missing_keys.append("OPENAI_API_KEY")
    if missing_keys:
        raise RuntimeError(
            f"V3Agent missing required API key(s) for {sorted(needed_providers)}: {', '.join(missing_keys)}"
        )
    return run_env


_V5_OPT_FLAGS: tuple[tuple[str, str, str], ...] = (
    ("v5_spec", "--v5-spec", "str"),
    ("v5_builder_harness", "--v5-builder-harness", "str"),
    ("v5_max_sprints", "--v5-max-sprints", "int"),
    ("v5_sprint_budget_usd", "--v5-sprint-budget-usd", "float"),
    ("v5_sprint_evaluator", "--v5-sprint-evaluator", "str"),
    ("v5_branch_deadline", "--v5-branch-deadline", "float"),
    ("v5_post_unlock_grace", "--v5-post-unlock-grace", "float"),
    ("v5_max_critic_repairs", "--v5-max-critic-repairs", "int"),
    ("v5_critic_repair_deadline", "--v5-critic-repair-deadline", "float"),
)


def _append_pipeline_flags(flags: list[str], opts: Any) -> None:
    pipeline = str(getattr(opts, "pipeline", "v4") or "v4").strip()
    if pipeline == "v5":
        flags.append("--pipeline v5")
        flags.append(f"--v5-parallel-branches {int(getattr(opts, 'v5_parallel_branches', 2))}")
        for attr, flag, kind in _V5_OPT_FLAGS:
            fmt = format_validated_v5_harbor_flag(attr, kind, getattr(opts, attr, None), shlex.quote)
            if fmt is not None:
                flags.append(f"{flag} {fmt}")
        if bool(getattr(opts, "v5_dmb_export", True)):
            flags.append("--v5-dmb-export")
        return
    if opts.consortium_boxloop is True:
        flags.append("--consortium-boxloop")
    elif opts.consortium_boxloop is False:
        flags.append("--no-consortium-boxloop")
    if not opts.enable_stage2a5_mech_gate:
        flags.append("--disable-stage2a5-mech-gate")
    if opts.export_docx:
        flags.append("--export-docx")
    if opts.resume_from:
        flags.append(f"--resume-from {shlex.quote(opts.resume_from)}")


def build_cli_command(opts: Any, log_dir: str, log_path: str) -> str:
    """Build the container shell command invoking `python3 -m v3.cli` for v4 or v5 pipelines."""
    flags: list[str] = [
        f"--critic-fallback-model {shlex.quote(opts.critic_fallback_model or '')}",
        f"--idle-timeout {int(opts.idle_timeout_s)}",
        f"--max-cal-repairs {int(opts.max_cal_repairs)}",
        f"--run-deadline {max(300, int(opts.exec_timeout_sec) - 600)}",
    ]
    _append_pipeline_flags(flags, opts)
    if opts.state_dir:
        flags.append(f"--state-dir {shlex.quote(opts.state_dir)}")
    if opts.prepared_intake:
        flags.append("--prepared-intake")
    extra_flags = (" " + " ".join(flags)) if flags else ""
    return (
        f"mkdir -p {shlex.quote(log_dir)} /app/data_collected /app/model /app/output && "
        f"python3 -m v3.cli "
        f"--instruction-file /tmp/v3_instruction.txt "
        f"--app-dir /app "
        f"--builder {shlex.quote(opts.builder)} "
        f"--builder-model {shlex.quote(opts.builder_model)} "
        f"--critic {shlex.quote(opts.critic)} "
        f"--critic-model {shlex.quote(opts.critic_model)} "
        f"--mode {shlex.quote(opts.mode)} "
        f"--max-verify-repairs {int(opts.max_verify_repairs)} "
        f"--log-dir {shlex.quote(log_dir)}"
        f"{extra_flags} "
        f"> {shlex.quote(log_path)} 2>&1"
    )


def _populate_agent_context(context: Any, exit_code: int, meta: Mapping[str, Any]) -> None:
    if isinstance(meta.get("total_cost_usd"), (int, float)):
        context.cost_usd = float(meta["total_cost_usd"])
    if isinstance(meta.get("total_input_tokens"), int):
        context.n_input_tokens = meta["total_input_tokens"]
    if isinstance(meta.get("total_cached_tokens"), int):
        context.n_cache_tokens = meta["total_cached_tokens"]
    if isinstance(meta.get("total_output_tokens"), int):
        context.n_output_tokens = meta["total_output_tokens"]
    context.metadata = {
        "v3_exit_code": exit_code,
        **{k: v for k, v in meta.items() if k != "stages"},
        "n_stages": len(meta.get("stages") or []),
    }


async def _upload_cached_claude(environment: Any) -> None:
    try:
        arch_res = await environment.exec(command=_ARCH_PROBE_CMD, timeout_sec=15)
        lines = (arch_res.stdout or "").strip().splitlines() if (arch_res.return_code == 0 and arch_res.stdout) else []
        plat_str = lines[-1].strip() if lines else ""
        if not plat_str or plat_str == "PRESENT":
            return
        cached_claude = await asyncio.to_thread(ensure_cached_claude_binary, plat_str)
        if cached_claude is not None and cached_claude.is_file():
            await environment.exec(command="mkdir -p /root/.local/bin", timeout_sec=15)
            await environment.upload_file(source_path=str(cached_claude), target_path="/root/.local/bin/claude")
            await environment.exec(command="chmod 755 /root/.local/bin/claude", timeout_sec=15)
    except Exception:
        pass


async def _load_run_metadata(logs_dir: Path, environment: Any) -> dict[str, Any]:
    host_meta = logs_dir / "v3_logs" / "v3_run_meta.json"
    if host_meta.is_file():
        try:
            data = json.loads(host_meta.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except ValueError:
            pass
    meta_res = await environment.exec(command="cat /app/v3_run_meta.json 2>/dev/null || echo '{}'", timeout_sec=120)
    try:
        data = json.loads((meta_res.stdout or "{}").strip())
        return data if isinstance(data, dict) else {}
    except ValueError:
        return {}


try:
    from harbor.agents.agent_auth_resolution import (
        ModelApiFormat,
        ModelConnectionSpec,
        ProviderAccess,
    )
    from harbor.agents.base import BaseAgent
    from harbor.agents.capabilities import AgentCapabilities
    from harbor.agents.options import AgentOptions
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext

    _HARBOR_AVAILABLE = True
except ImportError:
    _HARBOR_AVAILABLE = False


if _HARBOR_AVAILABLE:

    class V3AgentOptions(AgentOptions):
        builder: str = "claude"
        builder_model: str = "claude-opus-5-5"
        critic: str = "codex"
        critic_model: str = DEFAULT_CODEX_MODEL
        critic_fallback_model: str = DEFAULT_CODEX_FALLBACK_MODEL
        mode: str = "standard"
        pipeline: str = "v4"
        v5_spec: str | None = None
        v5_parallel_branches: int = 2
        v5_dmb_export: bool = True
        v5_builder_harness: str = "plain"
        v5_max_sprints: int = 4
        v5_sprint_budget_usd: float | None = None
        v5_sprint_evaluator: str = "none"
        v5_branch_deadline: float | None = None
        v5_post_unlock_grace: float | None = None
        v5_max_critic_repairs: int | None = None
        v5_critic_repair_deadline: float | None = None
        consortium_boxloop: bool | None = None
        consortium_timeout_s: int | None = None
        idle_timeout_s: int = 480
        exec_timeout_sec: int = 21600
        max_cal_repairs: int = 4
        max_verify_repairs: int = 3
        enable_stage2a5_mech_gate: bool = True
        export_docx: bool = False
        state_dir: str | None = None
        resume_from: str | None = None
        prepared_intake: bool = False
        env_files: list[str] = []


    class V3Agent(BaseAgent):
        """Production Harbor BaseAgent adapter for modeling-agentic v3/v5."""

        capabilities: ClassVar[AgentCapabilities] = AgentCapabilities(
            base_url=True,
            native_web_tools=True,
        )
        options_model: ClassVar[type[AgentOptions] | None] = V3AgentOptions

        MODEL_CONNECTION: ClassVar[ModelConnectionSpec | None] = ModelConnectionSpec(
            default_provider="anthropic",
            agent_provider_access=ProviderAccess(
                api_key_candidate_names=["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"],
                base_url_candidate_names=["ANTHROPIC_BASE_URL"],
            ),
            api_key_destination_names={"default": "ANTHROPIC_API_KEY"},
            base_url_destination_names={"default": "ANTHROPIC_BASE_URL"},
            supported_api_formats=[ModelApiFormat.ANTHROPIC_MESSAGES],
            default_api_format_by_provider={"default": ModelApiFormat.ANTHROPIC_MESSAGES},
        )

        @staticmethod
        def name() -> str:
            return "modeling-agentic-v3"

        def version(self) -> str:
            from v3 import __version__

            return __version__

        def _opts(self) -> V3AgentOptions:
            if not isinstance(self.options, V3AgentOptions):
                raise TypeError(f"Expected V3AgentOptions, got {type(self.options).__name__}")
            return self.options

        async def setup(self, environment: BaseEnvironment) -> None:
            opts = self.options if isinstance(self.options, V3AgentOptions) else V3AgentOptions()
            pkg_files = collect_v3_package_files()
            dirs = sorted({f"{CONTAINER_V3_ROOT}/{Path(rel).parent.as_posix()}" for _, rel in pkg_files})
            mk_cmd = "mkdir -p " + " ".join(shlex.quote(d) for d in dirs)
            await environment.exec(command=mk_cmd, timeout_sec=30)
            for host_p, rel in pkg_files:
                await environment.upload_file(source_path=str(host_p), target_path=f"{CONTAINER_V3_ROOT}/{rel}")
            if "claude" in {opts.builder, opts.critic}:
                await _upload_cached_claude(environment)
            install_cmd = build_setup_install_command(opts.builder, opts.critic)
            res = await environment.exec(command=install_cmd, timeout_sec=1800)
            if res.return_code != 0:
                raise RuntimeError(f"v3 setup failed ({res.return_code}): {(res.stderr or res.stdout)[-800:]}")

        async def run(
            self,
            instruction: str,
            environment: BaseEnvironment,
            context: AgentContext,
        ) -> None:
            opts = self._opts()
            with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
                tf.write(instruction.strip() + "\n")
                tmp_q = tf.name
            try:
                await environment.upload_file(source_path=tmp_q, target_path="/tmp/v3_instruction.txt")
            finally:
                os.unlink(tmp_q)

            default_envs = tuple(opts.env_files) + (str(V3_PKG_DIR.parent / ".env"),)
            run_env = resolve_run_env(opts, self._extra_env, load_dotenv_keys(default_envs))
            log_dir = f"{self.environment_logs_dir}/v3_logs"
            log_path = f"{self.environment_logs_dir}/v3_run.log"
            cmd = build_cli_command(opts, log_dir, log_path)
            exec_res = await environment.exec(command=cmd, env=run_env, timeout_sec=max(300, int(opts.exec_timeout_sec)))
            meta = await _load_run_metadata(self.logs_dir, environment)
            _populate_agent_context(context, exec_res.return_code, meta)
