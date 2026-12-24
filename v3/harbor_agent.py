"""Harbor benchmark agent adapter for production modeling-agentic v3/v5.

Uploads the entire `v3/` package cleanly into `/opt/modeling-agentic-v3/v3/`, registers it on
Python's site-packages path so models can `import v3.lib.{acquire,calib,cea,plots,compute}`,
and executes `python3 -m v3.cli` inside the task container.

Requires `harbor` only when instantiating `V3Agent` (pure helpers remain importable without `harbor`).
"""
from __future__ import annotations

import asyncio, fcntl, hashlib, json, os, re, shlex, tempfile, urllib.request
from pathlib import Path
from typing import Any, ClassVar, Mapping

from v3.adapters.codex_cli import DEFAULT_CODEX_FALLBACK_MODEL, DEFAULT_CODEX_MODEL
from v3.lib.dmb_format import format_validated_v5_harbor_flag

V3_PKG_DIR = Path(__file__).resolve().parent
CONTAINER_V3_ROOT = "/opt/modeling-agentic-v3"
CLAUDE_RELEASES_BASE_URL = "https://downloads.claude.ai/claude-code-releases"
_ENV_KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_BASE_URL", "OPENAI_BASE_URL")


def _sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _read_url(url, timeout_s):
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8", errors="replace").strip()


def _fetch_claude_manifest_info(base_url, plat, timeout_s):
    version = _read_url(f"{base_url}/latest", timeout_s)
    if not re.match(r"^[0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9._-]+)?$", version):
        return None
    manifest = json.loads(_read_url(f"{base_url}/{version}/manifest.json", timeout_s))
    if not isinstance(manifest, dict) or not isinstance(plat_info := (manifest.get("platforms") or {}).get(plat), dict):
        return None
    if not re.match(r"^[a-f0-9]{64}$", expected_sha := str(plat_info.get("checksum") or "").strip().lower()):
        return None
    return version, expected_sha, Path(str(plat_info.get("binary") or "claude").strip()).name or "claude"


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
    if not re.match(r"^[a-z0-9][a-z0-9_-]{2,31}$", plat := str(platform or "").strip()):
        return None
    root = Path(
        cache_dir
        or os.environ.get("V3_CLAUDE_BIN_CACHE_DIR")
        or (Path.home() / ".cache" / "modeling-agentic-v3" / "claude_bins")
    )
    try:
        root.mkdir(parents=True, exist_ok=True)
        with (root / f".claude_{plat}.lock").open("a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            if info := _fetch_claude_manifest_info(base_url, plat, timeout_s):
                version, expected_sha, bin_name = info
                target = root / f"claude-{version}-{plat}"
                if target.is_file() and not target.is_symlink() and _sha256_file(target) == expected_sha:
                    return target
                tmp_p = target.with_name(f".{target.name}.tmp.{os.getpid()}")
                try:
                    with (
                        urllib.request.urlopen(f"{base_url}/{version}/{plat}/{bin_name}", timeout=download_timeout_s) as r_bin,
                        tmp_p.open("wb") as out_f,
                    ):
                        while blk := r_bin.read(1024 * 1024):
                            out_f.write(blk)
                    if _sha256_file(tmp_p) == expected_sha:
                        os.chmod(tmp_p, 0o755)
                        os.replace(tmp_p, target)
                        return target
                finally:
                    tmp_p.unlink(missing_ok=True)
    except Exception:
        pass
    cands = [p for p in root.glob(f"claude-*-{plat}") if p.is_file() and not p.is_symlink() and p.stat().st_size > 0]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def collect_v3_package_files(pkg_dir: Path = V3_PKG_DIR) -> list[tuple[Path, str]]:
    """Return `(host_path, container_rel_path)` for every tracked `.py` file under `v3/`."""
    return [
        (p, p.relative_to(pkg_dir.parent).as_posix())
        for p in sorted(pkg_dir.rglob("*.py"))
        if p.is_file() and not p.is_symlink() and "__pycache__" not in p.parts
    ]


def load_dotenv_keys(paths: tuple[str, ...]) -> dict[str, str]:
    """Read API keys from optional dotenv paths without overriding explicit environment vars."""
    out = {}
    for raw_p in paths:
        if (fp := Path(raw_p)).is_file():
            for raw in fp.read_text(encoding="utf-8", errors="replace").splitlines():
                if "=" in (ln := raw.strip()) and not ln.startswith("#"):
                    k, v = ln.split("=", 1)
                    if (k := k.strip()) in _ENV_KEYS and (v := v.strip().strip('"').strip("'")):
                        out.setdefault(k, v)
    return out


def build_setup_install_command(builder: str, critic: str) -> str:
    """Build container setup command installing only required provider CLIs and registering v3."""
    needed = {str(builder or "").strip(), str(critic or "").strip()}
    tools = [
        (p, cmd)
        for p, cmd in (
            ("claude", "curl -fsSL https://downloads.claude.ai/claude-code-releases/bootstrap.sh | bash -s -- latest"),
            ("codex", "npm install -g @openai/codex@latest --no-audit --no-fund"),
        )
        if p in needed
    ]
    checks = [
        f'python3 -c "import site, pathlib; '
        f"[pathlib.Path(d, 'modeling_agentic_v3.pth').write_text('{CONTAINER_V3_ROOT}\\n') "
        'for d in site.getsitepackages() if pathlib.Path(d).is_dir()]"',
        'python3 -c "import v3.lib.acquire, v3.lib.calib, v3.lib.cea, v3.lib.ensemble, v3.lib.plots, v3.verifier; print(\'v3 OK\')"',
        *(f"{p} --version" for p, _ in tools),
    ]
    return " ".join([
        "set -euo pipefail;", 'export PATH="$HOME/.local/bin:/usr/local/bin:$PATH";',
        *(f"if ! command -v {p} >/dev/null 2>&1; then {cmd}; fi;" for p, cmd in tools),
        " && ".join(checks),
    ])


def resolve_run_env(
    opts: Any,
    extra_env: Mapping[str, str],
    env_keys: Mapping[str, str],
) -> dict[str, str]:
    """Assemble container runtime env and verify API keys required by builder/critic providers."""
    run_env = {
        "IS_SANDBOX": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": CONTAINER_V3_ROOT,
        **dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"), "2"),
        **{k: v for k in _ENV_KEYS if (v := (extra_env.get(k) or os.environ.get(k) or env_keys.get(k)))},
    }
    needed = {opts.builder, opts.critic}
    if missing := list(dict.fromkeys(
        k for p, k in (("claude", "ANTHROPIC_API_KEY"), ("codex", "OPENAI_API_KEY"), ("openai_api", "OPENAI_API_KEY"))
        if p in needed and not run_env.get(k)
    )):
        raise RuntimeError(f"V3Agent missing required API key(s) for {sorted(needed)}: {', '.join(missing)}")
    return run_env


_V5_OPT_FLAGS = (
    ("str", ("v5_spec", "v5_builder_harness", "v5_sprint_evaluator")),
    ("int", ("v5_max_sprints", "v5_max_critic_repairs")),
    ("float", ("v5_sprint_budget_usd", "v5_branch_deadline", "v5_post_unlock_grace", "v5_critic_repair_deadline")),
)


def build_cli_command(opts: Any, log_dir: str, log_path: str) -> str:
    """Build the container shell command invoking `python3 -m v3.cli` for v4 or v5 pipelines."""
    is_v5 = str(getattr(opts, "pipeline", "v4") or "v4").strip() == "v5"
    pairs = [
        ("--instruction-file", "/tmp/v3_instruction.txt"), ("--app-dir", "/app"),
        ("--builder", opts.builder), ("--builder-model", opts.builder_model),
        ("--critic", opts.critic), ("--critic-model", opts.critic_model),
        ("--mode", opts.mode), ("--max-verify-repairs", int(opts.max_verify_repairs)),
        ("--log-dir", log_dir), ("--critic-fallback-model", opts.critic_fallback_model or ""),
        ("--idle-timeout", int(opts.idle_timeout_s)), ("--max-cal-repairs", int(opts.max_cal_repairs)),
        ("--run-deadline", max(300, int(opts.exec_timeout_sec) - 600)),
        *(
            [("--pipeline", "v5"), ("--v5-parallel-branches", int(getattr(opts, "v5_parallel_branches", 2)))]
            if is_v5 else ([("--resume-from", opts.resume_from)] if opts.resume_from else [])
        ),
        *([("--state-dir", opts.state_dir)] if opts.state_dir else []),
    ]
    flags = [
        *(f"{f} {shlex.quote(str(v))}" for f, v in pairs),
        *(
            (
                f"--{a.replace('_', '-')} {fmt}"
                for k, attrs in _V5_OPT_FLAGS
                for a in attrs
                if (fmt := format_validated_v5_harbor_flag(a, k, getattr(opts, a, None), shlex.quote)) is not None
            )
            if is_v5 else ()
        ),
        *(
            f
            for f, cond in (
                *(
                    (("--v5-dmb-export", bool(getattr(opts, "v5_dmb_export", True))),)
                    if is_v5 else (
                        ("--consortium-boxloop", opts.consortium_boxloop is True),
                        ("--no-consortium-boxloop", opts.consortium_boxloop is False),
                        ("--disable-stage2a5-mech-gate", not opts.enable_stage2a5_mech_gate),
                        ("--export-docx", opts.export_docx),
                    )
                ),
                ("--prepared-intake", opts.prepared_intake),
            )
            if cond
        ),
    ]
    return (
        f"mkdir -p {shlex.quote(log_dir)} /app/data_collected /app/model /app/output && "
        f"python3 -m v3.cli {' '.join(flags)} > {shlex.quote(log_path)} 2>&1"
    )


def _parse_json_dict(raw):
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except ValueError:
        return None


async def _load_run_metadata(logs_dir, environment):
    if (host_meta := logs_dir / "v3_logs" / "v3_run_meta.json").is_file():
        if (parsed := _parse_json_dict(host_meta.read_text(encoding="utf-8"))) is not None:
            return parsed
    meta_res = await environment.exec(command="cat /app/v3_run_meta.json 2>/dev/null || echo '{}'", timeout_sec=120)
    return _parse_json_dict((meta_res.stdout or "{}").strip()) or {}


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

        async def setup(self, environment: BaseEnvironment) -> None:
            opts = self.options if isinstance(self.options, V3AgentOptions) else V3AgentOptions()
            pkg_files = collect_v3_package_files()
            dirs = sorted({f"{CONTAINER_V3_ROOT}/{Path(rel).parent.as_posix()}" for _, rel in pkg_files})
            await environment.exec(command="mkdir -p " + " ".join(shlex.quote(d) for d in dirs), timeout_sec=30)
            for host_p, rel in pkg_files:
                await environment.upload_file(source_path=str(host_p), target_path=f"{CONTAINER_V3_ROOT}/{rel}")
            if "claude" in {opts.builder, opts.critic}:
                probe_cmd = (
                    'export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"; '
                    'a=$(uname -m); case "$a" in x86_64|amd64) a=x64;; aarch64|arm64) a=arm64;; esac; '
                    'musl=""; if [ -f /lib/libc.musl-x86_64.so.1 ] || [ -f /lib/libc.musl-aarch64.so.1 ]; then musl="-musl"; fi; '
                    'if command -v claude >/dev/null 2>&1; then echo "PRESENT"; else echo "linux-${a}${musl}"; fi'
                )
                try:
                    arch_res = await environment.exec(command=probe_cmd, timeout_sec=15)
                    if (
                        arch_res.return_code == 0
                        and (out := (arch_res.stdout or "").strip())
                        and (plat_str := out.splitlines()[-1].strip()) != "PRESENT"
                    ):
                        cached_claude = await asyncio.to_thread(ensure_cached_claude_binary, plat_str)
                        if cached_claude and cached_claude.is_file():
                            await environment.exec(command="mkdir -p /root/.local/bin", timeout_sec=15)
                            await environment.upload_file(source_path=str(cached_claude), target_path="/root/.local/bin/claude")
                            await environment.exec(command="chmod 755 /root/.local/bin/claude", timeout_sec=15)
                except Exception:
                    pass
            res = await environment.exec(command=build_setup_install_command(opts.builder, opts.critic), timeout_sec=1800)
            if res.return_code != 0:
                raise RuntimeError(f"v3 setup failed ({res.return_code}): {(res.stderr or res.stdout)[-800:]}")

        async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
            if not isinstance(opts := self.options, V3AgentOptions):
                raise TypeError(f"Expected V3AgentOptions, got {type(opts).__name__}")
            with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
                tf.write(instruction.strip() + "\n")
                tmp_q = tf.name
            try:
                await environment.upload_file(source_path=tmp_q, target_path="/tmp/v3_instruction.txt")
            finally:
                os.unlink(tmp_q)
            run_env = resolve_run_env(opts, self._extra_env, load_dotenv_keys((*opts.env_files, str(V3_PKG_DIR.parent / ".env"))))
            cmd = build_cli_command(opts, f"{self.environment_logs_dir}/v3_logs", f"{self.environment_logs_dir}/v3_run.log")
            exec_res = await environment.exec(command=cmd, env=run_env, timeout_sec=max(300, int(opts.exec_timeout_sec)))
            meta = await _load_run_metadata(self.logs_dir, environment)
            for m_key, attr in (
                ("total_cost_usd", "cost_usd"),
                ("total_input_tokens", "n_input_tokens"),
                ("total_cached_tokens", "n_cache_tokens"),
                ("total_output_tokens", "n_output_tokens"),
            ):
                if isinstance((val := meta.get(m_key)), (int, float) if attr == "cost_usd" else int):
                    setattr(context, attr, float(val) if attr == "cost_usd" else int(val))
            context.metadata = {
                "v3_exit_code": exec_res.return_code,
                **{k: v for k, v in meta.items() if k != "stages"},
                "n_stages": len(meta.get("stages") or []),
            }
