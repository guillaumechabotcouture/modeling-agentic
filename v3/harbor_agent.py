"""Harbor benchmark agent adapter for production modeling-agentic v3.

Uploads the entire `v3/` package cleanly into `/opt/modeling-agentic-v3/v3/`, registers it on
Python's site-packages path so models can `import v3.lib.{acquire,calib,cea,plots,compute}`,
and executes `python3 -m v3.cli` inside the task container.

Requires `harbor` only when instantiating `V3Agent` (pure helpers remain importable without `harbor`).
"""
from __future__ import annotations

import json
import os
import shlex
import tempfile
from pathlib import Path
from typing import Any, ClassVar

from v3.adapters.codex_cli import DEFAULT_CODEX_FALLBACK_MODEL, DEFAULT_CODEX_MODEL

V3_PKG_DIR = Path(__file__).resolve().parent
CONTAINER_V3_ROOT = "/opt/modeling-agentic-v3"


def collect_v3_package_files(pkg_dir: Path = V3_PKG_DIR) -> list[tuple[Path, str]]:
    """Return `(host_path, container_rel_path)` for every tracked `.py` file under `v3/`."""
    out: list[tuple[Path, str]] = []
    for p in sorted(pkg_dir.rglob("*.py")):
        if "__pycache__" in p.parts:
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
        builder_model: str = "claude-fable-5-2"
        critic: str = "codex"
        critic_model: str = DEFAULT_CODEX_MODEL
        critic_fallback_model: str = DEFAULT_CODEX_FALLBACK_MODEL
        mode: str = "standard"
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
        """Production Harbor BaseAgent adapter for modeling-agentic v3."""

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
            return "3.5.3"

        def _opts(self) -> V3AgentOptions:
            assert isinstance(self.options, V3AgentOptions)
            return self.options

        async def setup(self, environment: BaseEnvironment) -> None:
            pkg_files = collect_v3_package_files()
            dirs = sorted({f"{CONTAINER_V3_ROOT}/{Path(rel).parent.as_posix()}" for _, rel in pkg_files})
            mk_cmd = "mkdir -p " + " ".join(shlex.quote(d) for d in dirs)
            await environment.exec(command=mk_cmd, timeout_sec=30)

            for host_p, rel in pkg_files:
                await environment.upload_file(
                    source_path=str(host_p),
                    target_path=f"{CONTAINER_V3_ROOT}/{rel}",
                )

            install_cmd = (
                "set -euo pipefail; "
                'export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"; '
                "if ! command -v claude >/dev/null 2>&1; then "
                "  curl -fsSL https://downloads.claude.ai/claude-code-releases/bootstrap.sh | bash -s -- latest; "
                "fi; "
                "if ! command -v codex >/dev/null 2>&1; then "
                "  npm install -g @openai/codex@latest --no-audit --no-fund; "
                "fi; "
                f"python3 -c \"import site, pathlib; [pathlib.Path(d, 'modeling_agentic_v3.pth').write_text('{CONTAINER_V3_ROOT}\\n') for d in site.getsitepackages() if pathlib.Path(d).is_dir()]\" && "
                "python3 -c \"import v3.lib.acquire, v3.lib.calib, v3.lib.cea, v3.lib.ensemble, v3.lib.plots, v3.verifier; print('v3 OK')\" && "
                "claude --version && codex --version"
            )
            res = await environment.exec(command=install_cmd, timeout_sec=600)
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
            env_keys = load_dotenv_keys(default_envs)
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
                v = self._extra_env.get(k) or os.environ.get(k) or env_keys.get(k)
                if v:
                    run_env[k] = v
            needed_providers = {opts.builder, opts.critic}
            missing_keys: list[str] = []
            if "claude" in needed_providers and not run_env.get("ANTHROPIC_API_KEY"):
                missing_keys.append("ANTHROPIC_API_KEY")
            if "codex" in needed_providers and not run_env.get("OPENAI_API_KEY"):
                missing_keys.append("OPENAI_API_KEY")
            if missing_keys:
                raise RuntimeError(f"V3Agent missing required API key(s) for {sorted(needed_providers)}: {', '.join(missing_keys)}")

            log_dir = f"{self.environment_logs_dir}/v3_logs"
            log_path = f"{self.environment_logs_dir}/v3_run.log"
            extra_flags = ""
            if opts.consortium_boxloop is True:
                extra_flags += " --consortium-boxloop"
            elif opts.consortium_boxloop is False:
                extra_flags += " --no-consortium-boxloop"
            # Note: consortium_timeout_s is retained as a deprecated no-op option so legacy configs parse cleanly
            # without imposing artificial per-stage wall-clock kills (only idle_timeout_s + outer run_deadline apply).
            # P2-2 Fix: Always pass --critic-fallback-model (even when empty "") so fallback can be explicitly disabled
            extra_flags += f" --critic-fallback-model {shlex.quote(opts.critic_fallback_model or '')}"
            extra_flags += f" --idle-timeout {int(opts.idle_timeout_s)}"
            extra_flags += f" --max-cal-repairs {int(opts.max_cal_repairs)}"
            run_deadline_s = max(300, int(opts.exec_timeout_sec) - 600)
            extra_flags += f" --run-deadline {run_deadline_s}"
            if not opts.enable_stage2a5_mech_gate:
                extra_flags += " --disable-stage2a5-mech-gate"
            if opts.export_docx:
                extra_flags += " --export-docx"
            if opts.state_dir:
                extra_flags += f" --state-dir {shlex.quote(opts.state_dir)}"
            if opts.resume_from:
                extra_flags += f" --resume-from {shlex.quote(opts.resume_from)}"
            if opts.prepared_intake:
                extra_flags += " --prepared-intake"

            cmd = (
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
            exec_res = await environment.exec(command=cmd, env=run_env, timeout_sec=max(300, int(opts.exec_timeout_sec)))

            meta: dict[str, Any] = {}
            host_meta = self.logs_dir / "v3_logs" / "v3_run_meta.json"
            if host_meta.is_file():
                try:
                    meta = json.loads(host_meta.read_text(encoding="utf-8"))
                except ValueError:
                    meta = {}
            if not meta:
                meta_res = await environment.exec(
                    command="cat /app/v3_run_meta.json 2>/dev/null || echo '{}'",
                    timeout_sec=120,
                )
                try:
                    meta = json.loads((meta_res.stdout or "{}").strip())
                except ValueError:
                    meta = {}

            if isinstance(meta.get("total_cost_usd"), (int, float)):
                context.cost_usd = float(meta["total_cost_usd"])
            if isinstance(meta.get("total_input_tokens"), int):
                context.n_input_tokens = meta["total_input_tokens"]
            if isinstance(meta.get("total_cached_tokens"), int):
                context.n_cache_tokens = meta["total_cached_tokens"]
            if isinstance(meta.get("total_output_tokens"), int):
                context.n_output_tokens = meta["total_output_tokens"]
            context.metadata = {
                "v3_exit_code": exec_res.return_code,
                **{k: v for k, v in meta.items() if k != "stages"},
                "n_stages": len(meta.get("stages") or []),
            }
