#!/usr/bin/env python3
"""Regression tests: scripts/smoke_v3.py loads the full `.env` before reading CLI defaults.

Previously the live-micro smoke used `harbor_agent.load_dotenv_keys`, which keeps only four API-key
names, so `ANTHROPIC_AUTH_TOKEN` (the documented setting for gateways) and `V3_*` model overrides in
`.env` were silently ignored, and argparse read `V3_*` defaults before `.env` was loaded at all.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_smoke_module():
    spec = importlib.util.spec_from_file_location("smoke_v3_under_test", str(REPO_ROOT / "scripts" / "smoke_v3.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_smoke_main_loads_full_dotenv_before_cli_defaults() -> None:
    smoke = _load_smoke_module()
    with tempfile.TemporaryDirectory() as td:
        fake_repo = Path(td) / "repo"
        fake_repo.mkdir()
        env_p = fake_repo / ".env"
        env_p.write_text(
            "ANTHROPIC_AUTH_TOKEN=tok-from-dotenv\n"
            "ANTHROPIC_BASE_URL=https://gateway.example.test/anthropic\n"
            "V3_BUILDER_MODEL=builder-from-dotenv\n"
            "V3_CRITIC_MODEL=critic-from-dotenv\n"
            "V3_CRITIC_FALLBACK_MODEL=fallback-from-dotenv\n",
            encoding="utf-8",
        )
        seen: dict[str, object] = {}

        def fake_live_micro(**kwargs: object) -> int:
            seen["kwargs"] = kwargs
            seen["env"] = {k: os.environ.get(k) for k in ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL")}
            return 0

        # Isolated environment: an already-exported variable must win over .env.
        isolated_env = {"PATH": os.environ.get("PATH", ""), "V3_CRITIC_MODEL": "critic-from-shell"}
        with mock.patch.dict(os.environ, isolated_env, clear=True), \
                mock.patch.object(smoke, "REPO_ROOT", fake_repo), \
                mock.patch.object(sys, "argv", ["smoke_v3.py", "--mode", "live-micro"]), \
                mock.patch.object(smoke, "run_live_micro_smoke", side_effect=fake_live_micro):
            rc = smoke.main()

    assert rc == 0
    kwargs = seen["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["builder_model"] == "builder-from-dotenv", kwargs
    assert kwargs["critic_fallback_model"] == "fallback-from-dotenv", kwargs
    assert kwargs["critic_model"] == "critic-from-shell", "shell-exported variables must not be overwritten"
    assert seen["env"] == {
        "ANTHROPIC_AUTH_TOKEN": "tok-from-dotenv",
        "ANTHROPIC_BASE_URL": "https://gateway.example.test/anthropic",
    }, seen["env"]


def test_live_micro_loads_auth_token_from_dotenv() -> None:
    """run_live_micro_smoke itself must load ANTHROPIC_AUTH_TOKEN (not only the 4 Harbor API-key names)."""
    smoke = _load_smoke_module()
    with tempfile.TemporaryDirectory() as td:
        fake_repo = Path(td) / "repo"
        fake_repo.mkdir()
        (fake_repo / ".env").write_text(
            "ANTHROPIC_AUTH_TOKEN=tok-from-dotenv\nANTHROPIC_BASE_URL=https://gateway.example.test/anthropic\n",
            encoding="utf-8",
        )
        with mock.patch.dict(os.environ, {"PATH": os.environ.get("PATH", "")}, clear=True), \
                mock.patch.object(smoke, "REPO_ROOT", fake_repo), \
                mock.patch.object(smoke.shutil, "which", return_value=None):
            # Stops at the CLI-binary check (rc=2), after .env loading and before any live call.
            rc = smoke.run_live_micro_smoke(
                work_dir=Path(td) / "work", consortium=False, keep_workdir=False, run_deadline_s=60
            )
            auth = os.environ.get("ANTHROPIC_AUTH_TOKEN")
            base = os.environ.get("ANTHROPIC_BASE_URL")
    assert rc == 2
    assert auth == "tok-from-dotenv", auth
    assert base == "https://gateway.example.test/anthropic", base


def run_self_tests() -> None:
    tests = [test_smoke_main_loads_full_dotenv_before_cli_defaults, test_live_micro_loads_auth_token_from_dotenv]
    for fn in tests:
        fn()
    print(f"test_v44_smoke_dotenv: {len(tests)}/{len(tests)} PASS")


if __name__ == "__main__":
    run_self_tests()
