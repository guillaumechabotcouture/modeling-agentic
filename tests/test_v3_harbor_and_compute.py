#!/usr/bin/env python3
"""Self-tests for v3/lib/compute.py and v3/harbor_agent.py helpers."""
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3 import harbor_agent
from v3.lib import compute


def test_parallel_map_local_and_dask_mock() -> None:
    """Verify local deterministic ordering and optional mock Dask burst dispatch."""
    res, info = compute.parallel_map(lambda x: x * x, [1, 2, 3, 4, 5], mode="local")
    assert res == [1, 4, 9, 16, 25]
    assert info["n_items"] == 5 and info["backend"].startswith("local_")

    class _FakeClient:
        def __init__(self) -> None:
            self.called = False

        def map(self, fn, items):
            self.called = True
            return [fn(x) for x in items]

        def gather(self, futs):
            return futs

    fc = _FakeClient()
    res2, info2 = compute.parallel_map(
        lambda x: x + 10, list(range(40)), mode="dask", dask_client=fc
    )
    assert fc.called is True
    assert info2["backend"] == "dask_client"
    assert res2 == [x + 10 for x in range(40)]


def test_harbor_package_discovery_and_dotenv_loader() -> None:
    files = harbor_agent.collect_v3_package_files()
    rels = {rel for _, rel in files}
    for req in (
        "v3/__init__.py",
        "v3/cli.py",
        "v3/orchestrator.py",
        "v3/verifier.py",
        "v3/publish.py",
        "v3/lib/calib.py",
        "v3/lib/cea.py",
        "v3/lib/acquire.py",
        "v3/lib/plots.py",
        "v3/lib/compute.py",
        "v3/adapters/claude_cli.py",
        "v3/adapters/codex_cli.py",
        "v3/prompts/templates.py",
    ):
        assert req in rels, f"Missing {req} from collected v3 package files"

    with tempfile.TemporaryDirectory() as td:
        ep = Path(td) / ".env"
        ep.write_text('ANTHROPIC_API_KEY="sk-test-1"\nOPENAI_API_KEY=sk-test-2\nIGNORED=foo\n', encoding="utf-8")
        keys = harbor_agent.load_dotenv_keys((str(ep),))
        assert keys == {"ANTHROPIC_API_KEY": "sk-test-1", "OPENAI_API_KEY": "sk-test-2"}


def test_zero_domain_literals_in_harbor_and_compute() -> None:
    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|lenacapavir|"
        r"nirsevimab|palivizumab|rsvpref|tak-?003|m72|nigeria|ethiopia|pakistan|brazil)\b",
        re.I,
    )
    for rel in ("v3/harbor_agent.py", "v3/lib/compute.py"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        m = forbidden.search(txt)
        assert m is None, f"Forbidden domain literal {m.group(0)!r} found in {rel}"


def run_self_tests() -> None:
    tests = [
        test_parallel_map_local_and_dask_mock,
        test_harbor_package_discovery_and_dotenv_loader,
        test_zero_domain_literals_in_harbor_and_compute,
    ]
    for fn in tests:
        fn()
    print(f"test_v3_harbor_and_compute: {len(tests)}/{len(tests)} PASS")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        run_self_tests()
    else:
        run_self_tests()
