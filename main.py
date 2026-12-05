#!/usr/bin/env python3
"""Main CLI entrypoint for modeling-agentic v3.

Delegates directly to `v3.cli:main` (interactive scientist + pure-Python exoskeleton +
deterministic exit verifier + cross-family audit + Deep Research Mode structural ensembles).
Historical `v2` waterfall code is preserved on the `v2` branch / `v2-final` git tag.
"""
from __future__ import annotations

import sys


def _self_test() -> int:
    import v3.cli
    import v3.harbor_agent
    import v3.lib.acquire
    import v3.lib.calib
    import v3.lib.cea
    import v3.lib.compute
    import v3.lib.ensemble
    import v3.lib.plots
    import v3.orchestrator
    import v3.publish
    import v3.verifier

    assert callable(v3.cli.main)
    assert callable(v3.verifier.verify_workspace)
    assert callable(v3.lib.ensemble.bayesian_stacking_weights)
    print("main.py: v3 entrypoint self-test PASS")
    return 0


def main() -> int:
    if "--self-test" in sys.argv:
        return _self_test()
    from v3.cli import main as v3_main

    return v3_main()


if __name__ == "__main__":
    raise SystemExit(main())
