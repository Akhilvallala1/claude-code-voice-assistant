from __future__ import annotations

import os

import pytest


def pytest_addoption(parser):
    parser.addoption("--run-models", action="store_true", help="run tests that need real sherpa-onnx models")
    parser.addoption("--run-live", action="store_true", help="run tests that call the real Claude Code")


def pytest_collection_modifyitems(config, items):
    run_models = config.getoption("--run-models") or os.environ.get("CCVA_RUN_MODELS") == "1"
    run_live = config.getoption("--run-live") or os.environ.get("CCVA_RUN_LIVE") == "1"
    for item in items:
        if "models" in item.keywords and not run_models:
            item.add_marker(pytest.mark.skip(reason="needs real models (use --run-models)"))
        if "live" in item.keywords and not run_live:
            item.add_marker(pytest.mark.skip(reason="calls real Claude (use --run-live)"))
