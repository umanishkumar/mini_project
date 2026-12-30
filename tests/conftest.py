"""Pytest configuration: keep tests offline and data-isolated unless explicitly overridden."""

import os
import pytest


@pytest.fixture(autouse=True)
def _no_live_groq_or_apify_in_tests(monkeypatch, tmp_path_factory):
    # Prevent accidental live Groq/Apify calls during unit tests.
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("APIFY_API_TOKEN", "")
    monkeypatch.setenv("PAUSED_FEATURES_ENABLED", "false")
    if not os.environ.get("BRANDPULSE_DATA_DIR"):
        monkeypatch.setenv("BRANDPULSE_DATA_DIR", str(tmp_path_factory.mktemp("bp_data")))
