"""Global test fixtures: isolate all runtime data writes into a temp directory."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session", autouse=True)
def isolate_brandpulse_data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    data_dir = tmp_path_factory.mktemp("brandpulse_runtime_data")
    os.environ["BRANDPULSE_DATA_DIR"] = str(data_dir)
    return data_dir
