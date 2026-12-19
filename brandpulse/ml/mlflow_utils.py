"""Safe MLflow helper that logs to /brandpulse/creative-director without ever crashing."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger("brandpulse.ml.mlflow")

MLFLOW_EXPERIMENT = "/brandpulse/creative-director"
DEFAULT_MLFLOW_DB = Path(__file__).resolve().parent.parent.parent / "mlflow.db"


def log_mlflow_run(
    run_name: str,
    params: dict[str, Any] | None = None,
    metrics: dict[str, float] | None = None,
    artifacts: list[str] | None = None,
) -> bool:
    """Log params, metrics, and artifacts to MLflow experiment /brandpulse/creative-director."""
    try:
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow

        if not os.environ.get("MLFLOW_TRACKING_URI"):
            mlflow.set_tracking_uri(f"sqlite:///{DEFAULT_MLFLOW_DB.as_posix()}")

        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        with mlflow.start_run(run_name=run_name):
            for k, v in (params or {}).items():
                mlflow.log_param(k, v)
            for k, v in (metrics or {}).items():
                mlflow.log_metric(k, float(v))
            for path in (artifacts or []):
                if path and Path(path).exists():
                    mlflow.log_artifact(str(path))
        return True
    except Exception as exc:
        logger.warning("MLflow logging skipped (safe fallback): %s", exc)
        return False
