"""Export the FastAPI OpenAPI schema for the frontend contract test.
Usage: python scripts/export_openapi.py   ->  frontend/contract/openapi.json
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))
import api  # noqa: E402

out = ROOT / "frontend" / "contract" / "openapi.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(api.app.openapi(), indent=1), encoding="utf-8")
print(f"wrote {out} ({len(api.app.openapi()['paths'])} paths)")
