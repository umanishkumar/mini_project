"""Unified storage layer: MongoDB (when MONGODB_URI is reachable) with thread-safe JSON fallback.

Collections:
  users, brand_profiles, raw_posts, processed_posts, snapshots,
  comments, competitors, feedback, ideas, scripts
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("brandpulse.storage")

COLLECTIONS: tuple[str, ...] = (
    "users",
    "brand_profiles",
    "raw_posts",
    "processed_posts",
    "snapshots",
    "comments",
    "competitors",
    "feedback",
    "ideas",
    "scripts",
)

DEFAULT_DATA_DIR = Path(
    os.environ.get("BRANDPULSE_DATA_DIR")
    or (Path(__file__).resolve().parent.parent / "data")
)


class BrandPulseStore:
    """Repository supporting MongoDB with automatic, thread-safe JSON file fallback."""

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        mongodb_uri: Optional[str] = None,
        db_name: Optional[str] = None,
    ) -> None:
        self._explicit_data_dir = Path(data_dir) if data_dir is not None else None
        self.data_dir = self._explicit_data_dir or Path(
            os.environ.get("BRANDPULSE_DATA_DIR") or DEFAULT_DATA_DIR
        )
        self.mongodb_uri = (
            mongodb_uri
            if mongodb_uri is not None
            else os.environ.get("MONGODB_URI", "").strip()
        )
        self.db_name = db_name or os.environ.get("MONGODB_DB_NAME", "brandpulse")
        self._lock = threading.Lock()
        self._mongo_db = None
        self._backend = "json"
        self._init_backend()

    def _init_backend(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        if not self.mongodb_uri:
            self._backend = "json"
            return
        try:
            from pymongo import MongoClient

            client = MongoClient(self.mongodb_uri, serverSelectionTimeoutMS=2000)
            client.admin.command("ping")
            self._mongo_db = client[self.db_name]
            self._backend = "mongodb"
            logger.info("Connected to MongoDB database '%s'.", self.db_name)
        except Exception as exc:
            logger.warning("MongoDB unavailable (%s); using JSON fallback at %s.", exc, self.data_dir)
            self._mongo_db = None
            self._backend = "json"

    @property
    def backend_name(self) -> str:
        return self._backend

    def _json_path(self, collection: str) -> Path:
        if collection not in COLLECTIONS:
            raise ValueError(f"Unknown collection '{collection}'.")
        base_dir = self._explicit_data_dir or (
            Path(os.environ["BRANDPULSE_DATA_DIR"])
            if os.environ.get("BRANDPULSE_DATA_DIR")
            else self.data_dir
        )
        base_dir.mkdir(parents=True, exist_ok=True)
        return base_dir / f"{collection}.json"

    def _read_json(self, collection: str) -> list[dict[str, Any]]:
        path = self._json_path(collection)
        if not path.exists():
            return []
        try:
            raw = path.read_text(encoding="utf-8")
            data = json.loads(raw) if raw.strip() else []
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _write_json(self, collection: str, rows: list[dict[str, Any]]) -> None:
        path = self._json_path(collection)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _matches(doc: dict[str, Any], query: Optional[dict[str, Any]]) -> bool:
        if not query:
            return True
        for k, v in query.items():
            if doc.get(k) != v:
                return False
        return True

    def find(
        self,
        collection: str,
        query: Optional[dict[str, Any]] = None,
        limit: int = 0,
    ) -> list[dict[str, Any]]:
        if self._backend == "mongodb" and self._mongo_db is not None:
            try:
                cursor = self._mongo_db[collection].find(query or {}, {"_id": 0})
                if limit > 0:
                    cursor = cursor.limit(limit)
                return list(cursor)
            except Exception as exc:
                logger.warning("MongoDB find failed (%s); falling back to JSON.", exc)

        with self._lock:
            rows = [dict(r) for r in self._read_json(collection) if self._matches(r, query)]
        return rows[:limit] if limit > 0 else rows

    def find_one(
        self,
        collection: str,
        query: dict[str, Any],
    ) -> Optional[dict[str, Any]]:
        rows = self.find(collection, query=query, limit=1)
        return rows[0] if rows else None

    def insert_one(self, collection: str, doc: dict[str, Any]) -> dict[str, Any]:
        record = dict(doc)
        record.setdefault("created_at", datetime.now(timezone.utc).isoformat())

        if self._backend == "mongodb" and self._mongo_db is not None:
            try:
                self._mongo_db[collection].insert_one(dict(record))
                return record
            except Exception as exc:
                logger.warning("MongoDB insert_one failed (%s); falling back to JSON.", exc)

        with self._lock:
            rows = self._read_json(collection)
            rows.append(record)
            self._write_json(collection, rows)
        return record

    def upsert_one(
        self,
        collection: str,
        key_fields: dict[str, Any],
        doc: dict[str, Any],
    ) -> dict[str, Any]:
        record = dict(doc)
        record.update(key_fields)
        record["updated_at"] = datetime.now(timezone.utc).isoformat()

        if self._backend == "mongodb" and self._mongo_db is not None:
            try:
                self._mongo_db[collection].update_one(
                    key_fields,
                    {"$set": record},
                    upsert=True,
                )
                return record
            except Exception as exc:
                logger.warning("MongoDB upsert_one failed (%s); falling back to JSON.", exc)

        with self._lock:
            rows = self._read_json(collection)
            replaced = False
            for idx, existing in enumerate(rows):
                if self._matches(existing, key_fields):
                    merged = dict(existing)
                    merged.update(record)
                    rows[idx] = merged
                    replaced = True
                    break
            if not replaced:
                record.setdefault("created_at", datetime.now(timezone.utc).isoformat())
                rows.append(record)
            self._write_json(collection, rows)
        return record

    def count(self, collection: str, query: Optional[dict[str, Any]] = None) -> int:
        if self._backend == "mongodb" and self._mongo_db is not None:
            try:
                return int(self._mongo_db[collection].count_documents(query or {}))
            except Exception as exc:
                logger.warning("MongoDB count failed (%s); falling back to JSON.", exc)

        with self._lock:
            if not query:
                return len(self._read_json(collection))
            return sum(1 for r in self._read_json(collection) if self._matches(r, query))

    def get_data_status(self, brand_id: Optional[str] = None) -> dict[str, Any]:
        """Return collection row counts, newest/oldest post timestamps, and last refresh."""
        counts: dict[str, int] = {}
        for col in COLLECTIONS:
            q = {"brand_id": brand_id} if brand_id and col != "users" else None
            # For shared/global posts if brand_id has 0, still report brand-scoped count
            counts[col] = self.count(col, q)

        raw_query = {"brand_id": brand_id} if brand_id else None
        raw_posts = self.find("raw_posts", query=raw_query)
        processed_posts = self.find("processed_posts", query=raw_query)

        pub_dates = sorted(
            str(p.get("published_at") or p.get("timestamp") or "")
            for p in (processed_posts or raw_posts)
            if (p.get("published_at") or p.get("timestamp"))
        )
        coll_dates = sorted(
            str(p.get("collected_at") or p.get("created_at") or "")
            for p in (raw_posts or processed_posts)
            if (p.get("collected_at") or p.get("created_at"))
        )

        return {
            "backend": self._backend,
            "brand_id": brand_id,
            "collections": counts,
            "oldest_post": pub_dates[0] if pub_dates else None,
            "newest_post": pub_dates[-1] if pub_dates else None,
            "last_refresh": coll_dates[-1] if coll_dates else None,
            "raw_count": len(raw_posts),
            "processed_count": len(processed_posts),
        }


store = BrandPulseStore()
