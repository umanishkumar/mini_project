"""Tests for Part A: config-driven labels, batch LLM-consensus labeller,
budget pacing/resume, leakage gates, 'other' cap, unaudited labels, and promotion gate.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brandpulse"))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture()
def iso_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("BRANDPULSE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BRANDPULSE_GOLD_DIR", str(tmp_path / "gold"))
    monkeypatch.setenv("BRANDPULSE_AUDIT_DIR", str(tmp_path / "audit"))
    (tmp_path / "gold").mkdir()
    (tmp_path / "audit").mkdir()
    return tmp_path


def _make_batch_item(pid: str, cat: str, fmt: str, hk: str, conf: float, quote: str):
    return {
        "post_id": pid,
        "category": {"label": cat, "confidence": conf, "evidence_quote": quote, "explanation": "ok"},
        "format": {"label": fmt, "confidence": conf, "evidence_quote": quote, "explanation": "ok"},
        "hook": {"label": hk, "confidence": conf, "evidence_quote": quote, "explanation": "ok"},
    }


def test_labels_yaml_includes_proposed_splits():
    from labels_config import get_task_classes

    fmt_on = get_task_classes("format", include_splits=True)
    fmt_off = get_task_classes("format", include_splits=False)
    hk_on = get_task_classes("hook", include_splits=True)
    hk_off = get_task_classes("hook", include_splits=False)

    assert "showcase_promo" in fmt_on
    assert "showcase_promo" not in fmt_off
    assert "cta_promo" in hk_on
    assert "cta_promo" not in hk_off


def test_consensus_disagreement_and_fake_quote_drop_rows(iso_dir):
    from labelling import get_consensus_dropped_path, get_consensus_path, label_posts_consensus_batch

    posts = [
        {"post_id": "p1", "domain": "beauty_skincare", "data_origin": "real", "caption": "How to apply mineral sunscreen properly every morning"},
        {"post_id": "p2", "domain": "tech_gadgets", "data_origin": "real", "caption": "New drop! Grab the matte earbuds case today"},
        {"post_id": "p3", "domain": "food_beverage", "data_origin": "real", "caption": "Comment RECIPE for our full iced chai guide"},
        {"post_id": "p4", "domain": "fashion_apparel", "data_origin": "synthetic", "caption": "Fake synthetic caption"},
    ]

    def pass1(batch):
        return [
            _make_batch_item("p1", "educational", "tutorial", "how_to", 0.92, "apply mineral sunscreen"),
            # Disagrees on category, agrees on showcase_promo format
            _make_batch_item("p2", "promotional", "showcase_promo", "other", 0.90, "New drop! Grab"),
            # Fake quote NOT in caption
            _make_batch_item("p3", "promotional", "showcase_promo", "cta_promo", 0.95, "THIS QUOTE DOES NOT EXIST"),
        ], None

    def pass2(batch):
        return [
            _make_batch_item("p1", "educational", "tutorial", "how_to", 0.88, "apply mineral sunscreen"),
            # Category disagrees: entertainment vs promotional
            _make_batch_item("p2", "entertainment", "showcase_promo", "other", 0.91, "New drop! Grab"),
            _make_batch_item("p3", "promotional", "showcase_promo", "cta_promo", 0.90, "THIS QUOTE DOES NOT EXIST"),
        ], None

    res = label_posts_consensus_batch(posts, pass1_fn=pass1, pass2_fn=pass2)
    assert res["rows_kept"] == 5  # p1 (3) + p2 (format, hook)
    assert res["dropped_by_reason"]["disagreement"] == 1  # p2 category
    assert res["dropped_by_reason"]["fake_evidence_quote"] == 3  # p3 (3)
    assert res["dropped_by_reason"]["non_real_origin"] == 3  # p4 (3)
    assert get_consensus_path().exists()
    assert get_consensus_dropped_path().exists()

    kept_rows = [json.loads(l) for l in get_consensus_path().read_text(encoding="utf-8").splitlines() if l.strip()]
    assert all(r["label_source"] == "llm_consensus" for r in kept_rows)
    assert all(r["data_origin"] == "real" for r in kept_rows)


def test_groq_rate_limit_pacing_and_daily_resume(iso_dir, monkeypatch):
    import labelling

    monkeypatch.setenv("GROQ_RPM", "10")
    monkeypatch.setenv("GROQ_RPD", "2")
    monkeypatch.setenv("GROQ_TPM", "8000")
    monkeypatch.setenv("GROQ_TPD", "50000")
    labelling._GROQ_WINDOW_CALLS.clear()

    sleeps = []
    ok1, err1 = labelling.check_and_pace_groq_budget(100, sleep_fn=sleeps.append, today="2026-12-30")
    assert ok1 and err1 is None
    labelling._record_groq_usage(100, today="2026-12-30")

    ok2, err2 = labelling.check_and_pace_groq_budget(100, sleep_fn=sleeps.append, today="2026-12-30")
    assert ok2 and err2 is None
    labelling._record_groq_usage(100, today="2026-12-30")

    # 3rd call same day must stop cleanly
    ok3, err3 = labelling.check_and_pace_groq_budget(100, sleep_fn=sleeps.append, today="2026-12-30")
    assert not ok3
    assert err3 == "daily_rpd_exhausted"

    # Next UTC day resumes cleanly
    ok4, err4 = labelling.check_and_pace_groq_budget(100, sleep_fn=sleeps.append, today="2026-12-31")
    assert ok4 and err4 is None


def test_batch_labeller_429_backoff(iso_dir, monkeypatch):
    import labelling

    monkeypatch.setenv("GROQ_API_KEY", "fake-key")
    labelling._GROQ_WINDOW_CALLS.clear()

    attempts = {"n": 0}
    sleeps = []

    def fake_post(url, headers=None, json=None, timeout=30):
        attempts["n"] += 1
        resp = MagicMock()
        if attempts["n"] == 1:
            resp.ok = False
            resp.status_code = 429
            resp.headers = {"Retry-After": "1"}
            return resp
        resp.ok = True
        resp.status_code = 200
        resp.headers = {}
        resp.json.return_value = {
            "usage": {"total_tokens": 120},
            "choices": [{"message": {"content": '{"items": [{"post_id": "p1"}]}'}}],
        }
        return resp

    items, err = labelling._call_groq_batch(
        [{"post_id": "p1", "domain": "tech_gadgets", "caption": "Testing phone"}],
        pass_num=1,
        model="openai/gpt-oss-120b",
        http_post=fake_post,
        sleep_fn=sleeps.append,
        today="2026-12-30",
    )
    assert err is None
    assert attempts["n"] == 2
    assert sleeps == [1.0]
    assert len(items) == 1


def test_leakage_gate_aborts_on_gold_or_audit_overlap(iso_dir):
    import check_leakage

    gold_csv = iso_dir / "gold" / "real_posts.csv"
    gold_csv.write_text("id,caption,category,format\ng1,How to brew iced coffee at home,educational,tutorial\n", encoding="utf-8")

    audit_csv = iso_dir / "audit" / "audit_category.csv"
    audit_csv.write_text("id,domain,text,llm_label,human_label_1,human_label_2\na1,food_beverage,Honest review of ceramic matcha bowl,opinion_review,,\n", encoding="utf-8")

    with pytest.raises(check_leakage.LeakageError):
        check_leakage.check_against_gold_and_audit(
            "category",
            ["How to brew iced coffee at home"],
            gold_dir=iso_dir / "gold",
            audit_dir=iso_dir / "audit",
        )

    with pytest.raises(check_leakage.LeakageError):
        check_leakage.check_against_gold_and_audit(
            "category",
            ["Honest review of ceramic matcha bowl"],
            gold_dir=iso_dir / "gold",
            audit_dir=iso_dir / "audit",
        )


def test_other_class_capped_at_30_percent():
    import retrain

    rows = [{"text": f"non_other_{i}", "label": "tutorial", "labelled_at": "2026-12-30T00:00:00Z"} for i in range(14)]
    rows += [{"text": f"other_{i}", "label": "other", "labelled_at": f"2026-12-{(i%28)+1:02d}T00:00:00Z"} for i in range(30)]
    capped, dropped = retrain.cap_other_class(rows, max_share=0.30)
    other_cnt = sum(1 for r in capped if r["label"] == "other")
    assert dropped > 0
    assert other_cnt / len(capped) <= 0.3001


def test_retrain_refuses_worse_challenger(iso_dir):
    import retrain

    champ = {"macro_f1": 0.65, "per_class": {"educational": {"f1": 0.70}, "promotional": {"f1": 0.60}}}
    worse = {"macro_f1": 0.58, "per_class": {"educational": {"f1": 0.62}, "promotional": {"f1": 0.54}}}
    ok, reasons = retrain.should_promote(champ, worse)
    assert not ok
    assert any("Macro-F1" in r for r in reasons)


def test_unaudited_metrics_labelled_correctly(iso_dir):
    import audit_report
    import make_audit_set

    posts = [
        {"post_id": f"p{i}", "domain": "tech_gadgets", "data_origin": "real", "caption": f"Unique real tech post {i}", "category": "educational"}
        for i in range(5)
    ]
    made = make_audit_set.build_audit_set("category", target_n=120, posts=posts, audit_dir=iso_dir / "audit", gold_dir=iso_dir / "gold")
    assert made["rows_written"] == 5

    # Before human labels are filled: must NEVER be called "accuracy"
    rep_un = audit_report.compute_audit_report("category", audit_path=Path(made["path"]))
    assert rep_un["audited"] is False
    assert rep_un["metric_label"] == "agreement with LLM labels (unaudited)"
    assert "accuracy" not in rep_un["metric_label"].lower()

    # Fill human labels for both annotators and confirm kappa & LLM accuracy compute
    rows = list(csv.DictReader(Path(made["path"]).open("r", encoding="utf-8")))
    for i, r in enumerate(rows):
        r["human_label_1"] = "educational" if i < 4 else "promotional"
        r["human_label_2"] = "educational" if i < 3 else "promotional"
    with Path(made["path"]).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "domain", "text", "llm_label", "human_label_1", "human_label_2"])
        w.writeheader()
        w.writerows(rows)

    rep_au = audit_report.compute_audit_report("category", audit_path=Path(made["path"]), model_artifact=iso_dir / "missing.joblib")
    assert rep_au["audited"] is True
    assert rep_au["inter_annotator_kappa"] is not None
    assert rep_au["llm_vs_human"]["n"] == 5


def test_collect_and_train_is_disabled():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "collect_and_train.py")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "retrain.py" in proc.stderr
