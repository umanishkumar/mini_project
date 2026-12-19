"""FastAPI routes for Creator Studio (4D) + Content Management (4E) with JWT ownership & Guard."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from auth import assert_brand_ownership, get_current_user
from guardrails.dependency import guard_input_dependency
from guardrails.policy import check_policy_text
from ml.preferences import record_preference_signal
from ml.weights import record_feedback
from storage.store import store
from .brief import build_creative_brief
from .generator import generate_and_verify_script

router = APIRouter(prefix="/api/studio", tags=["Creator Studio"])


class StudioGenerateRequest(BaseModel):
    brand_id: str
    mode: str = "direct"  # opportunity | direct
    opportunity_id: Optional[str] = None
    opportunity_data: Optional[dict[str, Any]] = None
    user_idea: Optional[str] = None
    target_duration_sec: int = Field(default=45, ge=15, le=180)
    campaign: Optional[str] = None
    template_script_id: Optional[str] = None


class StudioScriptUpdateRequest(BaseModel):
    script: Optional[dict[str, Any]] = None
    campaign: Optional[str] = None
    content_status: Optional[str] = None  # draft | approved
    scheduled_date: Optional[str] = None
    edited_fields: dict[str, Any] = {}


class StudioFeedbackRequest(BaseModel):
    brand_id: str
    script_id: str
    action: str = "approve"  # approve | reject | save
    topic_id: str = "studio_script"
    updates: dict[str, Any] = {}


@router.post("/generate", dependencies=[Depends(get_current_user), Depends(guard_input_dependency)])
def api_studio_generate(
    payload: StudioGenerateRequest,
    current_user: Optional[dict] = Depends(get_current_user),
):
    resolved_bid = assert_brand_ownership(current_user, payload.brand_id) or payload.brand_id
    mode = payload.mode.strip().lower()
    if mode not in ("opportunity", "direct"):
        raise HTTPException(status_code=400, detail="mode must be 'opportunity' or 'direct'")

    idea_text = payload.user_idea or ""
    if payload.template_script_id:
        tpl = store.find_one("scripts", {"script_id": payload.template_script_id})
        if tpl and (tpl.get("brand_id") == resolved_bid):
            tpl_obj = tpl.get("script") or {}
            if not idea_text:
                idea_text = f"Template reuse: {tpl_obj.get('objective', '')}"

    brief = build_creative_brief(
        brand_id=resolved_bid,
        mode=mode,
        opportunity_id=payload.opportunity_id,
        opportunity_data=payload.opportunity_data,
        user_idea=idea_text,
        target_duration_sec=payload.target_duration_sec,
        store_instance=store,
    )

    result = generate_and_verify_script(brief)

    # Guard output check on script text
    script_text = str((result.get("script") or {}).get("script") or "")
    pol_ok, _, pol_msg, _ = check_policy_text(script_text)
    if not pol_ok:
        raise HTTPException(status_code=422, detail={"error": "OUTPUT_REJECTED", "message": pol_msg})

    script_id = f"scr_{uuid.uuid4().hex[:12]}"
    now = datetime.now(timezone.utc).isoformat()
    record = {
        "script_id": script_id,
        "brand_id": resolved_bid,
        "mode": mode,
        "campaign": payload.campaign or "General",
        "content_status": "draft",
        "scheduled_date": None,
        "template_from_id": payload.template_script_id,
        "status": result["status"],
        "message": result["message"],
        "brief": brief,
        "script": result["script"],
        "verification_report": result["verification_report"],
        "created_at": now,
        "updated_at": now,
    }
    store.upsert_one("scripts", {"script_id": script_id}, record)
    return record


@router.get("/scripts")
def api_studio_list_scripts(
    brand_id: str,
    campaign: Optional[str] = None,
    content_status: Optional[str] = None,
    current_user: Optional[dict] = Depends(get_current_user),
):
    resolved_bid = assert_brand_ownership(current_user, brand_id) or brand_id
    rows = store.find("scripts", {"brand_id": resolved_bid}, limit=0)
    if campaign:
        rows = [r for r in rows if (r.get("campaign") or "").lower() == campaign.lower()]
    if content_status:
        rows = [r for r in rows if (r.get("content_status") or "").lower() == content_status.lower()]
    rows.sort(key=lambda r: r.get("created_at") or "", reverse=True)
    return {"brand_id": resolved_bid, "scripts": rows, "count": len(rows)}


@router.get("/scripts/{script_id}")
def api_studio_get_script(
    script_id: str,
    current_user: Optional[dict] = Depends(get_current_user),
):
    rec = store.find_one("scripts", {"script_id": script_id})
    if not rec:
        raise HTTPException(status_code=404, detail="Script not found")
    assert_brand_ownership(current_user, rec.get("brand_id"))
    return rec


@router.put("/scripts/{script_id}", dependencies=[Depends(get_current_user), Depends(guard_input_dependency)])
def api_studio_update_script(
    script_id: str,
    payload: StudioScriptUpdateRequest,
    current_user: Optional[dict] = Depends(get_current_user),
):
    rec = store.find_one("scripts", {"script_id": script_id})
    if not rec:
        raise HTTPException(status_code=404, detail="Script not found")
    resolved_bid = assert_brand_ownership(current_user, rec.get("brand_id")) or rec.get("brand_id")

    updated = dict(rec)
    if payload.script is not None:
        updated["script"] = payload.script
    if payload.campaign is not None:
        updated["campaign"] = payload.campaign
    if payload.content_status is not None:
        st = payload.content_status.strip().lower()
        if st not in ("draft", "approved"):
            raise HTTPException(status_code=400, detail="content_status must be 'draft' or 'approved'")
        updated["content_status"] = st
    if payload.scheduled_date is not None:
        updated["scheduled_date"] = payload.scheduled_date
    updated["updated_at"] = datetime.now(timezone.utc).isoformat()

    store.upsert_one("scripts", {"script_id": script_id}, updated)

    # Log edits as preference signals
    pref_updates = dict(payload.edited_fields or {})
    if not pref_updates and payload.script is not None:
        pref_updates = {"tone": "Edited by user"}
    pref_res = record_preference_signal(
        brand_id=resolved_bid,
        signal_type="edit",
        updates=pref_updates,
        confirm=False,
    )
    return {"status": "updated", "record": updated, "preference_signal": pref_res}


@router.post("/feedback", dependencies=[Depends(get_current_user), Depends(guard_input_dependency)])
def api_studio_feedback(
    payload: StudioFeedbackRequest,
    current_user: Optional[dict] = Depends(get_current_user),
):
    resolved_bid = assert_brand_ownership(current_user, payload.brand_id) or payload.brand_id
    ev = record_feedback(
        idea_id=payload.script_id,
        topic_id=payload.topic_id,
        action=payload.action,
        brand_name=resolved_bid,
        brand_id=resolved_bid,
    )
    sig_type = "approve" if payload.action == "approve" else ("save" if payload.action == "save" else "reject")
    pref_res = record_preference_signal(
        brand_id=resolved_bid,
        signal_type=sig_type,
        updates=payload.updates,
        confirm=False,
    )
    return {"status": "recorded", "event": ev, "preference_signal": pref_res}
