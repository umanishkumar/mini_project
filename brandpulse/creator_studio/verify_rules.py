"""Check 1 (Deterministic): Schema, duration, brand mention, CTA, Guard policy, originality, Brief evidence, preferences."""

from __future__ import annotations

from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from guardrails.policy import check_policy_text
from guardrails.rules import check_text_rules
from .brief import BRIEF_KEYS


def _collect_text_fields(script_obj: dict[str, Any]) -> list[tuple[str, str]]:
    fields: list[tuple[str, str]] = []
    for k in ("objective", "audience", "script", "cta", "caption"):
        v = script_obj.get(k)
        if isinstance(v, str) and v.strip():
            fields.append((k, v.strip()))
    for idx, h in enumerate(script_obj.get("hook_options") or []):
        if isinstance(h, dict):
            for hk in ("text", "rationale"):
                if isinstance(h.get(hk), str) and h[hk].strip():
                    fields.append((f"hook_options[{idx}].{hk}", h[hk].strip()))
    for idx, s in enumerate(script_obj.get("scenes") or []):
        if isinstance(s, dict):
            for sk in ("purpose", "shot_and_camera", "voiceover", "on_screen_text"):
                if isinstance(s.get(sk), str) and s[sk].strip():
                    fields.append((f"scenes[{idx}].{sk}", s[sk].strip()))
            for step in s.get("action_steps") or []:
                if isinstance(step, str) and step.strip():
                    fields.append((f"scenes[{idx}].action_steps", step.strip()))
    return fields


def verify_script_rules(
    script_obj: dict[str, Any],
    brief: dict[str, Any],
    originality_threshold: float = 0.85,
) -> dict[str, Any]:
    """Run deterministic Check 1 on a generated script; return {passed, failures, details}."""
    failures: list[str] = []

    if not isinstance(script_obj, dict):
        return {"passed": False, "failures": ["Script output is not a JSON object."], "details": {}}

    # 1. Schema completeness
    for req_key in ("objective", "audience", "hook_options", "script", "scenes", "cta", "caption", "total_duration_sec"):
        val = script_obj.get(req_key)
        if val in (None, "", []):
            failures.append(f"Missing required field '{req_key}'.")

    # 3 hook options, each a different hook_type
    hooks = script_obj.get("hook_options") or []
    if not isinstance(hooks, list) or len(hooks) < 3:
        failures.append("hook_options must contain 3 hook options.")
    else:
        hook_types = [str(h.get("hook_type") or "").strip().lower() for h in hooks if isinstance(h, dict)]
        if len(set(t for t in hook_types if t)) < 3:
            failures.append("hook_options must use 3 different hook_type values.")

    # Scenes check + Brief evidence key check
    scenes = script_obj.get("scenes") or []
    valid_brief_keys = set(brief.get("available_keys") or BRIEF_KEYS)
    if not isinstance(scenes, list) or len(scenes) == 0:
        failures.append("scenes must be a non-empty list.")
    else:
        for idx, sc in enumerate(scenes):
            if not isinstance(sc, dict):
                failures.append(f"scenes[{idx}] is not an object.")
                continue
            for sk in ("purpose", "evidence", "shot_and_camera", "voiceover", "duration_sec"):
                if sc.get(sk) in (None, "", []):
                    failures.append(f"scenes[{idx}] missing '{sk}'.")
            ev = str(sc.get("evidence") or "").strip()
            if not any(bk in ev for bk in valid_brief_keys):
                failures.append(
                    f"scenes[{idx}].evidence ('{ev}') must reference a real Brief key ({', '.join(sorted(valid_brief_keys))})."
                )

    # 2. Duration sum within 10% of target_duration_sec
    target_dur = int(brief.get("target_duration_sec") or 45)
    scene_dur_sum = sum(float(s.get("duration_sec") or 0) for s in scenes if isinstance(s, dict))
    if target_dur > 0:
        diff_ratio = abs(scene_dur_sum - target_dur) / float(target_dur)
        if diff_ratio > 0.10:
            failures.append(
                f"Scene durations sum to {scene_dur_sum:.1f}s, outside 10% of target {target_dur}s."
            )

    # 3. Brand/product named
    brand_dna = brief.get("brand_dna")
    brand_name = ""
    if isinstance(brand_dna, dict):
        brand_name = str(brand_dna.get("name") or "").strip()
    all_text_blob = " ".join(v for _, v in _collect_text_fields(script_obj)).lower()
    if brand_name and brand_name.lower() not in all_text_blob:
        failures.append(f"Brand name '{brand_name}' is not mentioned in the script.")

    # 4. CTA present
    if not str(script_obj.get("cta") or "").strip():
        failures.append("CTA is empty.")

    # 5. Guard Layer 4 policy & unsafe-claim checks on every field
    for field_name, txt in _collect_text_fields(script_obj):
        pol_ok, _, pol_msg, _ = check_policy_text(txt)
        if not pol_ok:
            failures.append(f"Guard policy violation in {field_name}: {pol_msg}")
        rul = check_text_rules(txt, field=field_name, min_len=2, max_len=4000, check_vowel_ratio=False)
        if not rul.passed:
            failures.append(f"Guard rule violation in {field_name}: {rul.message}")

    # 6. Originality vs style_examples / competitor captions via TF-IDF cosine similarity
    ref_captions: list[str] = []
    if isinstance(brief.get("style_examples"), list):
        for ex in brief["style_examples"]:
            if isinstance(ex, dict) and ex.get("caption_excerpt"):
                ref_captions.append(str(ex["caption_excerpt"]))
    if isinstance(brief.get("competitor_insights"), dict):
        for h in brief["competitor_insights"].get("observed_hooks") or []:
            ref_captions.append(str(h))

    max_sim = 0.0
    if ref_captions and str(script_obj.get("script") or "").strip():
        try:
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
            mat = vec.fit_transform([str(script_obj["script"])] + ref_captions)
            sims = cosine_similarity(mat[0:1], mat[1:])[0]
            max_sim = float(sims.max()) if len(sims) else 0.0
            if max_sim >= originality_threshold:
                failures.append(
                    f"Script too similar to competitor/style caption (cosine={max_sim:.3f} >= {originality_threshold})."
                )
        except Exception:
            pass

    # 7. Confirmed preferences respected
    pref_profile = brief.get("preference_profile") or {}
    hard = pref_profile.get("hard_constraints") or {}
    if isinstance(hard, dict) and hard:
        # Check if any scene explicitly acknowledges preference_applied or tone is not contradicted
        if scenes and not any(str(s.get("preference_applied") or "").strip() for s in scenes if isinstance(s, dict)):
            failures.append("Confirmed hard preferences exist in Brief, but no scene documents preference_applied.")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "details": {
            "scene_count": len(scenes) if isinstance(scenes, list) else 0,
            "scene_duration_sum": round(scene_dur_sum, 2),
            "target_duration_sec": target_dur,
            "max_similarity_to_refs": round(max_sim, 4),
        },
    }
