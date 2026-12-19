"""Idea Critic: originality vs competitor captions, voice match vs brand DNA, and MMR diversity."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .opportunity import build_brand_dna_text

logger = logging.getLogger("brandpulse.ml.critic")


def _idea_text(idea: dict[str, Any]) -> str:
    parts = [
        str(idea.get("title") or ""),
        str(idea.get("hook") or ""),
        str(idea.get("concept") or ""),
        str(idea.get("caption") or ""),
        " ".join(str(t) for t in (idea.get("hashtags") or [])),
    ]
    return " ".join(p.strip() for p in parts if p and p.strip())


def _mmr_select(
    candidates: list[dict[str, Any]],
    vectors: np.ndarray,
    lambda_param: float = 0.7,
) -> list[dict[str, Any]]:
    """Order/select candidates using Maximal Marginal Relevance (lambda=0.7)."""
    if len(candidates) <= 1:
        return candidates

    relevance = np.array(
        [0.5 * c["originality"] + 0.5 * c["voice_match"] for c in candidates],
        dtype=float,
    )
    sim_matrix = cosine_similarity(vectors)

    selected_idxs: list[int] = []
    remaining = list(range(len(candidates)))

    # Pick highest relevance first
    first_idx = int(np.argmax(relevance))
    selected_idxs.append(first_idx)
    remaining.remove(first_idx)

    while remaining:
        best_idx = remaining[0]
        best_mmr = -1e9
        for idx in remaining:
            max_sim = max(float(sim_matrix[idx, s]) for s in selected_idxs)
            mmr_score = lambda_param * float(relevance[idx]) - (1.0 - lambda_param) * max_sim
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx
        selected_idxs.append(best_idx)
        remaining.remove(best_idx)

    return [candidates[i] for i in selected_idxs]


def critique_ideas(
    ideas: list[dict[str, Any]],
    brand: dict[str, Any],
    competitor_captions: list[str] | None = None,
    opportunities: list[dict[str, Any]] | None = None,
    approved_captions: list[str] | None = None,
    min_originality: float = 0.25,
    min_voice_match: float = 0.10,
    mmr_lambda: float = 0.7,
) -> list[dict[str, Any]]:
    """Score ideas on originality & voice_match, filter low quality, and apply MMR diversity."""
    if not ideas:
        return []

    competitor_captions = [c.strip() for c in (competitor_captions or []) if c and c.strip()]
    brand_dna = build_brand_dna_text(brand, approved_captions=approved_captions)
    idea_texts = [_idea_text(idea) for idea in ideas]
    opportunities = opportunities or []
    opp_texts = [
        " ".join(
            [
                str(o.get("label") or ""),
                " ".join(str(k) for k in (o.get("keywords") or [])),
                " ".join(str(c) for c in (o.get("example_captions") or [])),
            ]
        ).strip()
        for o in opportunities
    ]

    all_docs = [brand_dna] + idea_texts + competitor_captions + opp_texts
    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=3000)
        mat = vec.fit_transform(all_docs)
        brand_vec = mat[0:1]
        n_ideas = len(ideas)
        n_comp = len(competitor_captions)
        idea_vecs = mat[1 : 1 + n_ideas]
        comp_vecs = mat[1 + n_ideas : 1 + n_ideas + n_comp] if n_comp else None
        opp_vecs = mat[1 + n_ideas + n_comp :] if opp_texts else None

        voice_sims = cosine_similarity(idea_vecs, brand_vec).ravel()
        if comp_vecs is not None and comp_vecs.shape[0] > 0:
            comp_sims = cosine_similarity(idea_vecs, comp_vecs).max(axis=1)
        else:
            comp_sims = np.zeros(n_ideas, dtype=float)

        if opp_vecs is not None and opp_vecs.shape[0] > 0:
            opp_sim_matrix = cosine_similarity(idea_vecs, opp_vecs)
        else:
            opp_sim_matrix = None
    except Exception as exc:
        logger.warning("Critic TF-IDF failed (%s); using safe neutral scores.", exc)
        idea_vecs = np.eye(len(ideas))
        voice_sims = np.full(len(ideas), 0.5)
        comp_sims = np.zeros(len(ideas))
        opp_sim_matrix = None

    scored: list[tuple[int, dict[str, Any]]] = []
    for idx, idea in enumerate(ideas):
        item = dict(idea)
        orig = float(np.clip(1.0 - comp_sims[idx], 0.0, 1.0))
        voice = float(np.clip(voice_sims[idx], 0.0, 1.0))

        # Match each idea to the opportunity topic it actually aligns with (never blindly assign opportunities[0])
        matched_opp = None
        topic_sim = 0.0
        if opp_sim_matrix is not None and opportunities:
            best_opp_idx = int(np.argmax(opp_sim_matrix[idx]))
            topic_sim = float(opp_sim_matrix[idx, best_opp_idx])
            if topic_sim >= 0.06:
                matched_opp = opportunities[best_opp_idx]

        if matched_opp is not None:
            opp_score = float(matched_opp.get("opportunity", 0.5))
            topic_id = item.get("topic_id") or matched_opp.get("topic_id", "general")
            topic_label = item.get("topic_label") or matched_opp.get("label", "Brand Strategy")
        else:
            opp_score = round(0.5 * orig + 0.5 * voice, 4)
            topic_id = item.get("topic_id") or "brand_dna"
            topic_label = item.get("topic_label") or "Brand DNA Strategy"

        # Remove LLM-invented viral_score if present
        item.pop("viral_score", None)

        item["originality"] = round(orig, 4)
        item["voice_match"] = round(voice, 4)
        item["topic_alignment"] = round(float(np.clip(topic_sim, 0.0, 1.0)), 4)
        item["opportunity_score"] = round(opp_score, 4)
        item["topic_id"] = topic_id
        item["topic_label"] = topic_label
        item["id"] = item.get("id") or f"idea-{idx + 1}"
        item["supporting_trend"] = item.get("supporting_trend") or (
            matched_opp.get("why") if matched_opp else f"Aligned with {topic_label} & Brand DNA ({opp_score:.0%} opportunity)."
        )
        item["audience"] = item.get("audience") or brand.get("audience") or "Target digital audience"
        item["objective"] = item.get("objective") or item.get("category") or "Engagement & Brand Awareness"
        item["format"] = item.get("format") or "Instagram Reel"
        item["why_it_fits"] = item.get("why_it_fits") or (
            f"Matches {brand.get('name', 'your brand')} voice ({voice:.0%} voice match) while staying distinct from competitors ({orig:.0%} originality)."
        )
        item["critic_note"] = (
            f"Originality {orig:.2f} vs competitor posts; voice match {voice:.2f} with {brand.get('name', 'brand')} DNA; "
            f"topic '{topic_label}' ({topic_sim:.2f} match)."
        )
        scored.append((idx, item))

    passing = [(idx, it) for idx, it in scored if it["originality"] >= min_originality and it["voice_match"] >= min_voice_match]

    if not passing:
        # Safe fallback: keep best 2 marked low_confidence
        ranked = sorted(
            scored,
            key=lambda pair: 0.5 * pair[1]["originality"] + 0.5 * pair[1]["voice_match"],
            reverse=True,
        )[:2]
        out: list[dict[str, Any]] = []
        for _, it in ranked:
            it["low_confidence"] = True
            it["critic_note"] = f"Low confidence: {it['critic_note']}"
            out.append(it)
        return out

    passing_idxs = [idx for idx, _ in passing]
    passing_items = [it for _, it in passing]
    for it in passing_items:
        it["low_confidence"] = False

    passing_vecs = np.asarray(idea_vecs[passing_idxs].todense() if hasattr(idea_vecs[passing_idxs], "todense") else idea_vecs[passing_idxs])
    return _mmr_select(passing_items, passing_vecs, lambda_param=mmr_lambda)
