"""Competitor Discovery & Deep Analysis ranked strictly by Relevance (never followers)."""

from __future__ import annotations

import csv
import logging
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from domains import load_domains, resolve_domain_key
from preprocessing.cleaner import clean_caption
from storage.store import store

logger = logging.getLogger("brandpulse.competitors")

_WORD_RE = re.compile(r"[a-zA-Z0-9]{3,}")


def build_discovery_search_terms(brand_profile: dict[str, Any]) -> list[str]:
    """Build search terms from Brand DNA and the domain's sub-niches."""
    domains = load_domains()
    domain_key = resolve_domain_key(brand_profile.get("industry"))
    domain_info = domains.get(domain_key, {})

    terms: list[str] = []
    for tag in brand_profile.get("hashtags") or []:
        t = str(tag).strip()
        if t and t not in terms:
            terms.append(t if t.startswith("#") else f"#{t}")

    for sn in domain_info.get("sub_niches") or []:
        slug = "#" + re.sub(r"[^a-zA-Z0-9]+", "", str(sn).split("(")[0]).lower()[:24]
        if len(slug) > 3 and slug not in terms:
            terms.append(slug)

    for seed in domain_info.get("seed_hashtags") or []:
        if seed not in terms:
            terms.append(seed)

    return terms[:6]


def _token_overlap(text_a: str, text_b: str) -> float:
    toks_a = set(_WORD_RE.findall((text_a or "").lower()))
    toks_b = set(_WORD_RE.findall((text_b or "").lower()))
    if not toks_a or not toks_b:
        return 0.0
    return float(len(toks_a & toks_b) / len(toks_a | toks_b))


def rank_candidate_accounts(
    candidates: list[dict[str, Any]],
    brand_profile: dict[str, Any],
) -> list[dict[str, Any]]:
    """Rank candidate accounts strictly by Relevance (never by follower count)."""
    if not candidates:
        return []

    domains = load_domains()
    domain_key = resolve_domain_key(brand_profile.get("industry"))
    sub_niches = domains.get(domain_key, {}).get("sub_niches") or []
    sub_niche_text = " ".join(
        [str(brand_profile.get("subcategory") or ""), str(brand_profile.get("niche") or ""), " ".join(sub_niches)]
    ).strip()

    brand_dna_text = " ".join(
        [
            str(brand_profile.get("name") or brand_profile.get("brand_name") or ""),
            str(brand_profile.get("industry") or ""),
            str(brand_profile.get("subcategory") or ""),
            " ".join(str(p) for p in (brand_profile.get("products") or [])),
            str(brand_profile.get("description") or ""),
            str(brand_profile.get("audience") or ""),
            str(brand_profile.get("market") or ""),
            str(brand_profile.get("niche") or ""),
            " ".join(str(t) for t in (brand_profile.get("hashtags") or [])),
        ]
    ).strip()

    audience_market_text = " ".join(
        [str(brand_profile.get("audience") or ""), str(brand_profile.get("market") or "")]
    ).strip()

    cand_texts = [clean_caption(c.get("recent_captions") or c.get("bio") or "") for c in candidates]
    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=3000)
        mat = vec.fit_transform([brand_dna_text] + cand_texts)
        cap_sims = cosine_similarity(mat[1:], mat[0:1]).ravel()
    except Exception:
        cap_sims = np.array([_token_overlap(brand_dna_text, ct) for ct in cand_texts], dtype=float)

    ranked: list[dict[str, Any]] = []
    brand_handle = re.sub(r"[^a-z0-9]", "", str(brand_profile.get("name") or "").lower())

    for cand, cap_sim in zip(candidates, cap_sims):
        handle = str(cand.get("handle") or cand.get("username") or "").lstrip("@").strip()
        if not handle or handle.lower() == "unknown" or handle.lower() == brand_handle:
            continue

        captions_text = clean_caption(cand.get("recent_captions") or "")
        sim_score = float(np.clip(cap_sim, 0.0, 1.0))
        sub_overlap = float(np.clip(_token_overlap(sub_niche_text, captions_text) * 2.5, 0.0, 1.0))
        aud_match = float(np.clip(_token_overlap(audience_market_text, captions_text) * 2.5, 0.0, 1.0))

        # Pure relevance score: follower count is intentionally NOT used.
        relevance = float(np.clip(0.60 * sim_score + 0.25 * sub_overlap + 0.15 * aud_match, 0.0, 1.0))

        themes = cand.get("main_content_themes") or _extract_top_themes(captions_text)
        patterns = cand.get("observable_content_patterns") or ["Short-form Reels & educational captions"]
        avg_likes = int(cand.get("avg_likes") or 0)
        avg_comments = int(cand.get("avg_comments") or 0)
        post_count = int(cand.get("post_count") or len(cand.get("posts") or []) or 1)

        why_lines = [
            f"1. Caption & Brand DNA match: {sim_score:.2f} TF-IDF similarity with your products and positioning.",
            f"2. Sub-niche overlap: {sub_overlap:.2f} alignment with {domain_key.replace('_', ' ')} sub-niches.",
            f"3. Audience & market fit: {aud_match:.2f} overlap with '{brand_profile.get('audience', 'target audience')[:60]}'.",
            f"4. Observable themes: {', '.join(themes[:4]) if themes else 'niche category content'}.",
            f"5. Public engagement: ~{avg_likes} avg likes and ~{avg_comments} avg comments across {post_count} public posts.",
        ]

        ranked.append(
            {
                "handle": f"@{handle}",
                "profile_link": f"https://www.instagram.com/{handle}/",
                "niche": cand.get("niche") or brand_profile.get("industry") or "Other",
                "main_content_themes": themes[:5],
                "observable_content_patterns": patterns[:4],
                "public_engagement_indicators": {
                    "sample_posts": post_count,
                    "avg_likes": avg_likes,
                    "avg_comments": avg_comments,
                },
                "relevance_score": round(relevance, 4),
                "relevance_breakdown": {
                    "caption_similarity": round(sim_score, 4),
                    "sub_niche_overlap": round(sub_overlap, 4),
                    "audience_market_match": round(aud_match, 4),
                },
                "why_relevant": "\n".join(why_lines),
                "label": "Potential Competitor",
                "posts": cand.get("posts") or [],
            }
        )

    ranked.sort(key=lambda x: x["relevance_score"], reverse=True)
    return ranked


def _extract_top_themes(text: str) -> list[str]:
    words = [w for w in _WORD_RE.findall((text or "").lower()) if len(w) >= 4]
    counts = Counter(words)
    return [w for w, _ in counts.most_common(5)]


def discover_competitors(
    brand_profile: dict[str, Any],
    fetch_fn: Optional[Callable[[list[str]], tuple[list[dict[str, Any]], Optional[str]]]] = None,
    store_instance=None,
) -> dict[str, Any]:
    """Discover candidate competitors from public Apify posts or stored raw_posts, ranked by relevance."""
    db = store_instance or store
    brand_id = brand_profile.get("brand_id") or "default"
    search_terms = build_discovery_search_terms(brand_profile)

    posts: list[dict[str, Any]] = []
    fetch_error: Optional[str] = None
    if fetch_fn is not None and search_terms:
        try:
            posts, fetch_error = fetch_fn(search_terms)
        except Exception as exc:
            fetch_error = str(exc)

    if not posts:
        # Fallback to already-collected public posts in store (brand pool or domain pool)
        domain_key = resolve_domain_key(brand_profile.get("industry"))
        posts = (
            db.find("processed_posts", query={"brand_id": brand_id})
            or db.find("raw_posts", query={"brand_id": brand_id})
            or db.find("processed_posts", query={"domain": domain_key})
            or db.find("processed_posts", limit=100)
        )

    by_handle: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in posts or []:
        handle = str(p.get("username") or "").lstrip("@").strip().lower()
        if handle and handle != "unknown":
            by_handle[handle].append(p)

    candidates: list[dict[str, Any]] = []
    for handle, acct_posts in by_handle.items():
        combined_captions = " ".join(str(p.get("caption") or "") for p in acct_posts)
        likes = [int(p.get("likes") or 0) for p in acct_posts]
        comments = [int(p.get("comments") or 0) for p in acct_posts]
        tags = []
        for p in acct_posts:
            for t in p.get("hashtags") or []:
                norm = f"#{str(t).lstrip('#').lower()}"
                if norm not in tags:
                    tags.append(norm)
        candidates.append(
            {
                "handle": handle,
                "recent_captions": combined_captions,
                "main_content_themes": tags[:5] or _extract_top_themes(combined_captions),
                "observable_content_patterns": [
                    "Consistent niche hashtags",
                    f"{len(acct_posts)} recent public posts in sample",
                ],
                "avg_likes": int(sum(likes) / max(len(likes), 1)),
                "avg_comments": int(sum(comments) / max(len(comments), 1)),
                "post_count": len(acct_posts),
                "posts": acct_posts,
            }
        )

    ranked = rank_candidate_accounts(candidates, brand_profile)
    return {
        "status": "ok",
        "brand_id": brand_id,
        "search_terms": search_terms,
        "candidates": ranked[:12],
        "candidate_count": len(ranked),
        "fetch_error": fetch_error,
    }


def analyze_confirmed_competitor(
    competitor: dict[str, Any],
    brand_profile: dict[str, Any],
) -> dict[str, Any]:
    """Deep analysis on a confirmed competitor: topics, formats, hooks, reactions, and content gaps."""
    posts = competitor.get("posts") or []
    captions = [str(p.get("caption") or "") for p in posts if p.get("caption")]
    themes = competitor.get("main_content_themes") or _extract_top_themes(" ".join(captions))

    hooks = [cap.split(".")[0][:120] for cap in captions[:3] if cap.strip()]
    avg_likes = competitor.get("public_engagement_indicators", {}).get("avg_likes", 0)
    brand_tags = {str(t).lstrip("#").lower() for t in (brand_profile.get("hashtags") or [])}
    comp_tags = {str(t).lstrip("#").lower() for t in themes}
    gaps = sorted(brand_tags - comp_tags)

    return {
        "handle": competitor.get("handle"),
        "topics": themes[:5],
        "formats": competitor.get("observable_content_patterns") or ["Short-form video / Carousel"],
        "hooks": hooks or ["Educational product problem-solution opener"],
        "audience_reactions": f"Public avg likes ~{avg_likes} across {len(posts) or 1} observed posts.",
        "content_gaps": gaps[:5] or ["Underserved educational behind-the-scenes angle"],
    }


def evaluate_competitors_csv(
    csv_path: Path,
    data_source: Optional[str] = None,
    min_real_rows: int = 50,
) -> dict[str, Any]:
    """Evaluate Relevance ranking vs Follower-Count baseline on synthetic or real competitor CSV."""
    source = data_source or ("real" if "real" in csv_path.name.lower() else "synthetic")
    if not csv_path.exists():
        return {
            "data_source": source,
            "error": f"{csv_path} not found",
            "precision_at_5_relevance": 0.0,
            "precision_at_5_followers_baseline": 0.0,
        }

    all_rows: list[dict[str, Any]] = []
    by_brand: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            all_rows.append(row)
            by_brand[row.get("brand_name") or row.get("brand_id") or "brand"].append(row)

    if source == "real" and len(all_rows) < min_real_rows:
        return {
            "status": "NOT ENOUGH REAL DATA",
            "data_source": "real",
            "rows": len(all_rows),
            "required_rows": min_real_rows,
            "brands_evaluated": len(by_brand),
            "total_candidates": len(all_rows),
            "precision_at_5_relevance": None,
            "precision_at_5_followers_baseline": None,
        }

    rel_p5_scores: list[float] = []
    fol_p5_scores: list[float] = []

    for brand_name, rows in by_brand.items():
        first = rows[0]
        brand_profile = {
            "name": brand_name,
            "industry": first.get("domain", "other"),
            "description": first.get("brand_description", f"{brand_name} {first.get('domain', '')}"),
            "audience": first.get("audience", "Digital consumers"),
            "market": first.get("market", "India"),
            "hashtags": [],
        }
        candidates = [
            {
                "handle": r["candidate_handle"],
                "recent_captions": r.get("candidate_captions") or r.get("caption") or "",
                "followers": int(r.get("followers") or 0),
                "avg_likes": int(r.get("avg_likes") or 0),
                "avg_comments": int(r.get("avg_comments") or 0),
                "relevant": int(r.get("relevant") if r.get("relevant") is not None else r.get("is_relevant", 0)),
            }
            for r in rows
        ]
        label_map = {f"@{c['handle'].lstrip('@')}": c["relevant"] for c in candidates}

        ranked_rel = rank_candidate_accounts(candidates, brand_profile)
        top5_rel = [label_map.get(c["handle"], 0) for c in ranked_rel[:5]]
        rel_p5_scores.append(sum(top5_rel) / 5.0)

        ranked_fol = sorted(candidates, key=lambda c: c["followers"], reverse=True)
        top5_fol = [c["relevant"] for c in ranked_fol[:5]]
        fol_p5_scores.append(sum(top5_fol) / 5.0)

    return {
        "data_source": source,
        "brands_evaluated": len(by_brand),
        "total_candidates": sum(len(v) for v in by_brand.values()),
        "precision_at_5_relevance": round(float(np.mean(rel_p5_scores)), 4) if rel_p5_scores else 0.0,
        "precision_at_5_followers_baseline": round(float(np.mean(fol_p5_scores)), 4) if fol_p5_scores else 0.0,
    }
