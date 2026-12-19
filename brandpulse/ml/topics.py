"""Topic discovery via TF-IDF + KMeans (k in 3..8 chosen by silhouette) with policy filtering."""

from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from typing import Any, Callable, Optional

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

from guardrails.policy import check_policy_text

logger = logging.getLogger("brandpulse.ml.topics")

_CLEAN_RE = re.compile(r"https?://\S+|[^\w\s#]", re.UNICODE)


def _post_text(post: dict[str, Any]) -> str:
    caption = str(post.get("caption") or "").strip()
    tags = " ".join(str(t) for t in (post.get("hashtags") or []) if t)
    return f"{caption} {tags}".strip()


def _caption_only_text(post: dict[str, Any]) -> str:
    """Return caption text without hashtags so TF-IDF + KMeans never clusters by hashtags."""
    caption = str(post.get("caption") or "").strip()
    return re.sub(r"#[A-Za-z0-9_]+", " ", caption).strip()


def filter_policy_compliant_posts(posts: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Drop any scraped post that violates the content policy BEFORE clustering."""
    safe_posts: list[dict[str, Any]] = []
    dropped = 0
    for post in posts or []:
        if not isinstance(post, dict):
            continue
        text = _post_text(post)
        is_safe, _, _, _ = check_policy_text(text)
        if is_safe:
            safe_posts.append(post)
        else:
            dropped += 1
    return safe_posts, dropped


def _default_detect_competitor(post: dict[str, Any], competitors: list[str]) -> Optional[str]:
    username = str(post.get("username") or "").strip().lower()
    caption = str(post.get("caption") or "").strip().lower()
    for comp in competitors or []:
        c = str(comp or "").strip().lower().lstrip("@")
        if not c:
            continue
        if c == username or c in caption:
            return c
    return None


def _is_brand_post(post: dict[str, Any], brand_name: str) -> bool:
    b = (brand_name or "").strip().lower()
    if not b:
        return False
    username = str(post.get("username") or "").strip().lower()
    caption = str(post.get("caption") or "").strip().lower()
    return b == username or b in caption


def _human_label_from_terms(terms: list[str], fallback_idx: int) -> str:
    cleaned = [t.lstrip("#").replace("_", " ").strip().title() for t in terms if len(t) > 2]
    if not cleaned:
        return f"Topic {fallback_idx + 1}"
    return " & ".join(cleaned[:2])


def _hashtag_grouping_fallback(
    posts: list[dict[str, Any]],
    brand_name: str,
    competitors: list[str],
    detect_competitor_fn: Optional[Callable[[dict[str, Any]], Optional[str]]] = None,
) -> list[dict[str, Any]]:
    """Fallback when < 20 posts: group posts by their primary hashtag."""
    if not posts:
        return []

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for post in posts:
        tags = [str(t).strip().lower() for t in (post.get("hashtags") or []) if str(t).strip()]
        primary = tags[0] if tags else "#general"
        groups[primary].append(post)

    topics: list[dict[str, Any]] = []
    for idx, (tag, group_posts) in enumerate(
        sorted(groups.items(), key=lambda kv: len(kv[1]), reverse=True)[:8]
    ):
        comp_hits = 0
        brand_hits = 0
        captions: list[str] = []
        for p in group_posts:
            comp = (
                detect_competitor_fn(p)
                if detect_competitor_fn is not None
                else _default_detect_competitor(p, competitors)
            )
            if comp:
                comp_hits += 1
            if _is_brand_post(p, brand_name):
                brand_hits += 1
            cap = str(p.get("caption") or "").strip()
            if cap and cap not in captions and len(captions) < 4:
                captions.append(cap[:220])

        n = len(group_posts)
        label = tag.lstrip("#").replace("_", " ").title() or f"Topic {idx + 1}"
        topics.append(
            {
                "topic_id": f"topic_{idx}",
                "label": label,
                "keywords": [tag.lstrip("#")],
                "post_count": n,
                "example_captions": captions,
                "competitor_share": round(comp_hits / max(n, 1), 4),
                "brand_share": round(brand_hits / max(n, 1), 4),
                "posts": group_posts,
                "centroid_text": " ".join(_post_text(p) for p in group_posts),
                "method": "hashtag_fallback",
            }
        )
    return topics


def cluster_topics(
    posts: list[dict[str, Any]],
    brand_name: str = "",
    competitors: list[str] | None = None,
    detect_competitor_fn: Optional[Callable[[dict[str, Any]], Optional[str]]] = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Cluster policy-compliant posts into topics using TF-IDF + KMeans (k=3..8 by silhouette).

    Falls back to hashtag grouping if < 20 posts. Deterministic with fixed seed.
    """
    competitors = competitors or []
    safe_posts, dropped_count = filter_policy_compliant_posts(posts)

    if len(safe_posts) < 20:
        topics = _hashtag_grouping_fallback(
            safe_posts, brand_name, competitors, detect_competitor_fn
        )
        return {
            "topics": topics,
            "method": "hashtag_fallback",
            "policy_dropped_posts": dropped_count,
            "total_clustered_posts": len(safe_posts),
        }

    corpus = [_CLEAN_RE.sub(" ", _caption_only_text(p)).strip() for p in safe_posts]
    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=3000,
            min_df=2,
        )
        X = vectorizer.fit_transform(corpus)
        n_samples = X.shape[0]
        if n_samples < 6 or X.shape[1] < 2:
            raise ValueError("Insufficient vocabulary for KMeans clustering.")

        max_k = min(8, n_samples - 1)
        min_k = min(3, max_k)
        best_k = min_k
        best_score = -1.0
        best_labels = None

        for k in range(min_k, max_k + 1):
            km = KMeans(n_clusters=k, random_state=seed, n_init=10)
            labels = km.fit_predict(X)
            if len(set(labels)) < 2:
                continue
            score = float(silhouette_score(X, labels, metric="cosine"))
            if score > best_score:
                best_score = score
                best_k = k
                best_labels = labels

        if best_labels is None:
            raise ValueError("Could not form multiple clusters.")

        feature_names = np.array(vectorizer.get_feature_names_out())
        topics: list[dict[str, Any]] = []

        for cluster_id in range(best_k):
            idxs = np.where(best_labels == cluster_id)[0]
            if len(idxs) == 0:
                continue
            cluster_posts = [safe_posts[int(i)] for i in idxs]
            centroid = np.asarray(X[idxs].mean(axis=0)).ravel()
            top_term_idxs = centroid.argsort()[::-1][:5]
            top_terms = [str(feature_names[i]) for i in top_term_idxs if centroid[i] > 0]

            comp_hits = 0
            brand_hits = 0
            captions: list[str] = []
            for p in cluster_posts:
                comp = (
                    detect_competitor_fn(p)
                    if detect_competitor_fn is not None
                    else _default_detect_competitor(p, competitors)
                )
                if comp:
                    comp_hits += 1
                if _is_brand_post(p, brand_name):
                    brand_hits += 1
                cap = str(p.get("caption") or "").strip()
                if cap and cap not in captions and len(captions) < 4:
                    captions.append(cap[:220])

            n = len(cluster_posts)
            topics.append(
                {
                    "topic_id": f"topic_{cluster_id}",
                    "label": _human_label_from_terms(top_terms, cluster_id),
                    "keywords": top_terms,
                    "post_count": n,
                    "example_captions": captions,
                    "competitor_share": round(comp_hits / max(n, 1), 4),
                    "brand_share": round(brand_hits / max(n, 1), 4),
                    "posts": cluster_posts,
                    "centroid_text": " ".join(_post_text(p) for p in cluster_posts),
                    "method": "kmeans_silhouette",
                }
            )

        topics.sort(key=lambda t: t["post_count"], reverse=True)
        return {
            "topics": topics,
            "method": "kmeans_silhouette",
            "selected_k": best_k,
            "silhouette_score": round(best_score, 4),
            "policy_dropped_posts": dropped_count,
            "total_clustered_posts": len(safe_posts),
        }
    except Exception as exc:
        logger.warning("KMeans topic clustering fell back to hashtags: %s", exc)
        topics = _hashtag_grouping_fallback(
            safe_posts, brand_name, competitors, detect_competitor_fn
        )
        return {
            "topics": topics,
            "method": "hashtag_fallback",
            "policy_dropped_posts": dropped_count,
            "total_clustered_posts": len(safe_posts),
        }
