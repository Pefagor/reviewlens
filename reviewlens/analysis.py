"""Анализ отзывов: тональность целиком и по аспектам, агрегаты по товарам."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from sklearn.pipeline import Pipeline

from .aspects import ASPECTS, find_aspects
from .data import Review
from .model import predict
from .text import split_clauses

# Порог доли положительных отзывов для вердикта по товару.
RECOMMEND_SHARE = 0.7
RISK_SHARE = 0.4


@dataclass
class ReviewResult:
    id: str
    product: str
    text: str
    label: str
    confidence: float
    aspects: dict[str, str] = field(default_factory=dict)


@dataclass
class ProductSummary:
    product: str
    total: int
    positive: int
    negative: int
    positive_share: float
    verdict: str
    weak_aspects: list[str]


def analyze_reviews(pipe: Pipeline, reviews: list[Review]) -> list[ReviewResult]:
    """Классифицирует каждый отзыв и каждую его часть, где упомянут аспект."""
    overall = predict(pipe, [r.text for r in reviews])
    results = []
    for review, pred in zip(reviews, overall, strict=True):
        aspect_labels: dict[str, str] = {}
        clauses = split_clauses(review.text)
        clause_preds = predict(pipe, clauses)
        for clause, cpred in zip(clauses, clause_preds, strict=True):
            for aspect in find_aspects(clause):
                aspect_labels.setdefault(aspect, cpred.label)
        results.append(
            ReviewResult(
                id=review.id,
                product=review.product,
                text=review.text,
                label=pred.label,
                confidence=round(pred.confidence, 4),
                aspects=aspect_labels,
            )
        )
    return results


def verdict_for(share: float) -> str:
    if share >= RECOMMEND_SHARE:
        return "рекомендуем"
    if share >= RISK_SHARE:
        return "смешанные отзывы"
    return "зона риска"


def summarize_products(results: list[ReviewResult]) -> list[ProductSummary]:
    grouped: dict[str, list[ReviewResult]] = defaultdict(list)
    for r in results:
        grouped[r.product].append(r)
    summaries = []
    for product, items in grouped.items():
        pos = sum(1 for r in items if r.label == "positive")
        share = pos / len(items)
        neg_aspects: dict[str, int] = defaultdict(int)
        for r in items:
            for aspect, label in r.aspects.items():
                if label == "negative":
                    neg_aspects[aspect] += 1
        weak = sorted(neg_aspects, key=lambda a: (-neg_aspects[a], a))[:3]
        summaries.append(
            ProductSummary(
                product=product,
                total=len(items),
                positive=pos,
                negative=len(items) - pos,
                positive_share=round(share, 4),
                verdict=verdict_for(share),
                weak_aspects=weak,
            )
        )
    summaries.sort(key=lambda s: (-s.positive_share, s.product))
    return summaries


def summarize_aspects(results: list[ReviewResult]) -> dict[str, dict[str, int]]:
    table = {a: {"positive": 0, "negative": 0} for a in ASPECTS}
    for r in results:
        for aspect, label in r.aspects.items():
            table[aspect][label] += 1
    return table
