"""Независимая проверка результата Project CI.

Сверяет созданный отчёт с входным CSV: каждый отзыв обработан ровно один раз,
агрегаты по товарам сходятся, метки допустимы, HTML-страница непуста.
Используется отдельным job, который получает отчёт как артефакт.

Пример: python scripts/verify_report.py --report received/ --reviews data/reviews.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

LABELS = {"positive", "negative"}


def verify(report_dir: Path, reviews_csv: Path) -> list[str]:
    problems: list[str] = []
    for name in ("index.html", "summary.json", "predictions.csv", "summary.md"):
        if not (report_dir / name).is_file():
            problems.append(f"нет файла {name}")
    if problems:
        return problems

    with reviews_csv.open(encoding="utf-8") as fh:
        source = list(csv.DictReader(fh))
    with (report_dir / "predictions.csv").open(encoding="utf-8") as fh:
        predicted = list(csv.DictReader(fh))
    summary = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))

    src_ids = [row["id"] for row in source]
    pred_ids = [row["id"] for row in predicted]
    if sorted(src_ids) != sorted(pred_ids):
        missing = set(src_ids) - set(pred_ids)
        extra = set(pred_ids) - set(src_ids)
        problems.append(f"id не совпадают: нет {sorted(missing)}, лишние {sorted(extra)}")

    bad_labels = {row["label"] for row in predicted} - LABELS
    if bad_labels:
        problems.append(f"недопустимые метки: {bad_labels}")

    if summary["totals"]["reviews"] != len(source):
        problems.append(f"totals.reviews={summary['totals']['reviews']}, а во входе {len(source)}")

    expected = Counter(row["product"] for row in source)
    actual = {p["product"]: p["total"] for p in summary["products"]}
    if dict(expected) != actual:
        problems.append(f"число отзывов по товарам не сходится: {dict(expected)} != {actual}")

    positives = sum(1 for row in predicted if row["label"] == "positive")
    if summary["totals"]["positive"] != positives:
        problems.append("totals.positive не совпадает с predictions.csv")

    html = (report_dir / "index.html").read_text(encoding="utf-8")
    for product in expected:
        if product not in html:
            problems.append(f"товар {product!r} отсутствует в index.html")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    args = parser.parse_args()

    print(f"[VERIFY] Сверяем отчёт {args.report} со входом {args.reviews}")
    problems = verify(args.report, args.reviews)
    for p in problems:
        print(f"[VERIFY] ERROR: {p}")
    if problems:
        print("[VERIFY] Результат: FAIL")
        return 1
    summary = json.loads((args.report / "summary.json").read_text(encoding="utf-8"))
    print(
        f"[VERIFY] Результат: PASS — {summary['totals']['reviews']} отзывов, "
        f"{len(summary['products'])} товаров, коммит {summary['meta']['commit'][:7]}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
