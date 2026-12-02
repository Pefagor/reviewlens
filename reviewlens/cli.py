"""Командная строка: validate, evaluate, analyze, predict."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import analysis, model, report
from .aspects import find_aspects
from .data import load_labeled, load_reviews

DEFAULT_TRAIN = Path("data/train.csv")
DEFAULT_REVIEWS = Path("data/reviews.csv")


def _print_validation(*reports) -> bool:
    ok = True
    for rep in reports:
        for line in rep.lines():
            print(line)
        ok = ok and rep.ok
    return ok


def cmd_validate(args: argparse.Namespace) -> int:
    print("[DATA] Проверяем схему, пустые значения, метки, дубликаты и баланс классов")
    _, train_rep = load_labeled(args.train)
    _, reviews_rep = load_reviews(args.reviews)
    ok = _print_validation(train_rep, reviews_rep)
    print(f"[DATA] Результат: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _check_quality(metrics: model.Metrics, min_f1: float) -> bool:
    print(
        f"[MODEL] holdout: accuracy={metrics.accuracy:.3f} macro-F1={metrics.macro_f1:.3f} "
        f"(train={metrics.train_size}, test={metrics.test_size})"
    )
    print(f"[MODEL] 5-fold CV macro-F1={metrics.cv_f1_mean:.3f} ± {metrics.cv_f1_std:.3f}")
    print(f"[MODEL] confusion (строки — факт {model.LABELS}): {metrics.confusion}")
    ok = metrics.cv_f1_mean >= min_f1 and metrics.macro_f1 >= min_f1
    verdict = "PASS" if ok else "FAIL"
    print(f"[MODEL] Порог macro-F1 >= {min_f1}: {verdict}")
    if not ok:
        print("[MODEL] Модель хуже порога: проверьте разметку train.csv и признаки")
    return ok


def cmd_evaluate(args: argparse.Namespace) -> int:
    examples, rep = load_labeled(args.train)
    if not _print_validation(rep):
        return 1
    print(f"[MODEL] Оцениваем модель на {args.train} ({len(examples)} примеров)")
    return 0 if _check_quality(model.evaluate(examples), args.min_f1) else 1


def cmd_analyze(args: argparse.Namespace) -> int:
    examples, train_rep = load_labeled(args.train)
    reviews, reviews_rep = load_reviews(args.reviews)
    if not _print_validation(train_rep, reviews_rep):
        print("[ANALYZE] Входные данные не прошли проверку, отчёт не создан")
        return 1

    metrics = model.evaluate(examples)
    if not _check_quality(metrics, args.min_f1):
        return 1

    pipe = model.train(examples)
    results = analysis.analyze_reviews(pipe, reviews)
    products = analysis.summarize_products(results)
    summary = report.build_summary(
        metrics=metrics.as_dict(),
        terms=model.top_terms(pipe),
        results=results,
        products=products,
        aspects=analysis.summarize_aspects(results),
        inputs={"train": str(args.train), "reviews": str(args.reviews)},
    )
    paths = report.write_outputs(args.out, summary, results)
    print(f"[ANALYZE] Обработано отзывов: {len(results)}, товаров: {len(products)}")
    for p in products:
        print(f"  {p.product}: {p.positive}/{p.total} позитивных — {p.verdict}")
    for path in paths:
        print(f"[ANALYZE] Записан {path}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    examples, rep = load_labeled(args.train)
    if not _print_validation(rep):
        return 1
    pipe = model.train(examples)
    for text, pred in zip(args.texts, model.predict(pipe, args.texts), strict=True):
        aspects = ", ".join(find_aspects(text)) or "—"
        print(f"{pred.label}\t{pred.confidence:.2f}\tаспекты: {aspects}\t{text}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reviewlens", description="Анализ тональности отзывов покупателей"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_train(p: argparse.ArgumentParser) -> None:
        p.add_argument("--train", type=Path, default=DEFAULT_TRAIN, help="размеченный CSV")

    p = sub.add_parser("validate", help="проверить входные CSV")
    add_train(p)
    p.add_argument("--reviews", type=Path, default=DEFAULT_REVIEWS)
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("evaluate", help="оценить качество модели")
    add_train(p)
    p.add_argument("--min-f1", type=float, default=0.8)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("analyze", help="полный анализ и отчёт")
    add_train(p)
    p.add_argument("--reviews", type=Path, default=DEFAULT_REVIEWS)
    p.add_argument("--out", type=Path, default=Path("dist"))
    p.add_argument("--min-f1", type=float, default=0.8)
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("predict", help="классифицировать тексты из аргументов")
    add_train(p)
    p.add_argument("texts", nargs="+")
    p.set_defaults(func=cmd_predict)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
