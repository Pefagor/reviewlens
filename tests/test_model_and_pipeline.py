"""Поведенческие тесты модели и сквозной тест всего сценария analyze."""

import csv
import json
from pathlib import Path

import pytest

from reviewlens import analysis, model
from reviewlens.cli import main
from reviewlens.data import Review, load_labeled

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def examples():
    examples, rep = load_labeled(REPO / "data/train.csv")
    assert rep.ok
    return examples


@pytest.fixture(scope="module")
def pipe(examples):
    return model.train(examples)


def test_model_meets_quality_threshold(examples):
    metrics = model.evaluate(examples)
    assert metrics.cv_f1_mean >= 0.8
    assert metrics.macro_f1 >= 0.8
    assert sum(map(sum, metrics.confusion)) == metrics.test_size


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Отличный товар, всем рекомендую", "positive"),
        ("Сломался на второй день, ужасное качество", "negative"),
        ("Курьер опоздал, коробка мятая", "negative"),
        ("Работает отлично, доставили быстро", "positive"),
    ],
)
def test_model_predicts_unseen_sentences(pipe, text, expected):
    (pred,) = model.predict(pipe, [text])
    assert pred.label == expected
    assert 0.5 <= pred.confidence <= 1.0


def test_predict_empty_list(pipe):
    assert model.predict(pipe, []) == []


def test_top_terms_are_class_specific(pipe):
    terms = model.top_terms(pipe, n=10)
    assert len(terms["positive"]) == len(terms["negative"]) == 10
    assert not set(terms["positive"]) & set(terms["negative"])


def test_aspect_sentiment_is_per_clause(pipe):
    review = Review(id="1", product="X", text="Звук отличный, но доставка ужасно долгая")
    (result,) = analysis.analyze_reviews(pipe, [review])
    assert result.aspects == {"доставка": "negative"}


def test_product_verdicts_and_weak_aspects():
    def r(label, aspects):
        return analysis.ReviewResult("1", "P", "t", label, 0.9, aspects)

    good = [r("positive", {}) for _ in range(8)] + [r("negative", {"цена": "negative"})] * 2
    bad = [r("negative", {"доставка": "negative"})] * 3
    for item in bad:
        item.product = "Q"
    summary = {s.product: s for s in analysis.summarize_products(good + bad)}
    assert summary["P"].verdict == "рекомендуем"
    assert summary["P"].weak_aspects == ["цена"]
    assert summary["Q"].verdict == "зона риска"
    assert analysis.verdict_for(0.5) == "смешанные отзывы"


def test_analyze_end_to_end(tmp_path, capsys):
    out = tmp_path / "dist"
    code = main(
        [
            "analyze",
            "--train",
            str(REPO / "data/train.csv"),
            "--reviews",
            str(REPO / "data/reviews.csv"),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    with (REPO / "data/reviews.csv").open(encoding="utf-8") as fh:
        source = list(csv.DictReader(fh))
    with (out / "predictions.csv").open(encoding="utf-8") as fh:
        predicted = list(csv.DictReader(fh))
    # каждый входной отзыв попал в результат ровно один раз
    assert [p["id"] for p in predicted] == [s["id"] for s in source]
    assert summary["totals"]["reviews"] == len(source)
    assert sum(p["total"] for p in summary["products"]) == len(source)
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html and "Наушники SoundAir" in html
    assert "## ReviewLens" in (out / "summary.md").read_text(encoding="utf-8")


def test_analyze_refuses_invalid_input(tmp_path, capsys):
    bad = tmp_path / "bad.csv"
    bad.write_text("id,text\n1,hi\n", encoding="utf-8")
    code = main(
        [
            "analyze",
            "--train",
            str(REPO / "data/train.csv"),
            "--reviews",
            str(bad),
            "--out",
            str(tmp_path / "dist"),
        ]
    )
    assert code == 1
    assert "отчёт не создан" in capsys.readouterr().out
    assert not (tmp_path / "dist").exists()


def test_html_escapes_user_text(pipe, tmp_path):
    from reviewlens import report

    reviews = [Review("1", "<b>X</b>", "<script>alert(1)</script> отлично")]
    results = analysis.analyze_reviews(pipe, reviews)
    summary = report.build_summary(
        metrics=model.Metrics(1, 1, 1, 0, [[1, 0], [0, 1]], 2, 2).as_dict(),
        terms={"positive": [], "negative": []},
        results=results,
        products=analysis.summarize_products(results),
        aspects=analysis.summarize_aspects(results),
        inputs={"train": "t", "reviews": "r"},
    )
    html = report.render_html(summary, results)
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
