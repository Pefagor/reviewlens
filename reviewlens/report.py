"""Формирование результатов: summary.json, predictions.csv, report.html, summary.md."""

from __future__ import annotations

import csv
import json
import os
from dataclasses import asdict
from datetime import UTC, datetime
from html import escape
from pathlib import Path

from .analysis import ProductSummary, ReviewResult

LABEL_RU = {"positive": "позитив", "negative": "негатив"}


def run_metadata() -> dict[str, str]:
    """Сведения о запуске: в CI берутся из переменных окружения GitHub Actions."""
    server = os.environ.get("GITHUB_SERVER_URL", "")
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    return {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "commit": os.environ.get("GITHUB_SHA", "local"),
        "run_id": run_id or "local",
        "run_url": f"{server}/{repo}/actions/runs/{run_id}" if run_id else "",
    }


def build_summary(
    *,
    metrics: dict,
    terms: dict[str, list[str]],
    results: list[ReviewResult],
    products: list[ProductSummary],
    aspects: dict[str, dict[str, int]],
    inputs: dict[str, str],
) -> dict:
    total = len(results)
    positive = sum(1 for r in results if r.label == "positive")
    worst = sorted((r for r in results if r.label == "negative"), key=lambda r: -r.confidence)[:5]
    return {
        "meta": run_metadata(),
        "inputs": inputs,
        "model": {"metrics": metrics, "top_terms": terms},
        "totals": {
            "reviews": total,
            "positive": positive,
            "negative": total - positive,
            "positive_share": round(positive / total, 4) if total else 0.0,
        },
        "products": [asdict(p) for p in products],
        "aspects": aspects,
        "attention": [
            {"id": r.id, "product": r.product, "text": r.text, "confidence": r.confidence}
            for r in worst
        ],
    }


def write_predictions(path: Path, results: list[ReviewResult]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "product", "label", "confidence", "aspects", "text"])
        for r in results:
            aspects = "; ".join(f"{a}:{LABEL_RU[lbl]}" for a, lbl in r.aspects.items())
            writer.writerow([r.id, r.product, r.label, r.confidence, aspects, r.text])


def _bar(share: float) -> str:
    pct = round(share * 100)
    return (
        f'<div class="bar"><div class="pos" style="width:{pct}%"></div></div>'
        f'<span class="pct">{pct}%</span>'
    )


def render_html(summary: dict, results: list[ReviewResult]) -> str:
    meta, totals, metrics = summary["meta"], summary["totals"], summary["model"]["metrics"]
    run_link = (
        f'<a href="{escape(meta["run_url"])}">запуск #{escape(meta["run_id"])}</a>'
        if meta["run_url"]
        else "локальный запуск"
    )
    product_rows = "".join(
        f"<tr><td>{escape(p['product'])}</td><td>{p['total']}</td>"
        f"<td>{_bar(p['positive_share'])}</td>"
        f'<td class="v-{escape(p["verdict"].split()[0])}">{escape(p["verdict"])}</td>'
        f"<td>{escape(', '.join(p['weak_aspects']) or '—')}</td></tr>"
        for p in summary["products"]
    )
    aspect_rows = "".join(
        f"<tr><td>{escape(a)}</td><td>{c['positive']}</td><td>{c['negative']}</td>"
        f"<td>{_bar(c['positive'] / (c['positive'] + c['negative']))}</td></tr>"
        for a, c in summary["aspects"].items()
        if c["positive"] + c["negative"]
    )
    attention = "".join(
        f"<li><b>{escape(a['product'])}</b> (#{escape(a['id'])}, "
        f"уверенность {a['confidence']:.0%}): {escape(a['text'])}</li>"
        for a in summary["attention"]
    )
    review_rows = "".join(
        f'<tr class="{r.label}"><td>{escape(r.id)}</td><td>{escape(r.product)}</td>'
        f"<td>{LABEL_RU[r.label]}</td><td>{r.confidence:.0%}</td>"
        f"<td>{escape(', '.join(f'{a}: {LABEL_RU[x]}' for a, x in r.aspects.items()))}</td>"
        f"<td>{escape(r.text)}</td></tr>"
        for r in results
    )
    terms = summary["model"]["top_terms"]
    cm = metrics["confusion"]
    return f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ReviewLens — отчёт по отзывам</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;
  color:#1f2328}}
h1{{margin-bottom:.2rem}} .muted{{color:#656d76}}
.cards{{display:flex;gap:1rem;flex-wrap:wrap;margin:1rem 0}}
.card{{border:1px solid #d0d7de;border-radius:8px;padding:.8rem 1.2rem;min-width:150px}}
.card b{{display:block;font-size:1.6rem}}
table{{border-collapse:collapse;width:100%;margin:.5rem 0 1.5rem}}
th,td{{border-bottom:1px solid #d0d7de;padding:.4rem .5rem;text-align:left;vertical-align:top}}
.bar{{display:inline-block;width:120px;height:10px;background:#f2b8b5;border-radius:5px;overflow:hidden;vertical-align:middle}}
.pos{{height:100%;background:#2da44e}} .pct{{margin-left:.4rem}}
.v-рекомендуем{{color:#1a7f37;font-weight:600}} .v-зона{{color:#cf222e;font-weight:600}}
.v-смешанные{{color:#9a6700;font-weight:600}}
tr.negative td:nth-child(3){{color:#cf222e}} tr.positive td:nth-child(3){{color:#1a7f37}}
code{{background:#f6f8fa;padding:0 .3rem;border-radius:4px}}
</style></head><body>
<h1>ReviewLens — отчёт по отзывам покупателей</h1>
<p class="muted">Сгенерировано {escape(meta["generated_at"])} · коммит
<code>{escape(meta["commit"][:7])}</code> · {run_link} · вход:
<code>{escape(summary["inputs"]["reviews"])}</code></p>

<div class="cards">
<div class="card">Отзывов<b>{totals["reviews"]}</b></div>
<div class="card">Позитивных<b>{totals["positive"]}</b></div>
<div class="card">Негативных<b>{totals["negative"]}</b></div>
<div class="card">Доля позитива<b>{totals["positive_share"]:.0%}</b></div>
<div class="card">F1 модели (CV)<b>{metrics["cv_f1_mean"]:.2f}</b></div>
</div>

<h2>Товары</h2>
<table><tr><th>Товар</th><th>Отзывов</th><th>Доля позитива</th><th>Вердикт</th>
<th>Слабые места</th></tr>{product_rows}</table>

<h2>Аспекты</h2>
<p class="muted">Тональность определяется для той части отзыва, где упомянут аспект
(«звук отличный, <u>но доставка долгая</u>»).</p>
<table><tr><th>Аспект</th><th>+</th><th>−</th><th>Доля позитива</th></tr>{aspect_rows}</table>

<h2>Требуют внимания</h2>
<ol>{attention or "<li>Негативных отзывов нет</li>"}</ol>

<h2>Модель</h2>
<p>TF-IDF (слова со склейкой отрицаний + символьные n-граммы) и логистическая регрессия,
обучено на <code>{escape(summary["inputs"]["train"])}</code>.
Отложенная выборка ({metrics["test_size"]} шт.): accuracy {metrics["accuracy"]:.2f},
macro-F1 {metrics["macro_f1"]:.2f}. 5-fold CV macro-F1:
{metrics["cv_f1_mean"]:.2f} ± {metrics["cv_f1_std"]:.2f}.</p>
<table><tr><th></th><th>предсказано: негатив</th><th>предсказано: позитив</th></tr>
<tr><th>факт: негатив</th><td>{cm[0][0]}</td><td>{cm[0][1]}</td></tr>
<tr><th>факт: позитив</th><td>{cm[1][0]}</td><td>{cm[1][1]}</td></tr></table>
<p><b>Признаки позитива:</b> {escape(", ".join(terms["positive"]))}<br>
<b>Признаки негатива:</b> {escape(", ".join(terms["negative"]))}</p>

<h2>Все отзывы</h2>
<table><tr><th>id</th><th>Товар</th><th>Тон</th><th>Увер.</th><th>Аспекты</th>
<th>Текст</th></tr>{review_rows}</table>
</body></html>
"""


def render_markdown(summary: dict) -> str:
    t, m = summary["totals"], summary["model"]["metrics"]
    lines = [
        "## ReviewLens: результат анализа",
        "",
        f"Отзывов: **{t['reviews']}**, позитивных **{t['positive']}**, "
        f"негативных **{t['negative']}** (доля позитива {t['positive_share']:.0%}).",
        f"Модель: holdout macro-F1 **{m['macro_f1']:.2f}**, "
        f"5-fold CV macro-F1 **{m['cv_f1_mean']:.2f} ± {m['cv_f1_std']:.2f}**.",
        "",
        "| Товар | Отзывов | Доля позитива | Вердикт | Слабые места |",
        "|---|---:|---:|---|---|",
    ]
    for p in summary["products"]:
        weak = ", ".join(p["weak_aspects"]) or "—"
        lines.append(
            f"| {p['product']} | {p['total']} | {p['positive_share']:.0%} "
            f"| {p['verdict']} | {weak} |"
        )
    lines += ["", "| Аспект | + | − |", "|---|---:|---:|"]
    for aspect, c in summary["aspects"].items():
        lines.append(f"| {aspect} | {c['positive']} | {c['negative']} |")
    return "\n".join(lines) + "\n"


def write_outputs(out_dir: Path, summary: dict, results: list[ReviewResult]) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": out_dir / "summary.json",
        "csv": out_dir / "predictions.csv",
        "html": out_dir / "index.html",
        "md": out_dir / "summary.md",
    }
    paths["json"].write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_predictions(paths["csv"], results)
    paths["html"].write_text(render_html(summary, results), encoding="utf-8")
    paths["md"].write_text(render_markdown(summary), encoding="utf-8")
    return list(paths.values())
