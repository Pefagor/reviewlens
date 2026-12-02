"""Загрузка и проверка входных CSV-файлов."""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

LABELS = ("negative", "positive")
MIN_PER_CLASS = 10
MIN_MINORITY_SHARE = 0.3


@dataclass
class LabeledExample:
    text: str
    label: str


@dataclass
class Review:
    id: str
    product: str
    text: str


@dataclass
class ValidationReport:
    """Результат проверки файла: ошибки блокируют анализ, предупреждения — нет."""

    source: str
    rows: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def lines(self) -> list[str]:
        status = "OK" if self.ok else "FAIL"
        out = [f"[{status}] {self.source}: строк {self.rows}"]
        out += [f"  ERROR: {e}" for e in self.errors]
        out += [f"  WARNING: {w}" for w in self.warnings]
        return out


def _read_rows(path: Path, required: tuple[str, ...], report: ValidationReport):
    if not path.is_file():
        report.errors.append(f"файл не найден: {path}")
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        columns = reader.fieldnames or []
        missing = [c for c in required if c not in columns]
        if missing:
            report.errors.append(f"нет обязательных колонок: {', '.join(missing)}")
            return []
        rows = list(reader)
    report.rows = len(rows)
    if not rows:
        report.errors.append("файл не содержит ни одной записи")
    return rows


def load_labeled(path: Path) -> tuple[list[LabeledExample], ValidationReport]:
    """Читает размеченный датасет (text,label) и проверяет его пригодность."""
    report = ValidationReport(source=str(path))
    rows = _read_rows(path, ("text", "label"), report)
    examples: list[LabeledExample] = []
    for line_no, row in enumerate(rows, start=2):
        text = (row.get("text") or "").strip()
        label = (row.get("label") or "").strip()
        if not text:
            report.errors.append(f"строка {line_no}: пустой текст")
            continue
        if label not in LABELS:
            report.errors.append(
                f"строка {line_no}: неизвестная метка {label!r}, ожидается {LABELS}"
            )
            continue
        examples.append(LabeledExample(text=text, label=label))

    duplicates = [t for t, n in Counter(e.text for e in examples).items() if n > 1]
    if duplicates:
        report.warnings.append(f"повторяющиеся тексты: {len(duplicates)}")

    counts = Counter(e.label for e in examples)
    if examples:
        for label in LABELS:
            if counts[label] < MIN_PER_CLASS:
                report.errors.append(
                    f"класс {label!r}: {counts[label]} примеров, нужно не меньше {MIN_PER_CLASS}"
                )
        minority = min(counts[label] for label in LABELS) / len(examples)
        if minority < MIN_MINORITY_SHARE:
            report.warnings.append(f"дисбаланс классов: {dict(counts)}")
    return examples, report


def load_reviews(path: Path) -> tuple[list[Review], ValidationReport]:
    """Читает отзывы для анализа (id,product,text)."""
    report = ValidationReport(source=str(path))
    rows = _read_rows(path, ("id", "product", "text"), report)
    reviews: list[Review] = []
    seen: set[str] = set()
    for line_no, row in enumerate(rows, start=2):
        rid = (row.get("id") or "").strip()
        product = (row.get("product") or "").strip()
        text = (row.get("text") or "").strip()
        if not rid:
            report.errors.append(f"строка {line_no}: пустой id")
            continue
        if rid in seen:
            report.errors.append(f"строка {line_no}: повторяющийся id {rid!r}")
            continue
        seen.add(rid)
        if not text:
            report.errors.append(f"строка {line_no}: пустой текст отзыва id={rid}")
            continue
        if not product:
            report.warnings.append(f"строка {line_no}: не указан товар, id={rid}")
            product = "Без названия"
        reviews.append(Review(id=rid, product=product, text=text))
    return reviews, report
