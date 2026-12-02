"""Нормализация и токенизация русских отзывов."""

from __future__ import annotations

import re

_WORD_RE = re.compile(r"[а-яa-z0-9]+(?:-[а-яa-z0-9]+)*")
_CLAUSE_SPLIT_RE = re.compile(r"[.!?;]+|,\s*(?:но|а|однако|зато)\s+|\s+(?:но|однако|зато)\s+")
NEGATIONS = frozenset({"не", "нет", "ни", "без"})

# Короткий список стоп-слов: убираем служебные слова, но оставляем
# отрицания и оценочные наречия («очень», «совсем»), они несут смысл.
STOPWORDS = frozenset(
    {
        "и", "в", "во", "на", "с", "со", "за", "по", "у", "к", "из", "о", "об",
        "от", "до", "для", "что", "это", "как", "так", "же", "уже", "бы", "ли",
        "я", "мы", "он", "она", "они", "его", "ее", "их", "мне", "меня", "все",
        "всё", "был", "была", "было", "были", "есть", "даже", "еще", "ещё",
    }
)  # fmt: skip


def normalize(text: str) -> str:
    """Приводит текст к нижнему регистру и заменяет «ё» на «е»."""
    return text.lower().replace("ё", "е").strip()


def stem(word: str, max_len: int = 6) -> str:
    """Грубый стемминг: обрезка длинных слов до префикса.

    Для небольшой модели этого достаточно, чтобы «доставка», «доставили»
    и «доставку» считались одним признаком.
    """
    return word if len(word) <= max_len else word[:max_len]


def tokenize(text: str) -> list[str]:
    """Возвращает список стеммированных токенов с учётом отрицаний.

    Отрицание склеивается со следующим словом: «не работает» → «не_работа».
    """
    words = [w for w in _WORD_RE.findall(normalize(text))]
    tokens: list[str] = []
    negate = False
    for word in words:
        if word in NEGATIONS:
            negate = True
            continue
        if word in STOPWORDS:
            continue
        token = stem(word)
        if negate:
            token = f"не_{token}"
            negate = False
        tokens.append(token)
    return tokens


def split_clauses(text: str) -> list[str]:
    """Делит отзыв на смысловые части по точкам и противительным союзам.

    «Звук отличный, но доставка долгая» → ["Звук отличный", "доставка долгая"].
    """
    parts = _CLAUSE_SPLIT_RE.split(text)
    return [p.strip(" ,") for p in parts if p and p.strip(" ,")]
