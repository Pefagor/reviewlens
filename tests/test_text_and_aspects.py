from reviewlens.aspects import find_aspects
from reviewlens.text import normalize, split_clauses, stem, tokenize


def test_normalize_lowercases_and_replaces_yo():
    assert normalize("  ЁЖИК Пришёл ") == "ежик пришел"


def test_stem_truncates_long_words_only():
    assert stem("доставка") == "достав"
    assert stem("звук") == "звук"


def test_tokenize_glues_negation_to_next_word():
    assert tokenize("Не работает") == ["не_работа"]
    # отрицание не «перепрыгивает» дальше одного слова
    assert tokenize("не работает совсем") == ["не_работа", "совсем"]


def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("Это и есть, звук!") == ["звук"]


def test_split_clauses_on_contrast_conjunction():
    assert split_clauses("Звук отличный, но доставка долгая") == [
        "Звук отличный",
        "доставка долгая",
    ]


def test_split_clauses_on_sentences():
    assert split_clauses("Хорошо. Плохо!  Нормально?") == ["Хорошо", "Плохо", "Нормально"]


def test_find_aspects_handles_word_forms():
    assert find_aspects("Курьер привёз вовремя") == ["доставка"]
    assert find_aspects("Цена завышена, качество так себе") == ["цена", "качество"]
    assert find_aspects("Упаковка мятая, продавец не ответил") == ["поддержка", "упаковка"]


def test_find_aspects_empty_for_unrelated_text():
    assert find_aspects("Просто хороший день") == []
