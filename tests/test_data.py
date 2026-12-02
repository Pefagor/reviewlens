from pathlib import Path

from reviewlens.data import MIN_PER_CLASS, load_labeled, load_reviews

REPO = Path(__file__).resolve().parent.parent


def write(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def balanced_csv(n: int = MIN_PER_CLASS) -> str:
    rows = [f'"хорошо {i}",positive' for i in range(n)]
    rows += [f'"плохо {i}",negative' for i in range(n)]
    return "text,label\n" + "\n".join(rows) + "\n"


def test_repository_datasets_are_valid():
    _, train = load_labeled(REPO / "data/train.csv")
    _, reviews = load_reviews(REPO / "data/reviews.csv")
    assert train.ok, train.errors
    assert reviews.ok, reviews.errors


def test_missing_file_is_error(tmp_path):
    _, rep = load_labeled(tmp_path / "nope.csv")
    assert not rep.ok
    assert "не найден" in rep.errors[0]


def test_missing_column_is_error(tmp_path):
    path = write(tmp_path, "t.csv", "text\nпривет\n")
    _, rep = load_labeled(path)
    assert any("label" in e for e in rep.errors)


def test_empty_file_is_error(tmp_path):
    path = write(tmp_path, "t.csv", "text,label\n")
    _, rep = load_labeled(path)
    assert any("ни одной записи" in e for e in rep.errors)


def test_unknown_label_and_empty_text_reported_with_line(tmp_path):
    path = write(tmp_path, "t.csv", balanced_csv() + '"",positive\n"ok",neutral\n')
    examples, rep = load_labeled(path)
    assert len(examples) == 2 * MIN_PER_CLASS
    assert any("строка 22" in e and "пустой текст" in e for e in rep.errors)
    assert any("строка 23" in e and "neutral" in e for e in rep.errors)


def test_too_few_examples_per_class(tmp_path):
    path = write(tmp_path, "t.csv", "text,label\n" + '"a",positive\n' * 3 + '"b",negative\n')
    _, rep = load_labeled(path)
    assert any("positive" in e for e in rep.errors)
    assert any("negative" in e for e in rep.errors)


def test_duplicates_and_imbalance_are_warnings(tmp_path):
    rows = (
        balanced_csv()
        + '"хорошо 0",positive\n'
        + "".join(f'"ещё хорошо {i}",positive\n' for i in range(20))
    )
    _, rep = load_labeled(write(tmp_path, "t.csv", rows))
    assert rep.ok
    assert any("повторяющиеся" in w for w in rep.warnings)
    assert any("дисбаланс" in w for w in rep.warnings)


def test_reviews_duplicate_id_and_empty_text(tmp_path):
    content = "id,product,text\n1,A,хорошо\n1,A,плохо\n2,A,\n3,,норм\n"
    reviews, rep = load_reviews(write(tmp_path, "r.csv", content))
    assert [r.id for r in reviews] == ["1", "3"]
    assert reviews[1].product == "Без названия"
    assert any("повторяющийся id" in e for e in rep.errors)
    assert any("пустой текст" in e for e in rep.errors)
    assert any("не указан товар" in w for w in rep.warnings)
