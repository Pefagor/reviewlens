"""ML-модель тональности: TF-IDF (слова + символьные n-граммы) и логистическая регрессия."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from .data import LABELS, LabeledExample
from .text import normalize, tokenize

SEED = 42


@dataclass
class Metrics:
    accuracy: float
    macro_f1: float
    cv_f1_mean: float
    cv_f1_std: float
    confusion: list[list[int]]
    train_size: int
    test_size: int

    def as_dict(self) -> dict:
        return {
            "accuracy": round(self.accuracy, 4),
            "macro_f1": round(self.macro_f1, 4),
            "cv_f1_mean": round(self.cv_f1_mean, 4),
            "cv_f1_std": round(self.cv_f1_std, 4),
            "confusion": self.confusion,
            "labels": list(LABELS),
            "train_size": self.train_size,
            "test_size": self.test_size,
        }


@dataclass
class Prediction:
    label: str
    confidence: float


def build_pipeline() -> Pipeline:
    features = FeatureUnion(
        [
            (
                "words",
                TfidfVectorizer(
                    tokenizer=tokenize,
                    token_pattern=None,
                    lowercase=False,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            (
                "chars",
                TfidfVectorizer(
                    preprocessor=normalize,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    clf = LogisticRegression(C=5.0, max_iter=2000, class_weight="balanced")
    return Pipeline([("features", features), ("clf", clf)])


def train(examples: list[LabeledExample]) -> Pipeline:
    pipe = build_pipeline()
    pipe.fit([e.text for e in examples], [e.label for e in examples])
    return pipe


def evaluate(examples: list[LabeledExample], test_size: float = 0.25) -> Metrics:
    """Честная оценка: отложенная выборка + 5-кратная кросс-валидация."""
    texts = [e.text for e in examples]
    labels = [e.label for e in examples]
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, stratify=labels, random_state=SEED
    )
    pipe = build_pipeline().fit(x_train, y_train)
    y_pred = pipe.predict(x_test)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = cross_val_score(build_pipeline(), texts, labels, cv=cv, scoring="f1_macro")
    return Metrics(
        accuracy=float(accuracy_score(y_test, y_pred)),
        macro_f1=float(f1_score(y_test, y_pred, average="macro")),
        cv_f1_mean=float(np.mean(cv_scores)),
        cv_f1_std=float(np.std(cv_scores)),
        confusion=confusion_matrix(y_test, y_pred, labels=list(LABELS)).tolist(),
        train_size=len(x_train),
        test_size=len(x_test),
    )


def predict(pipe: Pipeline, texts: list[str]) -> list[Prediction]:
    if not texts:
        return []
    proba = pipe.predict_proba(texts)
    classes = list(pipe.classes_)
    result = []
    for row in proba:
        idx = int(np.argmax(row))
        result.append(Prediction(label=str(classes[idx]), confidence=float(row[idx])))
    return result


def top_terms(pipe: Pipeline, n: int = 12) -> dict[str, list[str]]:
    """Самые «весомые» словесные признаки для каждого класса — объяснимость модели."""
    union: FeatureUnion = pipe.named_steps["features"]
    words_vec: TfidfVectorizer = dict(union.transformer_list)["words"]
    names = words_vec.get_feature_names_out()
    coef = pipe.named_steps["clf"].coef_[0][: len(names)]
    positive_class = pipe.classes_[1]
    order = np.argsort(coef)
    neg = [str(names[i]) for i in order[:n]]
    pos = [str(names[i]) for i in order[::-1][:n]]
    if positive_class == "positive":
        return {"positive": pos, "negative": neg}
    return {"positive": neg, "negative": pos}
