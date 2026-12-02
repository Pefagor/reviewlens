"""Проверка обязательной документации сдачи.

- README.md, SUBMISSION.md, AI_MODELS.md существуют;
- в AI_MODELS.md указан статус и таблица моделей без шаблонных строк;
- в SUBMISSION.md не осталось незаполненных TODO.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def check() -> list[str]:
    problems = []
    for name in ("README.md", "SUBMISSION.md", "AI_MODELS.md"):
        if not (ROOT / name).is_file():
            problems.append(f"нет файла {name}")
    if problems:
        return problems

    ai = (ROOT / "AI_MODELS.md").read_text(encoding="utf-8")
    match = re.search(r"^\*\*Статус:\*\*\s*(.+?)\s*$", ai, re.MULTILINE)
    status = match.group(1).strip() if match else ""
    if status not in {"ИСПОЛЬЗОВАЛ", "НЕ ИСПОЛЬЗОВАЛ"}:
        problems.append("AI_MODELS.md: статус должен быть ИСПОЛЬЗОВАЛ или НЕ ИСПОЛЬЗОВАЛ")
    if "ЗАПОЛНИТЬ" in ai:
        problems.append("AI_MODELS.md: осталась шаблонная строка ЗАПОЛНИТЬ")
    rows = [line for line in ai.splitlines() if line.startswith("|")]
    if status == "ИСПОЛЬЗОВАЛ" and len(rows) < 3:
        problems.append("AI_MODELS.md: таблица моделей пуста")

    submission = (ROOT / "SUBMISSION.md").read_text(encoding="utf-8")
    todo_lines = [i for i, line in enumerate(submission.splitlines(), 1) if "TODO" in line]
    if todo_lines:
        problems.append(f"SUBMISSION.md: незаполненные TODO в строках {todo_lines}")
    return problems


def main() -> int:
    print("[DOCS] Проверяем README.md, SUBMISSION.md, AI_MODELS.md")
    problems = check()
    for p in problems:
        print(f"[DOCS] ERROR: {p}")
    print(f"[DOCS] Результат: {'FAIL' if problems else 'PASS'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
