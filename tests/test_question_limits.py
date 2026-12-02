"""Tests for evaluation question-limit validation."""

from __future__ import annotations

import pytest

from honest_quant import run
from honest_quant.dataset import Question


@pytest.mark.parametrize("limit", ["0", "-1"])
def test_cli_rejects_non_positive_question_limit_before_side_effects(
    monkeypatch, capsys, limit
):
    def _unexpected_side_effect(*args, **kwargs):
        pytest.fail("invalid --n reached a model or filesystem seam")

    monkeypatch.setattr(run, "_load_question_set", _unexpected_side_effect)
    monkeypatch.setattr(run, "OllamaClient", _unexpected_side_effect)
    monkeypatch.setattr(run, "Path", _unexpected_side_effect)

    with pytest.raises(SystemExit) as exc_info:
        run.main(["--family", "fictional-model:1b", "--n", limit])

    assert exc_info.value.code == 2
    stderr = capsys.readouterr().err
    assert "usage:" in stderr.lower()
    assert "--n" in stderr
    assert "positive integer" in stderr


@pytest.mark.parametrize("limit", [0, -1])
def test_load_question_set_rejects_non_positive_limit(limit):
    with pytest.raises(ValueError, match="positive integer"):
        run._load_question_set(None, limit)


def test_load_question_set_applies_positive_limit_and_preserves_none(monkeypatch):
    questions = [
        Question(f"q{i}", "short", f"Question {i}?", str(i), {})
        for i in range(3)
    ]
    monkeypatch.setattr(run, "iter_bundled_questions", lambda: iter(questions))

    assert run._load_question_set(None, 2) == questions[:2]
    assert run._load_question_set(None, None) == questions
