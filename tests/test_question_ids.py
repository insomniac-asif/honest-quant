"""Tests for question ID uniqueness during JSONL loading."""

from __future__ import annotations

import pytest

from honest_quant.dataset import load_questions


def test_load_questions_rejects_duplicate_ids():
    lines = [
        '{"id":"duplicate-id","type":"short","prompt":"First?","answer":"one"}',
        '{"id":"duplicate-id","type":"short","prompt":"Second?","answer":"two"}',
    ]

    with pytest.raises(ValueError, match="duplicate-id"):
        load_questions(lines)


def test_load_questions_preserves_distinct_ids_in_source_order():
    lines = [
        "# fictional questions",
        '{"id":"first-id","type":"short","prompt":"First?","answer":"one"}',
        "",
        '{"id":"second-id","type":"short","prompt":"Second?","answer":"two"}',
    ]

    questions = load_questions(lines)

    assert [question.id for question in questions] == ["first-id", "second-id"]
