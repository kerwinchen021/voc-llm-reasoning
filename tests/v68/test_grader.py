"""Unit tests for the answer grader used by every method (grader/voc_baseline/grading.py)."""
import pytest
from voc_baseline.grading import extract_answer, grade_answer


@pytest.mark.parametrize("text,gold,ok", [
    ("so the answer is \\boxed{8}", "8", True),
    ("\\boxed{8.0}", "8", True),
    ("\\boxed{1/2}", "0.5", True),
    ("\\boxed{7}", "8", False),
    ("first \\boxed{3} then \\boxed{8}", "8", True),          # the LAST box counts
    ("\\boxed{8", "8", False),                                # a truncated box is not an answer
])
def test_grade_answer(text, gold, ok):
    assert grade_answer(text, gold, "numeric_v2").correct is ok


def test_reasoning_numbers_are_not_mined():
    assert extract_answer("we add 3 and 5 to get a result") is None
