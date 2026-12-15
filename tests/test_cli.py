import pandas as pd

from src.cli import _examples


def test_few_shot_examples_are_deterministic_and_unique():
    frame = pd.DataFrame([
        {"question": f"{label}-{i}", "subject": label}
        for label in ("algebra", "geometry", "number_theory")
        for i in range(5)
    ])
    first = _examples(frame, count=5, seed=19)
    second = _examples(frame, count=5, seed=19)
    assert first == second
    assert len(first) == 5
    assert len({row["question"] for row in first}) == 5


def test_few_shot_examples_handle_more_shots_than_rows():
    frame = pd.DataFrame([
        {"question": "q1", "subject": "algebra"},
        {"question": "q2", "subject": "geometry"},
    ])
    assert len(_examples(frame, count=10, seed=1)) == 2
