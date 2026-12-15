import pandas as pd
import pytest

from src.data import split_frame


def test_split_frame_is_deterministic_and_disjoint():
    frame = pd.DataFrame([
        {"question": f"{label}-{i}", "subject": label}
        for label in ("algebra", "geometry", "number_theory")
        for i in range(20)
    ])
    first = split_frame(frame, train_size=30, validation_size=10, test_size=20, seed=7)
    second = split_frame(frame, train_size=30, validation_size=10, test_size=20, seed=7)
    assert [part.question.tolist() for part in first] == [part.question.tolist() for part in second]
    sets = [set(part.question) for part in first]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])


def test_split_requires_multiple_classes():
    frame = pd.DataFrame([{"question": f"q{i}", "subject": "algebra"} for i in range(10)])
    with pytest.raises(ValueError):
        split_frame(frame)
