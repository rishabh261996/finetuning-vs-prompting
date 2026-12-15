"""Dataset loading, normalization, and deterministic train/validation/test splits."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

DATASET_NAME = "EleutherAI/hendrycks_math"
SUBJECTS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)


def normalize_subject(value: str) -> str:
    """Normalize the source subject label for consistent classification."""
    return value.strip().lower().replace(" ", "_")


def load_math_frame(limit: int | None = None, seed: int = 42) -> pd.DataFrame:
    """Load MATH train records and return question/subject rows.

    The Hugging Face dataset has subject/config partitions. Each partition is
    loaded independently, then concatenated so the label is explicit.
    """
    frames: list[pd.DataFrame] = []
    for subject in SUBJECTS:
        try:
            dataset = load_dataset(DATASET_NAME, subject, split="train")
        except Exception as exc:  # pragma: no cover - network/provider dependent
            raise RuntimeError(
                f"Could not load dataset config '{subject}' from {DATASET_NAME}. "
                "Check internet access and the dataset's current Hugging Face card."
            ) from exc
        frame = dataset.to_pandas()
        if "problem" not in frame.columns:
            raise ValueError(f"Expected 'problem' column in config {subject}")
        frame["subject"] = normalize_subject(subject)
        frames.append(frame[["problem", "subject"]].rename(columns={"problem": "question"}))
    data = pd.concat(frames, ignore_index=True).dropna()
    data["question"] = data["question"].astype(str).str.strip()
    data = data[data["question"].ne("")]
    if limit is not None and limit < len(data):
        data = data.sample(n=limit, random_state=seed)
    return data.reset_index(drop=True)


def split_frame(
    frame: pd.DataFrame,
    train_size: int = 1000,
    validation_size: int = 100,
    test_size: int = 200,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create a deterministic, stratified split from the downloaded train data."""
    required = {"question", "subject"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Input data must contain columns: {sorted(required)}")
    data = frame.dropna(subset=["question", "subject"]).copy()
    counts = data["subject"].value_counts()
    eligible = counts[counts >= 3].index
    data = data[data["subject"].isin(eligible)]
    if data["subject"].nunique() < 2:
        raise ValueError("At least two subject classes with three examples each are required.")

    total = train_size + validation_size + test_size
    if len(data) < total:
        total = len(data)
        train_size = max(1, int(total * 0.75))
        validation_size = max(1, int(total * 0.10))
        test_size = total - train_size - validation_size

    # Sample one fixed subset first, then stratify to avoid silently using
    # more downloaded examples than the experiment budget.
    data = data.sample(n=total, random_state=seed)
    train, remainder = train_test_split(
        data,
        train_size=train_size,
        random_state=seed,
        stratify=data["subject"],
    )
    validation, test = train_test_split(
        remainder,
        test_size=test_size,
        random_state=seed,
        stratify=remainder["subject"],
    )
    return train.reset_index(drop=True), validation.reset_index(drop=True), test.reset_index(drop=True)


def prepare_splits(
    output_dir: str | Path = "data/processed",
    train_size: int = 1000,
    validation_size: int = 100,
    test_size: int = 200,
    seed: int = 42,
) -> dict[str, Path]:
    """Download and persist dataset splits as CSV."""
    frame = load_math_frame(limit=train_size + validation_size + test_size, seed=seed)
    train, validation, test = split_frame(frame, train_size, validation_size, test_size, seed)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, part in (("train", train), ("validation", validation), ("test", test)):
        path = out / f"{name}.csv"
        part.to_csv(path, index=False)
        paths[name] = path
    return paths


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a previously prepared split and validate its columns."""
    frame = pd.read_csv(path)
    if not {"question", "subject"}.issubset(frame.columns):
        raise ValueError(f"{path} must contain question and subject columns")
    return frame.dropna(subset=["question", "subject"]).reset_index(drop=True)
