"""Few-shot prompt construction and strict label parsing."""
from __future__ import annotations

import re
from typing import Sequence

LABELS = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]


def build_prompt(question: str, examples: Sequence[dict[str, str]]) -> str:
    """Build a compact prompt containing only training demonstrations."""
    demonstrations = "\n".join(
        f"Question: {item['question']}\nSubject: {item['subject']}"
        for item in examples
    )
    return (
        "Classify the following mathematics problem into exactly one subject label. "
        f"Choose only from: {', '.join(LABELS)}. Return only the label.\n\n"
        f"Examples:\n{demonstrations}\n\n"
        f"Question: {question}\nSubject:"
    )


def parse_label(output: str, labels: Sequence[str] = LABELS) -> str:
    """Extract the longest exact known label from model output."""
    normalized = re.sub(r"[^a-z0-9]+", "_", output.lower()).strip("_")
    # Longest-first prevents 'algebra' being extracted from 'intermediate algebra'.
    for label in sorted(labels, key=len, reverse=True):
        pattern = rf"(?:^|_){re.escape(label)}(?:_|$)"
        if re.search(pattern, normalized):
            return label
    return "__invalid__"
