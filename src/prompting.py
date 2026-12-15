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
    """Extract a known label from model output; return '__invalid__' if absent."""
    normalized = output.lower().strip().replace(" ", "_")
    for label in labels:
        if re.search(rf"(?<![a-z_]){re.escape(label)}(?![a-z_])", normalized):
            return label
    return "__invalid__"
