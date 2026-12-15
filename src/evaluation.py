"""Shared evaluation metrics and report writers."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score


def evaluate_predictions(
    frame: pd.DataFrame,
    predict: Callable[[str], tuple[str, int]],
    method: str,
) -> tuple[dict, pd.DataFrame]:
    """Evaluate a predictor on a frame and capture per-example latency/tokens."""
    rows = []
    for row in frame.itertuples(index=False):
        start = time.perf_counter()
        prediction, generated_tokens = predict(row.question)
        elapsed = time.perf_counter() - start
        rows.append({
            "question": row.question,
            "true_label": row.subject,
            "predicted_label": prediction,
            "correct": prediction == row.subject,
            "latency_seconds": elapsed,
            "generated_tokens": generated_tokens,
        })
    detail = pd.DataFrame(rows)
    labels = sorted(set(detail["true_label"]) | set(detail["predicted_label"]))
    summary = {
        "method": method,
        "examples": int(len(detail)),
        "accuracy": float(accuracy_score(detail.true_label, detail.predicted_label)),
        "macro_f1": float(f1_score(detail.true_label, detail.predicted_label, labels=labels, average="macro", zero_division=0)),
        "mean_latency_seconds": float(detail.latency_seconds.mean()),
        "p50_latency_seconds": float(detail.latency_seconds.quantile(0.50)),
        "p95_latency_seconds": float(detail.latency_seconds.quantile(0.95)),
        "total_generated_tokens": int(detail.generated_tokens.sum()),
        "cost_usd": None,
    }
    return summary, detail


def write_report(summaries: list[dict], details: dict[str, pd.DataFrame], output: str | Path) -> None:
    """Write a summary CSV, detail CSV, and JSON report."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(output, index=False)
    for name, frame in details.items():
        frame.to_csv(output.with_name(f"{output.stem}_{name}_details.csv"), index=False)
    output.with_suffix(".json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
