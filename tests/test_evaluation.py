import pandas as pd

from src.evaluation import evaluate_predictions


def test_evaluation_computes_metrics_and_latency():
    frame = pd.DataFrame([
        {"question": "q1", "subject": "algebra"},
        {"question": "q2", "subject": "geometry"},
    ])

    def predict(question):
        return ("algebra" if question == "q1" else "geometry", 2)

    summary, details = evaluate_predictions(frame, predict, "dummy")
    assert summary["accuracy"] == 1.0
    assert summary["macro_f1"] == 1.0
    assert summary["examples"] == 2
    assert len(details) == 2
