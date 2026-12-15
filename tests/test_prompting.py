from src.prompting import LABELS, build_prompt, parse_label


def test_build_prompt_includes_examples_and_question():
    prompt = build_prompt("Find x.", [{"question": "2+2?", "subject": "algebra"}])
    assert "2+2?" in prompt
    assert "Find x." in prompt
    assert "algebra" in prompt


def test_parse_label_accepts_known_label():
    assert parse_label("The answer is geometry.") == "geometry"


def test_parse_label_rejects_unknown_text():
    assert parse_label("I cannot decide.") == "__invalid__"


def test_labels_are_unique():
    assert len(LABELS) == len(set(LABELS))
