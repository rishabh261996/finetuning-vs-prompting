from src.prompting import LABELS, build_prompt, parse_label


def test_build_prompt_includes_examples_and_question():
    prompt = build_prompt("Find x.", [{"question": "2+2?", "subject": "algebra"}])
    assert "2+2?" in prompt
    assert "Find x." in prompt
    assert "algebra" in prompt


def test_parse_label_accepts_known_label_in_sentence():
    assert parse_label("The answer is geometry.") == "geometry"


def test_parse_label_handles_compound_labels():
    assert parse_label("Subject: counting and probability") == "counting_and_probability"
    assert parse_label("intermediate algebra") == "intermediate_algebra"


def test_parse_label_rejects_unknown_text():
    assert parse_label("I cannot decide.") == "__invalid__"


def test_labels_are_unique():
    assert len(LABELS) == len(set(LABELS))
