"""CLI entry point for data preparation, model training, and comparison."""
from __future__ import annotations

import argparse
import random

import pandas as pd

from .data import load_csv, prepare_splits
from .evaluation import evaluate_predictions, write_report
from .prompting import build_prompt, parse_label

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def _examples(train: pd.DataFrame, count: int, seed: int = 42) -> list[dict[str, str]]:
    """Return deterministic, approximately balanced few-shot demonstrations."""
    rng = random.Random(seed)
    grouped = [group.copy() for _, group in train.groupby("subject")]
    examples: list[dict[str, str]] = []
    while len(examples) < count and any(not group.empty for group in grouped):
        for group_index, group in enumerate(grouped):
            if not group.empty:
                row_position = rng.randrange(len(group))
                row_index = group.index[row_position]
                examples.append(group.loc[row_index, ["question", "subject"]].to_dict())
                grouped[group_index] = group.drop(index=row_index)
                if len(examples) >= count:
                    break
    return examples


def make_predictor(model, tokenizer, examples, adapter: bool = False):
    """Create a predictor using training examples for prompting only."""
    from .modeling import generate

    def predict(question: str):
        prompt = build_prompt(question, [] if adapter else examples)
        output, tokens = generate(model, tokenizer, prompt)
        return parse_label(output), tokens
    return predict


def command_prepare(args):
    paths = prepare_splits(
        train_size=args.train_size,
        validation_size=args.validation_size,
        test_size=args.test_size,
        seed=args.seed,
    )
    for name, path in paths.items():
        print(f"{name}: {path}")


def command_prompt(args):
    from .modeling import load_model

    train = load_csv("data/processed/train.csv")
    test = load_csv("data/processed/test.csv").head(args.test_size)
    examples = _examples(train, args.shots, args.seed)
    model, tokenizer = load_model(args.model)
    summary, details = evaluate_predictions(
        test, make_predictor(model, tokenizer, examples), "few_shot_prompting"
    )
    write_report([summary], {"prompting": details}, args.output)
    print(summary)


def command_train(args):
    from .training import train_lora

    train_lora(
        train_csv=args.train_csv,
        output_dir=args.output_dir,
        model_name=args.model,
        epochs=args.epochs,
        max_length=args.max_length,
    )


def command_compare(args):
    from .modeling import load_model

    train = load_csv("data/processed/train.csv")
    test = load_csv("data/processed/test.csv").head(args.test_size)
    examples = _examples(train, args.shots, args.seed)
    model, tokenizer = load_model(args.model)
    prompt_summary, prompt_detail = evaluate_predictions(
        test, make_predictor(model, tokenizer, examples), "few_shot_prompting"
    )
    del model
    adapter_model, adapter_tokenizer = load_model(args.model, args.adapter)
    adapter_summary, adapter_detail = evaluate_predictions(
        test,
        make_predictor(adapter_model, adapter_tokenizer, [], adapter=True),
        "lora_finetuned",
    )
    write_report(
        [prompt_summary, adapter_summary],
        {"prompting": prompt_detail, "lora": adapter_detail},
        args.output,
    )
    print(pd.DataFrame([prompt_summary, adapter_summary]).to_string(index=False))


def command_classify(args):
    from .modeling import generate, load_model

    model, tokenizer = load_model(args.model, args.adapter)
    examples = []
    if not args.adapter:
        train = load_csv("data/processed/train.csv")
        examples = _examples(train, args.shots, args.seed)
    prompt = build_prompt(args.question, examples)
    output, _ = generate(model, tokenizer, prompt)
    print(parse_label(output))


def build_parser():
    parser = argparse.ArgumentParser(
        description="Compare few-shot prompting with LoRA fine-tuning."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser(
        "prepare-data", help="Download and split the public MATH training data."
    )
    prepare.add_argument("--train-size", type=int, default=1000)
    prepare.add_argument("--validation-size", type=int, default=100)
    prepare.add_argument("--test-size", type=int, default=200)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.set_defaults(func=command_prepare)

    prompting = sub.add_parser(
        "evaluate-prompting", help="Evaluate the few-shot baseline."
    )
    prompting.add_argument("--test-size", type=int, default=100)
    prompting.add_argument("--shots", type=int, default=2)
    prompting.add_argument("--seed", type=int, default=42)
    prompting.add_argument("--model", default=DEFAULT_MODEL)
    prompting.add_argument("--output", default="results/prompting_results.csv")
    prompting.set_defaults(func=command_prompt)

    training = sub.add_parser("train", help="Train a LoRA adapter (CUDA GPU required).")
    training.add_argument("--train-csv", default="data/processed/train.csv")
    training.add_argument("--output-dir", default="artifacts/lora-adapter")
    training.add_argument("--model", default=DEFAULT_MODEL)
    training.add_argument("--epochs", type=int, default=2)
    training.add_argument("--max-length", type=int, default=512)
    training.set_defaults(func=command_train)

    compare = sub.add_parser(
        "compare", help="Evaluate prompting and a saved LoRA adapter."
    )
    compare.add_argument("--adapter", required=True)
    compare.add_argument("--test-size", type=int, default=100)
    compare.add_argument("--shots", type=int, default=2)
    compare.add_argument("--seed", type=int, default=42)
    compare.add_argument("--model", default=DEFAULT_MODEL)
    compare.add_argument("--output", default="results/comparison_results.csv")
    compare.set_defaults(func=command_compare)

    classify = sub.add_parser("classify", help="Classify one math question.")
    classify.add_argument("--question", required=True)
    classify.add_argument("--adapter", default=None)
    classify.add_argument("--shots", type=int, default=2)
    classify.add_argument("--seed", type=int, default=42)
    classify.add_argument("--model", default=DEFAULT_MODEL)
    classify.set_defaults(func=command_classify)
    return parser


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
