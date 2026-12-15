# Fine-Tuning vs Prompting: A Small LLM Classification Experiment

A reproducible experiment comparing **few-shot prompting** with **LoRA fine-tuning** for classifying mathematical questions by subject using Qwen2.5-0.5B-Instruct.

The goal is to answer a practical engineering question:

> For a fixed educational classification task, when does adapting a model help enough to justify the extra training effort?

## What this project does

- Loads a small, public sample from the [Hendrycks MATH dataset](https://github.com/hendrycks/math).
- Predicts one of the dataset's mathematical subject labels from a question.
- Evaluates the same held-out examples with:
  1. Few-shot prompting using the base instruction model.
  2. The same base model with a LoRA adapter trained on the training split.
- Reports accuracy, macro F1, per-example inference latency, and transparent cost proxies.

**Scope note:** MATH is a benchmark of competition-level mathematics problems with subject categories. It is not a general dataset of everyday student questions, and its labels do not represent a calibrated difficulty scale. This first version deliberately evaluates subject classification only.

## Architecture

```text
Hendrycks MATH dataset
       |
 deterministic train / validation / test split
       |
       +--------------------+
       |                    |
 Few-shot prompting    LoRA fine-tuning
       |                    |
       +---------+----------+
                 |
        shared held-out test set
                 |
 accuracy / macro-F1 / latency / cost proxies
                 |
          comparison_results.csv
```

## Quick start (CPU-friendly evaluation)

Python 3.10+ is recommended.

```bash
git clone https://github.com/rishabh261996/finetuning-vs-prompting.git
cd finetuning-vs-prompting
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.cli --help
```

The first inference run downloads the model and dataset from Hugging Face.

## Google Colab: train the LoRA adapter

1. Open the project in Colab or clone it in a fresh notebook.
2. Set **Runtime → Change runtime type → T4 GPU** (or another supported CUDA GPU).
3. Run:

```bash
!git clone https://github.com/rishabh261996/finetuning-vs-prompting.git
%cd finetuning-vs-prompting
!pip install -r requirements-colab.txt
!python -m src.cli prepare-data --train-size 1000 --test-size 200
!python -m src.cli train --train-size 1000 --output-dir artifacts/lora-adapter
```

The training script uses a modest subset and sequence length so the experiment is practical on a Colab GPU. Adjust counts only after the first run succeeds.

## Run the comparison

After a LoRA adapter exists:

```bash
python -m src.cli compare \
  --adapter artifacts/lora-adapter \
  --test-size 100 \
  --output results/comparison_results.csv
```

For a prompting-only run (useful before training):

```bash
python -m src.cli evaluate-prompting --test-size 100
```

## Dataset and data leakage safeguards

The project uses `EleutherAI/hendrycks_math` through Hugging Face Datasets. It performs a deterministic stratified split from the public training split into train, validation, and test partitions. The official test split is not mixed into training. Few-shot examples are drawn only from the training partition and are not the evaluated test examples.

The CLI can cap each split for a quick experiment. Set a fixed seed to make the selection reproducible.

## Metrics and interpretation

| Metric | Meaning |
|---|---|
| Accuracy | Fraction of predictions exactly correct |
| Macro F1 | Unweighted mean F1 across subject classes |
| Mean latency | Average wall-clock time per example |
| P50 / P95 latency | Median / 95th percentile per-example latency |
| Cost proxy | Tokens processed and measured runtime; dollar cost is left blank unless you provide an actual hardware/provider rate |

The local GPU experiment does not have a universal dollar cost. The report records measured time and token counts rather than inventing a cloud price. A fair comparison should use the same device, test examples, generation limits, and prompt context where possible.

## CLI commands

- `prepare-data`: download and create deterministic CSV splits.
- `evaluate-prompting`: evaluate the base model with few-shot examples.
- `train`: train a LoRA adapter.
- `compare`: evaluate prompting and adapter models on the same test sample and write CSV/JSON metrics.
- `classify`: classify one question with prompting or a trained adapter.

See `python -m src.cli COMMAND --help` for options.

## Colab notebook

A guided notebook is provided at [notebooks/colab_finetune.ipynb](notebooks/colab_finetune.ipynb). It installs dependencies, prepares data and starts LoRA training.

## Project structure

```text
.
├── data/                  # small, clearly synthetic demo examples
├── notebooks/             # Google Colab walkthrough
├── results/               # generated evaluation reports
├── src/
│   ├── cli.py             # command-line interface
│   ├── data.py            # dataset loading and deterministic splits
│   ├── modeling.py        # model loading and prediction
│   ├── prompting.py       # few-shot prompt construction
│   ├── training.py        # LoRA training
│   └── evaluation.py      # metrics and result export
├── tests/
├── requirements.txt
└── requirements-colab.txt
```

## Limitations

- A 0.5B model may struggle with long mathematical problem statements; the task is classification, not solving the math.
- Results on a small subset are illustrative and should not be generalized to all educational content.
- Latency depends strongly on GPU/CPU, batch size, model download/cache state, and generation settings.
- Adapter training is a GPU workload; the Colab notebook is the recommended path.
- Few-shot prompting and LoRA are compared as practical approaches, not as a claim that one technique is always superior.

## Interview-ready explanation

1. **Problem:** classify an educational question into a mathematical subject.
2. **Baseline:** provide labeled examples in the prompt and ask the base model for one label.
3. **Adaptation:** train low-rank adapters while freezing the base model.
4. **Evaluation:** use exactly the same held-out examples and macro F1 as well as accuracy.
5. **Decision:** choose fine-tuning only when gains justify training, maintenance, and deployment complexity.

## References

- Hendrycks et al., [Measuring Mathematical Problem Solving With the MATH Dataset](https://arxiv.org/abs/2103.03874).
- [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
- [Hugging Face PEFT / LoRA documentation](https://huggingface.co/docs/peft/index).

## License

Code in this repository is released under the MIT License. The dataset and model remain subject to their respective upstream terms; consult their source pages before redistribution or commercial use.
