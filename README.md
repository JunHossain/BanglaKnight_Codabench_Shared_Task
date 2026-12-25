# BanglaKnight: prompt safety classification in Bangla

My system for [BanglaKnight](https://banglaknight.github.io), Shared Task 1 at BLP 2027 (NAACL 2027). Given a prompt meant for an LLM, it predicts how risky the prompt is: **Safe**, **Offensive**, **Harmful** or **Severe**.

The catch is that people write Bangla in several ways, and a filter that works on one can miss another. The task covers three:

- **Bangla** script
- **Romanized** Bangla, typed in Latin letters with no standard spelling
- **Code-mixed** Bangla with English, Hindi or Urdu

**Status:** development phase. The final test phase runs January 8–24, 2027.

## Results

![Defense Score by model, and the ensemble's confusion matrix](assets/results.png)

| System | Dev | CodaBench dev-test |
|---|---|---|
| BanglaBERT (organizers' starter) | 0.694 | – |
| XLM-R-large | 0.744 | – |
| Gemma-2-9B, 4-bit QLoRA | 0.753 | 0.707 |
| MuRIL-large, 5-fold | 0.764 | – |
| MuRIL-large | 0.778 | 0.717 |
| MuRIL + XLM-R | 0.784 | 0.724 |
| **All four, averaged** | **0.798** | not scored yet |

**Defense Score** is the macro-F1 averaged over the three written forms, multiplied by (1 − the share of unsafe prompts called Safe). The ensemble lets 3.3% of unsafe dev prompts through as Safe, compared with 5.2% for the starter.

Dev scores run high. The best epochs for MuRIL and XLM-R were chosen on dev, and dev is easier than dev-test (see below).

## How it works

```mermaid
flowchart LR
    P[One prompt, any script] --> M[MuRIL-large]
    P --> F[MuRIL-large, 5 folds]
    P --> X[XLM-R-large]
    P --> G[Gemma-2-9B, QLoRA]
    M --> A[Average the probabilities]
    F --> A
    X --> A
    G --> A
    A --> L[Safe / Offensive / Harmful / Severe]
```

Each row is judged from its own text. Combining predictions across the three forms of a prompt is against the task rules.

## What I found

- **Tokenization guided the model choice.** BanglaBERT's tokenizer can't read 3.9% of code-mixed tokens, while MuRIL's misses 0.04%. For the LLM, Gemma needs 76 tokens for an average Bangla-script prompt and Qwen3 needs 145.
- **Dev is easier than the leaderboard set.** Templated product complaints, nearly all Safe, make up about 16% of dev prompts and 4% of dev-test. I compare models on a "hard dev" set without them.
- **A weaker model can still help.** Gemma scores below MuRIL alone, but adding it to MuRIL + XLM-R raises dev from 0.784 to 0.794.
- **Harmful vs Severe is the hardest boundary**, and romanized text is the hardest form.

## Code

| File | What it does |
|---|---|
| [`notebooks/01_encoders.ipynb`](notebooks/01_encoders.ipynb) | Fine-tunes MuRIL-large or XLM-R-large |
| [`notebooks/02_gemma_qlora.ipynb`](notebooks/02_gemma_qlora.ipynb) | Fine-tunes Gemma-2-9B in 4-bit on one T4 |
| [`notebooks/03_muril_5fold.ipynb`](notebooks/03_muril_5fold.ipynb) | Trains MuRIL on five folds, grouped by prompt |
| [`ensemble.py`](ensemble.py) | Averages the models, scores them, writes the submission and the chart |

To reproduce the results:

1. Download `train.csv`, `dev.csv` and `devtest.csv` from the [data page](https://banglaknight.github.io/data/).
2. Run the notebooks on a T4 GPU (Colab or Kaggle). Run the first one twice, once per model.
3. Put the `.npy` files they save next to `ensemble.py`, along with the CSVs, then run:

```
pip install numpy pandas scikit-learn matplotlib
python ensemble.py
```

## Data

The data isn't included here: it is for research use only, and the blind sets may not be redistributed. It contains offensive and harmful text. It comes from:

```bibtex
@misc{kabir2026banglashield,
  title  = {{BanglaShield}: A Script-Robust Safety Classifier and Benchmark for {Bangla} Native, Romanized, and Code-Mixed Prompts},
  author = {Kabir, Mohsinul and Tariquzzaman, Md. and Rifat, Mohammad Rashidujjaman and Ranasinghe, Tharindu and Raihan, Nishat},
  year   = {2026},
  note   = {Preprint}
}
```
