# BanglaKnight: prompt safety classification in Bangla

My system for [BanglaKnight](https://banglaknight.github.io), Shared Task 1 at BLP 2027 (NAACL 2027). Given a prompt meant for an LLM, it predicts how risky the prompt is: **Safe**, **Offensive**, **Harmful** or **Severe**.

The catch is that people write Bangla in several ways, and a filter that works on one can miss another. The task covers three:

- **Bangla** script
- **Romanized** Bangla, typed in Latin letters with no standard spelling
- **Code-mixed** Bangla with English, Hindi or Urdu

**Status:** development phase. The final test phase runs January 8–24, 2027.

## Results

**Best so far: 0.776 Defense Score on the CodaBench dev-test leaderboard**, from an average of five models.

![Defense Score by system on dev and CodaBench, and the final system's confusion matrix](assets/results.png)

| System | Dev | CodaBench dev-test |
|---|---|---|
| BanglaBERT (organizers' starter) | 0.694 | – |
| Gemma-2-9B, 4-bit QLoRA | 0.753 | 0.707 |
| Gemma-2-9B + new data | 0.754 | – |
| MuRIL-large | 0.778 | 0.717 |
| MuRIL + XLM-R | 0.784 | 0.724 |
| MuRIL-large + new data | 0.764 | 0.735 |
| Four models | 0.798 | 0.746 |
| Five models | 0.802 | 0.755 |
| All seven, Safe × 0.5 | 0.813 | 0.768 |
| Final five + MuRIL-large rerun, Safe × 0.5 | 0.808 | 0.770 |
| **Final five, Safe × 0.5** | **0.803** | **0.776** |
| Final five with the retrained Gemma, Safe × 0.5 | 0.805 | – |

A dash means I have no CodaBench score for that system.

**Defense Score** is the macro-F1 averaged over the three written forms, multiplied by (1 − the share of unsafe prompts called Safe). The final system lets 2.6% of unsafe dev prompts through as Safe, compared with 5.2% for the starter.

Dev scores run high: most models' best epochs and the Safe weight were chosen on dev, and dev is easier than dev-test. I also picked the final mix using its leaderboard score, so the hidden test set may score a little lower.

## How it works

```mermaid
flowchart LR
    P[One prompt, any script] --> E[MuRIL-large + new data]
    P --> O[MuRIL-large + new data, mixed forms]
    P --> X[XLM-R-large + new data, mixed forms]
    P --> F[MuRIL-large, 5 folds]
    P --> G[Gemma-2-9B, QLoRA]
    E --> A[Average the probabilities]
    O --> A
    X --> A
    F --> A
    G --> A
    A --> S[Halve the Safe probability]
    S --> L[Safe / Offensive / Harmful / Severe]
```

Each row is judged from its own text. Combining predictions across the three forms of a prompt is against the task rules.

## Adding public data

![MuRIL-base F1 by written form, with and without the public prompts](assets/new_data.png)

The organizers allow public datasets for training, so I built 21,499 extra prompts:

1. **Collect:** English prompts from SALAD-Bench, OR-Bench, ToxicChat and PKU-SafeRLHF.
2. **Translate:** to Bangla with NLLB-200. I checked 140 translations by hand and 137 kept their meaning. The check also exposed a pattern: the translator often turned "harmless" into "harmful", so those rows are dropped.
3. **Label:** a model trained on the task data scores each prompt, and each source category takes one label. Unclear categories are dropped.
4. **Rewrite:** a rule-based converter makes romanized versions, and word matching with multilingual BERT makes code-mixed ones.

With the new data, MuRIL-large rose from 0.717 to 0.735 on CodaBench. In a quick test with MuRIL-base, romanized text gained the most.

**Where the gain comes from:** about 12% of the harder dev prompts closely resemble one of the new prompts. Without those, the first MuRIL-base test gained about 0.007 instead of 0.022, which is within noise. Much of the benefit may be better coverage of the task's own sources.

## What I found

- **Dev can mislead.** The new data lowered MuRIL-large's dev score but raised its CodaBench score. Dev also preferred adding a sixth or seventh model, while CodaBench preferred the final five.
- **Dev is easier than the leaderboard set.** Templated product complaints, nearly all Safe, make up about 16% of dev prompts and 4% of dev-test. I compare models on a "hard dev" set without them.
- **The new data has a cost.** Retrained models separate the labels better but call more unsafe prompts Safe. Gemma's dev macro-F1 rose from 0.791 to 0.810, but its unsafe-called-Safe rate rose from 4.8% to 6.9%, so its Defense Score barely moved. Halving the Safe probability corrects for that.
- **Tokenization guided the model choice.** BanglaBERT's tokenizer can't read 3.9% of code-mixed tokens, while MuRIL's misses 0.04%. For the LLM, Gemma needs 76 tokens for an average Bangla-script prompt and Qwen3 needs 145.
- **Longer training didn't help.** MuRIL-base with class weights and 10 epochs peaked at epoch 3, then overfitted.
- **Harmful vs Severe is the hardest boundary**, and romanized text is the hardest form.

## Code

| File | What it does |
|---|---|
| [`notebooks/01_encoders.ipynb`](notebooks/01_encoders.ipynb) | Fine-tunes MuRIL-large or XLM-R-large |
| [`notebooks/02_gemma_qlora.ipynb`](notebooks/02_gemma_qlora.ipynb) | Fine-tunes Gemma-2-9B in 4-bit on one T4 |
| [`notebooks/03_muril_5fold.ipynb`](notebooks/03_muril_5fold.ipynb) | Trains MuRIL on five folds, grouped by prompt |
| [`notebooks/04_muril_base.ipynb`](notebooks/04_muril_base.ipynb) | Tests MuRIL-base with class weights, with outputs from the run |
| [`notebooks/05_external_data.ipynb`](notebooks/05_external_data.ipynb) | Collects and translates the public prompts |
| [`notebooks/06_label_external.ipynb`](notebooks/06_label_external.ipynb) | Labels the public prompts and tests whether they help |
| [`romanize.py`](romanize.py) | Converts Bangla script to everyday romanized spelling |
| [`notebooks/07_code_mixing.ipynb`](notebooks/07_code_mixing.ipynb) | Creates the code-mixed versions |
| [`notebooks/08_retrain_large.ipynb`](notebooks/08_retrain_large.ipynb) | Retrains MuRIL-large and XLM-R-large with the new data |
| [`notebooks/09_retrain_gemma.ipynb`](notebooks/09_retrain_gemma.ipynb) | Retrains Gemma-2-9B with the new data |
| [`ensemble.py`](ensemble.py) | Averages the models, scores them, writes the submission and the charts |

To reproduce the results:

1. Download `train.csv`, `dev.csv` and `devtest.csv` from the [data page](https://banglaknight.github.io/data/).
2. Run the notebooks in order on a T4 GPU (Colab or Kaggle), with `romanize.py` between 06 and 07. Run 01 and 08 once per model; the introduction to 08 explains the extra `muril_ext` run. `muril_orig` is a second MuRIL-large run on the task data only.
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
