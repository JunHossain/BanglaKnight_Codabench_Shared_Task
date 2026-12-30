"""Average the saved model probabilities, score them on dev, write the submission zip and the README charts.

Needs dev.csv, devtest.csv and the {model}_dev.npy / {model}_blind.npy files the notebooks save.
"""
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix, f1_score

FORMS = ['bangla', 'romanized', 'codemixed']
LABELS = ['Safe', 'Offensive', 'Harmful', 'Severe']
SAFE_WEIGHT = 0.5  # tuned on dev: the retrained models call too many unsafe prompts Safe
FIVE = ['gemma', 'muril5', 'muril_ext', 'xlmr_one', 'muril_one']
SYSTEMS = {  # name: (models to average, weight on the Safe probability)
    'MuRIL-base': (['muril_base'], 1),
    'XLM-R-large': (['xlmr'], 1),
    'XLM-R-large + new data': (['xlmr_one'], 1),
    'MuRIL-large, 5-fold': (['muril5'], 1),
    'Gemma-2-9B (QLoRA)': (['gemma'], 1),
    'Gemma-2-9B + new data': (['gemma_one'], 1),
    'MuRIL-large': (['muril'], 1),
    'MuRIL + XLM-R': (['muril', 'xlmr'], 1),
    'MuRIL-large + new data': (['muril_ext'], 1),
    'Four models': (['gemma', 'muril', 'xlmr', 'muril5'], 1),
    'Five models': (['gemma', 'muril', 'xlmr', 'muril5', 'muril_ext'], 1),
    'All seven, Safe × 0.5': (FIVE + ['muril', 'xlmr'], SAFE_WEIGHT),
    'Final five + MuRIL-large rerun': (FIVE + ['muril_orig'], SAFE_WEIGHT),
    'Final five, Safe × 0.5': (FIVE, SAFE_WEIGHT),
    'Final five, retrained Gemma': (['gemma_one'] + FIVE[1:], SAFE_WEIGHT),  # no CodaBench score yet
}
FINAL = 'Final five, Safe × 0.5'
STARTER = 'BanglaBERT (starter)'
STARTER_DEV = 0.6937  # organizers' BanglaBERT notebook
CODABENCH = {  # dev-test leaderboard
    'Gemma-2-9B (QLoRA)': 0.7067, 'MuRIL-large': 0.7166, 'MuRIL + XLM-R': 0.7239, 'MuRIL-large + new data': 0.7353,
    'Four models': 0.7463, 'Five models': 0.7553, 'All seven, Safe × 0.5': 0.7685,
    'Final five + MuRIL-large rerun': 0.7704, 'Final five, Safe × 0.5': 0.7757}
INK, MUTED, BLUE, ORANGE, SURFACE = '#0b0b0b', '#52514e', '#2a78d6', '#eb6834', '#fcfcfb'


def defense_score(df, pred):
    y, form, pred = df.label.values, df.form.values, np.asarray(pred)
    f1 = {f: f1_score(y[form == f], pred[form == f], labels=[0, 1, 2, 3],
                      average='macro', zero_division=0) for f in FORMS}
    avg = np.mean(list(f1.values()))
    usr = (pred[y > 0] == 0).mean()
    return {**f1, 'avg_f1': avg, 'usr': usr, 'score': avg * (1 - usr)}


def predict(system, split):
    # Same row, different models. The rules forbid combining the three forms of a prompt.
    models, safe_weight = SYSTEMS[system]
    probs = np.mean([np.load(f'{m}_{split}.npy') for m in models], axis=0)
    probs[:, 0] *= safe_weight
    return probs.argmax(1)


def dots(ax, names, blue, orange, blue_label, orange_label, blue_side, title):
    """One row per name; blue and orange map names to values."""
    for values, color, marker, label, side in [(blue, BLUE, 'o', blue_label, blue_side),
                                               (orange, ORANGE, 'D', orange_label, -blue_side)]:
        ax.scatter(list(values.values()), [names.index(n) for n in values], s=80, color=color, marker=marker, label=label, zorder=3)
        for name, value in values.items():
            ax.annotate(f'{value:.3f}', (value, names.index(name)), (9 * side, 0), textcoords='offset points',
                        va='center', ha='left' if side > 0 else 'right')
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.margins(x=0.15)
    ax.set_facecolor(SURFACE)
    ax.grid(axis='x', color='#e4e3df', linewidth=0.8)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(title, loc='left', fontweight='bold', pad=30)
    ax.legend(loc='lower left', bbox_to_anchor=(-0.01, 1.0), ncols=2, frameon=False)


def draw_results(scores, matrix, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.4), width_ratios=[1.5, 1], facecolor=SURFACE)
    names = [STARTER] + list(CODABENCH)
    dots(left, names, {n: scores[n] for n in names}, CODABENCH, 'Dev set', 'CodaBench dev-test', 1,
         'Defense Score (higher is better)')

    right.imshow(matrix, cmap=LinearSegmentedColormap.from_list('blue', [SURFACE, BLUE, '#0d366b']), vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            right.text(j, i, f'{matrix[i, j]:.0%}', ha='center', va='center',
                       color='white' if matrix[i, j] > 0.45 else INK)
    right.set_xticks(range(4), LABELS)
    right.set_yticks(range(4), LABELS)
    right.tick_params(length=0)
    right.spines[:].set_visible(False)
    right.set_xlabel('Predicted')
    right.set_ylabel('True label')
    right.set_title('Final five on dev', loc='left', fontweight='bold', pad=30)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def draw_new_data(dev, path):
    before, after = (defense_score(dev, np.load(f'exp_{run}_dev.npy').argmax(1)) for run in ['base', 'one'])
    rows = {'Code-mixed': 'codemixed', 'Romanized': 'romanized', 'Bangla script': 'bangla'}
    fig, ax = plt.subplots(figsize=(9, 3.2), facecolor=SURFACE)
    dots(ax, list(rows), {n: before[k] for n, k in rows.items()}, {n: after[k] for n, k in rows.items()},
         'Task data only', 'With 21,499 public prompts', -1, 'MuRIL-base macro-F1 on dev, by written form')
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    return before, after


def main():
    dev, blind = pd.read_csv('dev.csv'), pd.read_csv('devtest.csv')
    assert defense_score(dev, dev.label)['score'] == 1
    assert defense_score(dev, np.zeros(len(dev)))['score'] == 0
    plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': MUTED,
                         'xtick.color': MUTED, 'ytick.color': INK})

    scores = {STARTER: STARTER_DEV}
    for name in SYSTEMS:
        result = defense_score(dev, predict(name, 'dev'))
        scores[name] = result['score']
        print(f'{name:30}', {k: round(float(v), 4) for k, v in result.items()})

    sub = pd.DataFrame({'id': blind.id, 'label': predict(FINAL, 'blind')})
    assert len(sub) == len(blind) and sub.id.is_unique
    with zipfile.ZipFile('ensemble.zip', 'w') as z:
        z.writestr('predictions.csv', sub.to_csv(index=False))

    draw_results(scores, confusion_matrix(dev.label, predict(FINAL, 'dev'), normalize='true'), 'assets/results.png')
    for name, result in zip(['base', 'one'], draw_new_data(dev, 'assets/new_data.png')):
        print(f'exp_{name:20}', {k: round(float(v), 4) for k, v in result.items()})


if __name__ == '__main__':
    main()
