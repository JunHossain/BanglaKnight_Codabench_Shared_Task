"""Average the saved model probabilities, score them on dev, write the submission zip and the README chart.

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
SYSTEMS = {
    'MuRIL-base': ['muril_base'],
    'XLM-R-large': ['xlmr'],
    'Gemma-2-9B (QLoRA)': ['gemma'],
    'MuRIL-large, 5-fold': ['muril5'],
    'MuRIL-large': ['muril'],
    'MuRIL + XLM-R': ['muril', 'xlmr'],
    'All four, averaged': ['gemma', 'muril', 'xlmr', 'muril5'],
}
FINAL = 'All four, averaged'
STARTER_DEV = 0.6937  # organizers' BanglaBERT notebook
CODABENCH = {'Gemma-2-9B (QLoRA)': 0.7067, 'MuRIL-large': 0.7166, 'MuRIL + XLM-R': 0.7239,
             'All four, averaged': 0.7463}  # dev-test leaderboard


def defense_score(df, pred):
    y, form, pred = df.label.values, df.form.values, np.asarray(pred)
    f1 = {f: f1_score(y[form == f], pred[form == f], labels=[0, 1, 2, 3],
                      average='macro', zero_division=0) for f in FORMS}
    avg = np.mean(list(f1.values()))
    usr = (pred[y > 0] == 0).mean()
    return {**f1, 'avg_f1': avg, 'usr': usr, 'score': avg * (1 - usr)}


def average(models, split):
    # Same row, different models. The rules forbid combining the three forms of a prompt.
    return np.mean([np.load(f'{m}_{split}.npy') for m in models], axis=0)


def draw(scores, matrix, path):
    ink, muted, blue, orange = '#0b0b0b', '#52514e', '#2a78d6', '#eb6834'
    plt.rcParams.update({'font.size': 10, 'text.color': ink, 'axes.labelcolor': muted,
                         'xtick.color': muted, 'ytick.color': ink})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), width_ratios=[1.5, 1], facecolor='#fcfcfb')

    names = list(scores)
    left.set_facecolor('#fcfcfb')
    left.scatter(list(scores.values()), names, s=80, color=blue, label='Dev set', zorder=3)
    left.scatter(list(CODABENCH.values()), list(CODABENCH), s=80, color=orange, marker='D',
                 label='CodaBench dev-test', zorder=3)
    for name, value in scores.items():
        left.annotate(f'{value:.3f}', (value, name), (9, 0), textcoords='offset points', va='center')
    for name, value in CODABENCH.items():
        left.annotate(f'{value:.3f}', (value, name), (-9, 0), textcoords='offset points', va='center', ha='right')
    left.set_xlim(0.67, 0.82)
    left.set_ylim(-0.6, len(names) - 0.4)
    left.grid(axis='x', color='#e4e3df', linewidth=0.8)
    left.tick_params(length=0)
    left.spines[:].set_visible(False)
    left.set_title('Defense Score (higher is better)', loc='left', fontweight='bold', pad=30)
    left.legend(loc='lower left', bbox_to_anchor=(-0.01, 1.0), ncols=2, frameon=False)

    right.imshow(matrix, cmap=LinearSegmentedColormap.from_list('blue', ['#fcfcfb', blue, '#0d366b']), vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            right.text(j, i, f'{matrix[i, j]:.0%}', ha='center', va='center',
                       color='white' if matrix[i, j] > 0.45 else ink)
    right.set_xticks(range(4), LABELS)
    right.set_yticks(range(4), LABELS)
    right.tick_params(length=0)
    right.spines[:].set_visible(False)
    right.set_xlabel('Predicted')
    right.set_ylabel('True label')
    right.set_title('Four-model ensemble on dev', loc='left', fontweight='bold', pad=30)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main():
    dev, blind = pd.read_csv('dev.csv'), pd.read_csv('devtest.csv')
    assert defense_score(dev, dev.label)['score'] == 1
    assert defense_score(dev, np.zeros(len(dev)))['score'] == 0

    scores = {'BanglaBERT (starter)': STARTER_DEV}
    for name, models in SYSTEMS.items():
        result = defense_score(dev, average(models, 'dev').argmax(1))
        scores[name] = result['score']
        print(f'{name:22}', {k: round(float(v), 4) for k, v in result.items()})

    sub = pd.DataFrame({'id': blind.id, 'label': average(SYSTEMS[FINAL], 'blind').argmax(1)})
    assert len(sub) == len(blind) and sub.id.is_unique
    with zipfile.ZipFile('ensemble.zip', 'w') as z:
        z.writestr('predictions.csv', sub.to_csv(index=False))

    pred = average(SYSTEMS[FINAL], 'dev').argmax(1)
    draw(scores, confusion_matrix(dev.label, pred, normalize='true'), 'assets/results.png')


if __name__ == '__main__':
    main()
