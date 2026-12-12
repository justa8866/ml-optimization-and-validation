"""Lekcja 19, zadanie 11: 5-fold CV dla trzech wariantów SGDRegressor."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import SGDRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    X, y = fetch_california_housing(return_X_y=True)
    configs = {
        'constant, eta0=0.01': ('constant', 0.01),
        'adaptive, eta0=0.1': ('adaptive', 0.1),
        'invscaling, eta0=0.01': ('invscaling', 0.01),
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    for name, (schedule, eta) in configs.items():
        pipeline = make_pipeline(
            StandardScaler(),
            SGDRegressor(learning_rate=schedule, eta0=eta, max_iter=1500,
                         tol=1e-4, random_state=42),
        )
        scores = -cross_val_score(pipeline, X, y, cv=cv,
                                  scoring='neg_mean_squared_error', n_jobs=1)
        results[name] = (float(np.mean(scores)), float(np.std(scores)))

    print('5-fold CV, metryka: MSE (mniej = lepiej)')
    print(f"{'Model':<30}{'Średnia MSE':>16}{'Odch. std.':>16}")
    for name, (avg, std) in results.items():
        print(f'{name:<30}{avg:>16.5f}{std:>16.5f}')
    best = min(results, key=lambda key: results[key][0])
    print(f'Najlepszy wariant wg średniej MSE CV: {best}')

    names = list(results)
    means = [results[name][0] for name in names]
    stds = [results[name][1] for name in names]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(names, means, xerr=stds, capsize=5)
    ax.set_xlabel('Średni MSE w CV ± odchylenie standardowe')
    ax.set_title('Porównanie harmonogramów uczenia SGDRegressor')
    ax.grid(axis='x', alpha=0.3)
    fig.tight_layout()
    output = Path(__file__).with_suffix('.png')
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f'Wykres zapisano: {output.name}')


if __name__ == '__main__':
    main()
