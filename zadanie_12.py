"""Lekcja 19, zadanie 12: Learning Curves i rozpoznawanie niedouczenia/przeuczenia."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import SGDRegressor
from sklearn.model_selection import KFold, learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    X, y = fetch_california_housing(return_X_y=True)
    model = make_pipeline(
        StandardScaler(),
        SGDRegressor(max_iter=1500, tol=1e-4, learning_rate='invscaling',
                     eta0=0.01, random_state=42),
    )
    sizes, train_scores, validation_scores = learning_curve(
        model, X, y,
        train_sizes=np.linspace(0.15, 1.0, 8),
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
        scoring='neg_mean_squared_error', n_jobs=1,
    )
    train_mse = -train_scores.mean(axis=1)
    validation_mse = -validation_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    validation_std = validation_scores.std(axis=1)

    gap = validation_mse[-1] - train_mse[-1]
    relative_gap = gap / max(train_mse[-1], 1e-12)
    baseline_mse = float(np.var(y))  # Orientacyjny punkt odniesienia: predykcja stałej średniej.
    print(f'Końcowy MSE train:      {train_mse[-1]:.5f}')
    print(f'Końcowy MSE validation: {validation_mse[-1]:.5f}')
    print(f'Luka (val - train):     {gap:.5f} ({relative_gap * 100:+.1f}%)')
    print(f'MSE prostego modelu średniej (orientacyjnie): {baseline_mse:.5f}')

    if relative_gap > 0.25:
        print('Diagnoza: sygnał overfittingu - walidacja znacznie gorsza niż trening.')
        print('Zalecenia: silniejsza regularyzacja, więcej danych, prostszy model.')
    elif validation_mse[-1] > 0.8 * baseline_mse:
        print('Diagnoza: możliwe underfitting - błędy są wysokie względem punktu odniesienia.')
        print('Zalecenia: bogatsze cechy, model nieliniowy, tuning parametrów.')
    else:
        print('Diagnoza: brak wyraźnego przeuczenia, model uogólnia względnie dobrze.')
        print('Można rozważyć tuning lub bogatszy model dla poprawy dokładności.')
    print('To heurystyka; krzywe i porównanie z modelem bazowym są ważniejsze niż jeden próg.')

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(sizes, train_mse, 'o-', label='Train MSE')
    ax.plot(sizes, validation_mse, 'o-', label='Validation MSE')
    ax.fill_between(sizes, train_mse - train_std, train_mse + train_std, alpha=0.15)
    ax.fill_between(sizes, validation_mse - validation_std,
                    validation_mse + validation_std, alpha=0.15)
    ax.axhline(baseline_mse, linestyle=':', color='gray', label='MSE prognozy średniej')
    ax.set(xlabel='Liczba obserwacji w treningu', ylabel='MSE',
           title='Learning Curves dla SGDRegressor')
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    output = Path(__file__).with_suffix('.png')
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f'Wykres zapisano: {output.name}')


if __name__ == '__main__':
    main()
