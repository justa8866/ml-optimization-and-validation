"""Lekcja 19, zadanie 18: nested CV (5 outer × 3 inner) vs non-nested CV."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main():
    X, y = fetch_california_housing(return_X_y=True)
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('model', Ridge()),
    ])
    hyperparameters = {'model__alpha': [0.01, 0.1, 1.0, 10.0, 100.0]}
    inner = KFold(n_splits=3, shuffle=True, random_state=42)
    outer = KFold(n_splits=5, shuffle=True, random_state=2026)

    search = GridSearchCV(
        model, hyperparameters, cv=inner, scoring='neg_mean_squared_error',
        refit=True, n_jobs=1
    )
    # Nested: każda z 5 zewnętrznych ocen zawiera niezależny tuning na train.
    nested_mse = -cross_val_score(search, X, y, cv=outer,
                                  scoring='neg_mean_squared_error', n_jobs=1)

    # Non-nested: najlepszy wynik tuningu CV na wszystkich danych;
    # taki wynik jest nieco optymistyczny, bo służy jednocześnie do wyboru i oceny.
    search.fit(X, y)
    non_nested_mse = -float(search.best_score_)
    print('Nested CV: 5 foldów zewnętrznych × 3 foldy wewnętrzne.')
    print('Wybierany parametr: alpha w Ridge; Pipeline zabezpiecza przed leakage.')
    print('MSE w foldach zewnętrznych:', np.round(nested_mse, 5))
    print(f'Nested CV MSE:       {nested_mse.mean():.5f} ± {nested_mse.std():.5f}')
    print(f'Non-nested CV MSE:   {non_nested_mse:.5f} (wynik najlepszego tuningu)')
    print(f'Różnica non-nested - nested: {non_nested_mse - nested_mse.mean():+.5f}')
    print('Najlepsze alpha na całości danych:', search.best_params_['model__alpha'])
    print('Wniosek: nested CV oddziela dobór hiperparametrów od oceny generalizacji;')
    print('non-nested może dawać optymistyczną ocenę z powodu wykorzystania tych samych foldów.')

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(np.arange(1, 6), nested_mse, alpha=0.75, label='Outer-fold MSE')
    ax.axhline(nested_mse.mean(), linestyle='--', color='red',
               label=f'Nested mean = {nested_mse.mean():.3f}')
    ax.axhline(non_nested_mse, linestyle=':', color='black',
               label=f'Non-nested = {non_nested_mse:.3f}')
    ax.set(xlabel='Fold zewnętrzny', ylabel='MSE',
           title='Nested CV vs non-nested CV')
    ax.legend()
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    output = Path(__file__).with_suffix('.png')
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f'Wykres zapisano: {output.name}')


if __name__ == '__main__':
    main()
