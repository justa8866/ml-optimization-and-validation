"""Lekcja 19, zadanie 20: pełny pipeline ML do predykcji cen California Housing.

Zakres: EDA, rozkłady, korelacje, outliery, Pipeline, 3 modele,
3-fold CV, GridSearchCV, test, learning curves, feature importance,
predykcje vs wartości rzeczywiste. Pliki PNG powstaną obok tego skryptu.
"""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV, KFold, cross_val_score, learning_curve, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


OUT = Path(__file__).parent


def save_plot(fig, filename):
    fig.tight_layout()
    path = OUT / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'Zapisano wykres: {path.name}')


def exploratory_analysis(X_train, y_train, names):
    """EDA tylko na treningu - zbiór testowy pozostaje nietknięty."""
    frame = pd.DataFrame(X_train, columns=names)
    frame['MedHouseVal'] = y_train
    print('\n=== EDA: statystyki treningowe ===')
    print(frame.describe().round(3).to_string())
    correlations = frame.corr(numeric_only=True)
    target_corr = correlations['MedHouseVal'].drop('MedHouseVal').sort_values(ascending=False)
    print('\nKorelacje cech z ceną domu:')
    print(target_corr.round(4).to_string())

    print('\nOutliery (reguła IQR, osobno dla każdej cechy):')
    for name in names:
        q1, q3 = frame[name].quantile([0.25, 0.75])
        iqr = q3 - q1
        count = int(((frame[name] < q1 - 1.5 * iqr) |
                     (frame[name] > q3 + 1.5 * iqr)).sum())
        print(f'  {name:<14}: {count:>5} ({100 * count / len(frame):.1f}%)')

    fig, axes = plt.subplots(3, 3, figsize=(14, 11))
    for ax, name in zip(axes.flat, frame.columns):
        ax.hist(frame[name], bins=40, alpha=0.8, edgecolor='white')
        ax.set_title(name)
        ax.set_ylabel('Liczba obserwacji')
    for ax in list(axes.flat)[len(frame.columns):]:
        ax.axis('off')
    fig.suptitle('EDA: rozkłady cech i wartości domów (train)', fontsize=15)
    save_plot(fig, 'zadanie_20_rozklady.png')

    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(correlations, cmap='coolwarm', vmin=-1, vmax=1)
    labels = correlations.columns
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha='right')
    ax.set_yticks(range(len(labels)), labels)
    for row in range(len(labels)):
        for col in range(len(labels)):
            ax.text(col, row, f'{correlations.iloc[row, col]:.2f}',
                    ha='center', va='center', fontsize=7)
    ax.set_title('Macierz korelacji: cechy i MedHouseVal (train)')
    fig.colorbar(image, ax=ax, shrink=0.8, label='Korelacja')
    save_plot(fig, 'zadanie_20_korelacje.png')


def candidate_models():
    """Wszystkie algorytmy trenowane w pipeline ze standaryzacją."""
    return {
        'Ridge': Ridge(alpha=1.0),
        'RandomForest': RandomForestRegressor(
            n_estimators=70, min_samples_leaf=2, random_state=42, n_jobs=-1,
        ),
        'HistGradientBoosting': HistGradientBoostingRegressor(
            max_iter=110, learning_rate=0.08, random_state=42,
        ),
    }


def tuning_grid(model_name):
    if model_name == 'Ridge':
        return {'model__alpha': [0.1, 1.0, 10.0, 100.0]}
    if model_name == 'RandomForest':
        return {'model__n_estimators': [70, 120],
                'model__min_samples_leaf': [1, 3]}
    return {'model__learning_rate': [0.05, 0.1],
            'model__max_leaf_nodes': [31, 63],
            'model__max_iter': [100, 160]}


def main():
    print('=== Pełny pipeline California Housing ===')
    housing = fetch_california_housing()
    X, y = housing.data, housing.target
    names = list(housing.feature_names)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
    )
    print(f'Dane: {len(X)} obserwacji, {len(names)} cech')
    print(f'Train: {len(y_train)}, test: {len(y_test)}')
    print('Cena MedHouseVal jest wyrażona w jednostkach po 100 000 USD.')

    exploratory_analysis(X_train, y_train, names)
    cv = KFold(n_splits=3, shuffle=True, random_state=42)
    models = candidate_models()

    print('\n=== Wybór modelu: 3-fold CV, R² (więcej = lepiej) ===')
    cv_results = {}
    for name, estimator in models.items():
        pipeline = Pipeline([('scaler', StandardScaler()), ('model', estimator)])
        scores = cross_val_score(pipeline, X_train, y_train,
                                 cv=cv, scoring='r2', n_jobs=1)
        cv_results[name] = (float(scores.mean()), float(scores.std()))
        print(f'{name:<22}: R² = {scores.mean():.4f} ± {scores.std():.4f}')
    best_name = max(cv_results, key=lambda key: cv_results[key][0])
    print(f'Najlepszy model wg CV: {best_name}')

    pipeline = Pipeline([('scaler', StandardScaler()),
                         ('model', models[best_name])])
    grid = GridSearchCV(pipeline, tuning_grid(best_name), cv=cv,
                        scoring='r2', n_jobs=1, refit=True)
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    print('\n=== Optymalizacja GridSearchCV ===')
    print('Najlepsze parametry:', grid.best_params_)
    print(f'Najlepsze CV R²: {grid.best_score_:.4f}')

    # Dopiero po wyborze modelu i parametrów analizujemy test.
    predictions = best_model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    print('\n=== FINALNA OCENA TESTOWA ===')
    print(f'MSE:  {mse:.5f}')
    print(f'RMSE: {np.sqrt(mse):.5f} (× 100 000 USD)')
    print(f'MAE:  {mae:.5f} (× 100 000 USD)')
    print(f'R²:   {r2:.5f}')
    print('Warunek R² > 0.55:', 'SPEŁNIONY' if r2 > 0.55 else 'NIESPEŁNIONY')

    # Learning curves (na treningu, aby test pozostał wyłącznie do ewaluacji).
    sizes, train_cv, val_cv = learning_curve(
        best_model, X_train, y_train, cv=cv,
        train_sizes=np.linspace(0.25, 1.0, 5),
        scoring='r2', n_jobs=1,
    )
    train_scores = train_cv.mean(axis=1)
    val_scores = val_cv.mean(axis=1)
    print('\nLearning curves - finalne średnie R²:')
    print(f'Train = {train_scores[-1]:.4f}; CV = {val_scores[-1]:.4f}; '
          f'różnica = {train_scores[-1] - val_scores[-1]:.4f}')

    # Model-agnostic feature importance: spadek R² po przetasowaniu cechy.
    rng = np.random.default_rng(42)
    sample_indices = rng.choice(len(X_test), size=min(1000, len(X_test)), replace=False)
    importance = permutation_importance(
        best_model, X_test[sample_indices], y_test[sample_indices],
        scoring='r2', n_repeats=3, random_state=42, n_jobs=1,
    )
    ranking = np.argsort(importance.importances_mean)
    print('\nFeature importance (permutacje; największy spadek R² = najważniejsza cecha):')
    for idx in ranking[::-1]:
        print(f'  {names[idx]:<15}: {importance.importances_mean[idx]:.4f}')

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    axes[0, 0].scatter(y_test, predictions, alpha=0.25, s=12)
    bounds = [min(y_test.min(), predictions.min()),
              max(y_test.max(), predictions.max())]
    axes[0, 0].plot(bounds, bounds, 'r--', label='Predykcja idealna')
    axes[0, 0].set(xlabel='Rzeczywista cena (× 100 000 USD)',
                   ylabel='Predykcja (× 100 000 USD)',
                   title=f'Predykcje vs rzeczywistość, test R² = {r2:.3f}')
    axes[0, 0].legend()

    axes[0, 1].hist(y_test - predictions, bins=40, alpha=0.8)
    axes[0, 1].axvline(0, color='red', linestyle='--')
    axes[0, 1].set(xlabel='Reszta = y - predykcja', ylabel='Częstość',
                   title='Rozkład błędów na teście')

    axes[1, 0].plot(sizes, train_scores, 'o-', label='Train R²')
    axes[1, 0].plot(sizes, val_scores, 'o-', label='CV R²')
    axes[1, 0].set(xlabel='Liczba obserwacji treningowych', ylabel='R²',
                   title='Learning curves')
    axes[1, 0].legend()

    axes[1, 1].barh(np.array(names)[ranking], importance.importances_mean[ranking])
    axes[1, 1].set(xlabel='Średni spadek R² po permutacji',
                   title='Feature importance (test, próbka ≤1000)')
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    fig.suptitle(f'Raport końcowy: {best_name}', fontsize=15)
    save_plot(fig, 'zadanie_20_raport.png')

    print('\n=== Wnioski ===')
    if r2 > 0.55:
        print('Model przekracza wymagany próg R² > 0.55 na zbiorze testowym.')
    else:
        print('Model nie osiągnął progu 0.55; rozważ tuning, dodatkowe cechy i większe modele.')
    if train_scores[-1] - val_scores[-1] > 0.15:
        print('Duża luka train-CV: możliwy overfitting. Rozważ regularyzację.')
    else:
        print('Luka train-CV nie wskazuje na bardzo silny overfitting.')
    print('Test nie był wykorzystany do wyboru modelu ani jego hiperparametrów.')


if __name__ == '__main__':
    main()
