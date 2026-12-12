"""Lekcja 19, zadanie 19: Huber Loss, gradient i odporność na outliery."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def huber_loss(y_true, y_pred, delta):
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    absolute = np.abs(residuals)
    elementwise = np.where(
        absolute <= delta,
        0.5 * residuals ** 2,
        delta * (absolute - 0.5 * delta),
    )
    return float(np.mean(elementwise))


def huber_gradient(y_true, y_pred, delta):
    """Pochodna średniej straty Hubera po ŷ, element po elemencie."""
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    return -np.clip(residuals, -delta, delta) / residuals.size


def train(X, y, delta=None, learning_rate=0.08, iterations=1500):
    """Dopasuj y=wx+b: delta=None -> MSE, w pozostałych przypadkach Huber."""
    w, b = 0.0, 0.0
    for _ in range(iterations):
        prediction = w * X + b
        if delta is None:
            # Dla MSE = mean((y - pred)^2).
            gradient_prediction = 2 * (prediction - y) / len(y)
        else:
            gradient_prediction = huber_gradient(y, prediction, delta)
        dw = np.dot(gradient_prediction, X)
        db = np.sum(gradient_prediction)
        w -= learning_rate * dw
        b -= learning_rate * db
    return w, b


def main():
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=300)
    y_clean = 2 * X_train + 1 + rng.normal(0, 1, len(X_train))
    y_train = y_clean.copy()
    outlier_indices = rng.choice(len(y_train), size=30, replace=False)
    y_train[outlier_indices] += rng.choice([-30.0, 30.0], size=len(outlier_indices))
    X_test = rng.normal(size=150)
    y_test = 2 * X_test + 1 + rng.normal(0, 1, len(X_test))

    configurations = [('MSE', None), ('Huber δ=0.5', 0.5),
                      ('Huber δ=1', 1.0), ('Huber δ=2', 2.0), ('Huber δ=5', 5.0)]
    results = {}
    print('Trening: 300 próbek, 10% outlierów ±30; test: czyste dane.')
    print(f"{'Model':<16}{'w':>10}{'b':>10}{'Test MSE':>13}{'Test MAE':>13}")
    for name, delta in configurations:
        w, b = train(X_train, y_train, delta)
        predictions = w * X_test + b
        results[name] = (w, b, mean_squared_error(y_test, predictions),
                         mean_absolute_error(y_test, predictions))
        print(f'{name:<16}{w:>10.4f}{b:>10.4f}'
              f'{results[name][2]:>13.4f}{results[name][3]:>13.4f}')

    residuals = np.linspace(-10, 10, 500)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(residuals, residuals ** 2, label='MSE: błąd²')
    for delta in [0.5, 1.0, 2.0, 5.0]:
        values = np.where(abs(residuals) <= delta, 0.5 * residuals ** 2,
                          delta * (np.abs(residuals) - 0.5 * delta))
        axes[0].plot(residuals, values, label=f'Huber δ={delta:g}')
    axes[0].set(xlabel='Błąd (y - ŷ)', ylabel='Strata', title='Huber Loss vs MSE')
    axes[0].legend()
    axes[0].grid(alpha=0.2)

    axes[1].scatter(X_train, y_train, s=12, alpha=0.4, label='Dane z outlierami')
    x_axis = np.linspace(X_train.min(), X_train.max(), 100)
    axes[1].plot(x_axis, 2 * x_axis + 1, color='black', linestyle=':',
                 label='Relacja prawdziwa: y=2x+1')
    for name in ['MSE', 'Huber δ=1', 'Huber δ=2']:
        w, b = results[name][:2]
        axes[1].plot(x_axis, w * x_axis + b, label=name)
    axes[1].set(xlabel='x', ylabel='y', title='Wpływ outlierów na dopasowane proste')
    axes[1].legend()
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    output = Path(__file__).with_suffix('.png')
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f'Wykres zapisano: {output.name}')
    print('Wniosek: Huber przechodzi od kary kwadratowej do liniowej,')
    print('dlatego obserwacje skrajne mają mniejszy wpływ na estymowane parametry.')


if __name__ == '__main__':
    main()
