"""Lekcja 19, zadanie 10: Batch, Mini-batch i Stochastic Gradient Descent."""

from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_regression


def mse(X, y, w, b):
    return float(np.mean((y - (X * w + b)) ** 2))


def gradient(X, y, w, b):
    error = X * w + b - y
    return 2 * np.mean(error * X), 2 * np.mean(error)


def train(X, y, variant, lr, epochs=80, batch_size=32):
    rng = np.random.default_rng(42)
    n = len(y)
    w, b = 0.0, 0.0
    history = [mse(X, y, w, b)]
    updates = 0
    start = perf_counter()
    for _ in range(epochs):
        indices = rng.permutation(n)
        if variant == 'Batch':
            batches = [indices]
        else:
            size = 1 if variant == 'Stochastic' else batch_size
            batches = (indices[j:j + size] for j in range(0, n, size))
        for batch in batches:
            dw, db = gradient(X[batch], y[batch], w, b)
            w -= lr * dw
            b -= lr * db
            updates += 1
        history.append(mse(X, y, w, b))
    return {'w': w, 'b': b, 'loss': history,
            'seconds': perf_counter() - start, 'epochs': epochs, 'updates': updates}


def main():
    X, y = make_regression(n_samples=1000, n_features=1, noise=30, random_state=42)
    X = X.ravel()
    configurations = {
        'Batch': 0.05,
        'Mini-batch': 0.015,
        'Stochastic': 0.0008,
    }
    results = {name: train(X, y, name, rate) for name, rate in configurations.items()}

    print('Uwaga: jedna epoka oznacza jedno przejście przez cały zbiór.')
    print(f"{'Metoda':<16}{'Czas [s]':>12}{'MSE':>15}{'Epoki':>10}{'Aktualizacje':>14}")
    for name, result in results.items():
        print(f"{name:<16}{result['seconds']:>12.4f}{result['loss'][-1]:>15.4f}"
              f"{result['epochs']:>10}{result['updates']:>14}")
    by_loss = min(results, key=lambda key: results[key]['loss'][-1])
    by_time = min(results, key=lambda key: results[key]['seconds'])
    print(f'Najniższy końcowy MSE: {by_loss}. Najkrótszy czas wykonania: {by_time}.')
    print('Ocena efektywności wymaga uwzględnienia obu kryteriów; metody mają różną')
    print('liczbę aktualizacji na epokę i porównywane są na tym samym zbiorze.')

    fig, ax = plt.subplots(figsize=(10, 6))
    for name, result in results.items():
        ax.plot(result['loss'], label=name)
    ax.set(xlabel='Epoka', ylabel='MSE (cały zbiór)', title='Porównanie wariantów GD')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    output = Path(__file__).with_suffix('.png')
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f'Wykres zapisano: {output.name}')


if __name__ == '__main__':
    main()
