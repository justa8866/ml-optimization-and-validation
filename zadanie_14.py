"""Lekcja 19, zadanie 14: Early Stopping od zera z zapisem najlepszych wag."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def mse(X, y, w, b):
    return float(np.mean((X @ w + b - y) ** 2))


def train(X_train, y_train, X_val, y_val, early_stop, max_epochs=250,
          patience=10, min_delta=0.05, eta=0.03):
    rng = np.random.default_rng(42)
    w = np.zeros(X_train.shape[1])
    b = 0.0
    best_loss = float('inf')
    best_weights = (w.copy(), b)
    train_history, val_history = [], []
    stale = 0
    n = len(y_train)

    for epoch in range(max_epochs):
        for start in range(0, n, 32):
            if start == 0:
                order = rng.permutation(n)
            idx = order[start:start + 32]
            error = X_train[idx] @ w + b - y_train[idx]
            grad_w = 2 * X_train[idx].T @ error / len(idx)
            grad_b = 2 * np.mean(error)
            w -= eta * grad_w
            b -= eta * grad_b
        train_history.append(mse(X_train, y_train, w, b))
        current = mse(X_val, y_val, w, b)
        val_history.append(current)
        if current < best_loss - min_delta:
            best_loss = current
            best_weights = (w.copy(), float(b))
            stale = 0
        else:
            stale += 1
        if early_stop and stale >= patience:
            break

    if early_stop:
        w, b = best_weights  # Przywrócenie wag z najlepszej epoki.
    return {
        'w': w, 'b': b, 'train': train_history, 'val': val_history,
        'epochs': len(val_history), 'best_val': min(val_history),
        'final_val': mse(X_val, y_val, w, b),
    }


def main():
    X, y = make_regression(n_samples=500, n_features=5, noise=50, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    stopped = train(X_train, y_train, X_val, y_val, early_stop=True)
    full = train(X_train, y_train, X_val, y_val, early_stop=False)
    print('Monitorowany: validation MSE; patience=10, minimalna istotna poprawa=0.05.')
    print(f"{'Wariant':<25}{'Epoki':>10}{'Min. val MSE':>17}{'Val MSE (wag)':>18}")
    for name, item in [('Early stopping', stopped), ('Bez early stopping', full)]:
        print(f"{name:<25}{item['epochs']:>10}{item['best_val']:>17.4f}"
              f"{item['final_val']:>18.4f}")
    print(f"Najlepsza epoka: {np.argmin(stopped['val']) + 1}; "
          f"zatrzymanie: {stopped['epochs']}.")
    print('Early stopping przywraca najlepsze wagi, a nie te z ostatniej epoki.')

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(full['val'], label='Walidacja: pełny trening', alpha=0.8)
    ax.plot(stopped['val'], label='Walidacja: early stopping')
    ax.plot(stopped['train'], label='Train: early stopping', alpha=0.7)
    ax.axvline(stopped['epochs'] - 1, color='red', linestyle='--',
               label=f"Stop: epoka {stopped['epochs']}")
    ax.axvline(int(np.argmin(stopped['val'])), color='green', linestyle=':',
               label='Najlepsze wagi')
    ax.set(xlabel='Epoka (indeks od 0)', ylabel='MSE',
           title='Early stopping: train vs validation loss')
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    output = Path(__file__).with_suffix('.png')
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f'Wykres zapisano: {output.name}')


if __name__ == '__main__':
    main()
