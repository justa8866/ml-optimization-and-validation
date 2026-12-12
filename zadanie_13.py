"""Lekcja 19, zadanie 13: learning rate malejący o 10% co 100 aktualizacji."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split


def fit(X, y, batches, adaptive, start_eta=0.1):
    # Mini-batch GD; obie metody dostają identyczne mini-batche.
    w, b = 0.0, 0.0
    history = []
    rates = []
    for iteration, indices in enumerate(batches):
        eta = start_eta * (0.9 ** (iteration // 100)) if adaptive else start_eta
        errors = w * X[indices] + b - y[indices]
        dw = 2 * np.mean(errors * X[indices])
        db = 2 * np.mean(errors)
        w -= eta * dw
        b -= eta * db
        history.append(float(np.mean((w * X + b - y) ** 2)))
        rates.append(eta)
    return w, b, np.array(history), np.array(rates)


def main():
    rng = np.random.default_rng(42)
    X = rng.normal(size=300)
    y = 3 * X + 2 + rng.normal(0, 0.7, size=len(X))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )
    rng_batches = np.random.default_rng(2026)
    batches = [rng_batches.choice(len(X_train), size=16, replace=False)
               for _ in range(600)]
    fixed = fit(X_train, y_train, batches, adaptive=False)
    adaptive = fit(X_train, y_train, batches, adaptive=True)

    print('Zmiana η: 0.1 na początku, następnie 0.9 × poprzednie η co 100 kroków.')
    for name, result in [('Stały η', fixed), ('Adaptacyjny η', adaptive)]:
        w, b, losses, rates = result
        test_mse = float(np.mean((w * X_test + b - y_test) ** 2))
        print(f'{name:<16} final train MSE={losses[-1]:.5f}, '
              f'test MSE={test_mse:.5f}, η końcowe={rates[-1]:.5f}, '
              f'odchylenie loss (ostatnie 100)={losses[-100:].std():.5f}')
    print('Wniosek opieraj na wynikach: adaptacja może ograniczyć oscylacje,')
    print('ale nie zawsze poprawia szybkość konwergencji względem stałego η.')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, result in [('Stały η', fixed), ('Adaptacyjny η', adaptive)]:
        axes[0].plot(result[2], label=name)
        axes[1].plot(result[3], label=name)
    axes[0].set(xlabel='Aktualizacja', ylabel='MSE train', title='Konwergencja')
    axes[1].set(xlabel='Aktualizacja', ylabel='η', title='Harmonogram learning rate')
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.25)
    fig.tight_layout()
    output = Path(__file__).with_suffix('.png')
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f'Wykres zapisano: {output.name}')


if __name__ == '__main__':
    main()
