"""Lekcja 19, zadanie 5: porównanie sześciu współczynników uczenia."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def gradient_descent(rate, start=5.0, iterations=30):
    x = float(start)
    values = [x]
    for _ in range(iterations):
        x -= rate * 2 * x  # Pochodna f(x)=x² wynosi 2x.
        values.append(x)
    return np.array(values)


def main():
    learning_rates = [0.001, 0.01, 0.1, 0.5, 1.0, 1.5]
    results = {}
    print(f"{'Eta':>8} {'Końcowe x':>18} {'Końcowe f(x)':>20}")
    print('-' * 48)
    fig, ax = plt.subplots(figsize=(11, 6))
    for eta in learning_rates:
        trajectory = gradient_descent(eta)
        last_x = trajectory[-1]
        results[eta] = abs(last_x)
        print(f'{eta:>8.3f} {last_x:>18.6g} {last_x ** 2:>20.6g}')
        ax.plot(np.arange(len(trajectory)), np.maximum(trajectory ** 2, 1e-30),
                label=f'η={eta:g}')

    best = min(results, key=results.get)
    print(f'Najlepszy po 30 iteracjach: η = {best:g} (najmniejsze |x|).')
    print('η=0.5 trafia od razu do minimum; η=1 oscyluje; η=1.5 rozbiega się.')
    print('Bardzo małe η wymagają więcej iteracji.')
    ax.set_yscale('log')
    ax.set_xlabel('Iteracja')
    ax.set_ylabel('f(x) = x² (skala logarytmiczna)')
    ax.set_title('Krzywe uczenia dla różnych learning rates')
    ax.grid(alpha=0.3)
    ax.legend(ncol=2)
    fig.tight_layout()
    output = Path(__file__).with_suffix('.png')
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f'Wykres zapisano: {output.name}')


if __name__ == '__main__':
    main()
