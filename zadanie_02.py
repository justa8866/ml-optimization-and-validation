"""Lekcja 19, zadanie 2: wpływ wartości odstającej na MSE i MAE."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def metrics(values):
    # Model stały: dla każdej obserwacji prognozuje średnią danej próby.
    predictions = np.full(values.shape, values.mean())
    return mean_squared_error(values, predictions), mean_absolute_error(values, predictions)


def main():
    rng = np.random.default_rng(42)
    clean = rng.normal(loc=50, scale=10, size=20)
    with_outlier = np.append(clean, 200.0)

    mse_clean, mae_clean = metrics(clean)
    mse_outlier, mae_outlier = metrics(with_outlier)

    print('Zadanie 2: prognoza = średnia danej próby')
    print(f"{'Zbiór':<23}{'MSE':>12}{'MAE':>12}")
    print('-' * 47)
    print(f"{'Bez outliera':<23}{mse_clean:>12.3f}{mae_clean:>12.3f}")
    print(f"{'Po dodaniu 200':<23}{mse_outlier:>12.3f}{mae_outlier:>12.3f}")
    print(f'Wzrost MSE: {mse_outlier / mse_clean:.2f} razy')
    print(f'Wzrost MAE: {mae_outlier / mae_clean:.2f} razy')
    print('Wniosek: MSE silniej karze duże odchylenia (błąd jest podnoszony do kwadratu).')

    plt.figure(figsize=(10, 5))
    plt.scatter(np.arange(len(with_outlier)), with_outlier, label='Obserwacje')
    plt.scatter([len(clean)], [200], s=140, color='red', label='Outlier = 200')
    plt.axhline(clean.mean(), linestyle='--', label=f'Średnia bez outliera: {clean.mean():.1f}')
    plt.axhline(with_outlier.mean(), color='orange', linestyle=':',
                label=f'Średnia z outlierem: {with_outlier.mean():.1f}')
    plt.xlabel('Numer obserwacji')
    plt.ylabel('Wartość')
    plt.title('Wpływ wartości odstającej na prognozę średniej')
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    output = Path(__file__).with_suffix('.png')
    plt.savefig(output, dpi=160)
    plt.close()
    print(f'Wykres zapisano: {output.name}')


if __name__ == '__main__':
    main()
