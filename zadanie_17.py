"""Lekcja 19, zadanie 17: trzy schedulery w ręcznie zaimplementowanym SGD."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def learning_rate(schedule, epoch):
    if schedule == 'Constant':
        return 0.01
    if schedule == 'Step decay':
        return 0.01 * (0.5 ** (epoch // 20))
    if schedule == 'Exponential decay':
        return 0.01 * np.exp(-0.05 * epoch)
    raise ValueError(f'Nieznany scheduler: {schedule}')


def fit_sgd(X, y, X_test, y_test, schedule, epochs=100):
    rng = np.random.default_rng(42)  # Identyczne tasowania dla każdego schedulera.
    weights = np.zeros(X.shape[1])
    bias = 0.0
    history, rates = [], []
    n = len(y)
    for epoch in range(epochs):
        eta = learning_rate(schedule, epoch)
        for index in rng.permutation(n):
            error = (X[index] @ weights + bias) - y[index]
            # SGD w czystym NumPy: gradient MSE dla jednej obserwacji.
            weights -= eta * 2 * error * X[index]
            bias -= eta * 2 * error
        history.append(float(np.mean((X @ weights + bias - y) ** 2)))
        rates.append(float(eta))
    test_mse = float(np.mean((X_test @ weights + bias - y_test) ** 2))
    return np.array(history), np.array(rates), test_mse


def main():
    X, y = make_regression(n_samples=1000, n_features=10,
                           noise=10, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    schedules = ['Constant', 'Step decay', 'Exponential decay']
    results = {name: fit_sgd(X_train, y_train, X_test, y_test, name)
               for name in schedules}

    print('SGD w NumPy: 100 epok, n=1000, 10 cech, noise=10.')
    print(f"{'Scheduler':<20}{'MSE train':>15}{'MSE test':>15}")
    for name, (losses, _, test_mse) in results.items():
        print(f'{name:<20}{losses[-1]:>15.4f}{test_mse:>15.4f}')
    winner = min(results, key=lambda name: results[name][2])
    print(f'Najniższy test MSE osiąga: {winner}.')
    best_final_loss = min(result[0][-1] for result in results.values())
    print(f'Najniższy końcowy train MSE: {best_final_loss:.4f}')
    # Wspólny, praktyczny próg: 5% powyżej najlepszej końcowej wartości MSE.
    target = 1.05 * best_final_loss
    for name, (losses, _, _) in results.items():
        match = np.flatnonzero(losses <= target)
        first = int(match[0] + 1) if len(match) else None
        print(f'  {name}: pierwsza epoka z train MSE <= {target:.2f}: {first}')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, (losses, rates, _) in results.items():
        axes[0].plot(np.arange(1, len(losses) + 1), losses, label=name)
        axes[1].plot(np.arange(1, len(rates) + 1), rates, label=name)
    axes[0].set(xlabel='Epoka', ylabel='MSE train', title='Loss vs epoka')
    axes[1].set(xlabel='Epoka', ylabel='Learning rate', title='Harmonogram η')
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    output = Path(__file__).with_suffix('.png')
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f'Wykres zapisano: {output.name}')


if __name__ == '__main__':
    main()
