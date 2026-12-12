"""Lekcja 19, zadanie 9: regresja liniowa z Gradient Descent od zera."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression


def predict(X, w, b):
    return w * X + b


def compute_mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


def compute_gradients(X, y, w, b):
    residuals = predict(X, w, b) - y
    dw = 2 * np.mean(residuals * X)
    db = 2 * np.mean(residuals)
    return float(dw), float(db)


def gradient_descent(X, y, eta=0.1, iterations=1000):
    w, b = 0.0, 0.0
    history = [compute_mse(y, predict(X, w, b))]
    for _ in range(iterations):
        dw, db = compute_gradients(X, y, w, b)
        w -= eta * dw
        b -= eta * db
        history.append(compute_mse(y, predict(X, w, b)))
    return w, b, history


def main():
    X, y = make_regression(n_samples=200, n_features=1, noise=20, random_state=42)
    X = X.ravel()
    w, b, loss = gradient_descent(X, y)
    reference = LinearRegression().fit(X.reshape(-1, 1), y)

    print('Porównanie parametrów:')
    print(f"{'Metoda':<20}{'w':>14}{'b':>14}{'MSE':>14}")
    print(f"{'Gradient Descent':<20}{w:>14.5f}{b:>14.5f}{loss[-1]:>14.5f}")
    mse_reference = compute_mse(y, reference.predict(X.reshape(-1, 1)))
    print(f"{'LinearRegression':<20}{reference.coef_[0]:>14.5f}"
          f'{reference.intercept_:>14.5f}{mse_reference:>14.5f}')
    print(f'Błąd współczynnika w: {abs(w - reference.coef_[0]):.8f}')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(X, y, s=18, alpha=0.6, label='Dane')
    x_line = np.linspace(X.min(), X.max(), 200)
    axes[0].plot(x_line, predict(x_line, w, b), color='red',
                 label='Prosta Gradient Descent')
    axes[0].plot(x_line, reference.predict(x_line.reshape(-1, 1)), '--',
                 color='black', label='sklearn LinearRegression')
    axes[0].set(xlabel='X', ylabel='y', title='Regresja liniowa: y = wx + b')
    axes[0].legend()
    axes[0].grid(alpha=0.2)

    axes[1].plot(loss)
    axes[1].set(xlabel='Iteracja', ylabel='MSE', title='Krzywa uczenia (GD)')
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    output = Path(__file__).with_suffix('.png')
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f'Wykres zapisano: {output.name}')


if __name__ == '__main__':
    main()
