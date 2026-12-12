"""Lekcja 19, zadanie 4: Gradient Descent dla f(x) = (x - 3)^2."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def f(x):
    return (x - 3) ** 2


def gradient(x):
    return 2 * (x - 3)


def gradient_descent(start=10.0, learning_rate=0.1, iterations=50):
    x = float(start)
    history = [x]
    for _ in range(iterations):
        x -= learning_rate * gradient(x)
        history.append(x)
    return np.array(history)


def main():
    history = gradient_descent()
    print(f'Start: x = {history[0]:.4f}, f(x) = {f(history[0]):.4f}')
    print(f'Po 50 iteracjach: x = {history[-1]:.8f}, f(x) = {f(history[-1]):.8f}')
    print('Teoretyczne minimum: x = 3, f(x) = 0.')

    x_values = np.linspace(1.0, 11.0, 300)
    plt.figure(figsize=(10, 6))
    plt.plot(x_values, f(x_values), label='f(x) = (x - 3)²')
    plt.plot(history, f(history), 'o--', markersize=4, alpha=0.75,
             label='Trajektoria Gradient Descent')
    plt.scatter(history[0], f(history[0]), s=130, label='Start', color='green', zorder=5)
    plt.scatter(history[-1], f(history[-1]), s=130, label='Koniec', color='red', zorder=5)
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.title('Gradient Descent: 50 iteracji, learning rate = 0.1')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    output = Path(__file__).with_suffix('.png')
    plt.savefig(output, dpi=160)
    plt.close()
    print(f'Wykres zapisano: {output.name}')


if __name__ == '__main__':
    main()
