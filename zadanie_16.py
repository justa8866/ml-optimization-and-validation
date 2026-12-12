"""Lekcja 19, zadanie 16: Gradient Descent z momentum na f(x,y) = x²+10y²."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def f(point):
    x, y = point
    return x * x + 10 * y * y


def gradient(point):
    x, y = point
    return np.array([2 * x, 20 * y], dtype=float)


def descent(start=(4.0, 3.0), lr=0.08, beta=0.9, momentum=False,
            max_iterations=350, threshold=1e-4):
    point = np.array(start, dtype=float)
    velocity = np.zeros(2)
    trajectory = [point.copy()]
    for _ in range(max_iterations):
        grad = gradient(point)
        if momentum:
            # Dokładnie zgodnie ze wzorem z zadania.
            velocity = beta * velocity + (1 - beta) * grad
            point = point - lr * velocity
        else:
            point = point - lr * grad
        trajectory.append(point.copy())
        if f(point) <= threshold:
            break
    return np.asarray(trajectory)


def main():
    basic = descent(momentum=False)
    accelerated = descent(momentum=True)
    print('f(x, y) = x² + 10y², start=(4, 3), η=0.08, β=0.9')
    print('Próg konwergencji: f(x, y) <= 0.0001 (maks. 350 iteracji).')
    for name, trajectory in [('Podstawowy GD', basic), ('GD + Momentum', accelerated)]:
        print(f'{name:<17}: iteracje={len(trajectory)-1:>3}, '
              f'punkt=({trajectory[-1, 0]:.6f}, {trajectory[-1, 1]:.6f}), '
              f'f={f(trajectory[-1]):.8f}')
    print('Porównaj liczby iteracji: momentum nie musi być szybsze dla każdego η i funkcji.')

    xx, yy = np.meshgrid(np.linspace(-4.5, 4.5, 300),
                         np.linspace(-3.5, 3.5, 300))
    z = xx ** 2 + 10 * yy ** 2
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].contour(xx, yy, z, levels=np.geomspace(0.01, 200, 17), cmap='viridis')
    for name, history in [('Podstawowy GD', basic), ('GD + Momentum', accelerated)]:
        axes[0].plot(history[:, 0], history[:, 1], 'o-', markersize=2,
                     linewidth=1.4, label=name)
        axes[1].plot([f(point) for point in history], label=name)
    axes[0].set(xlabel='x', ylabel='y', title='Trajektorie na poziomicach funkcji')
    axes[0].legend()
    axes[1].set_yscale('log')
    axes[1].set(xlabel='Iteracja', ylabel='f(x, y)', title='Tempo konwergencji')
    axes[1].legend()
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    output = Path(__file__).with_suffix('.png')
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f'Wykres zapisano: {output.name}')


if __name__ == '__main__':
    main()
