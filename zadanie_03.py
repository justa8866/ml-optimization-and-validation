"""Lekcja 19, zadanie 3: Log Loss dla dwóch modeli binarnych."""

import math
from sklearn.metrics import log_loss


def binary_log_loss(y_true, probabilities):
    epsilon = 1e-15
    total = 0.0
    for y, probability in zip(y_true, probabilities):
        p = min(max(probability, epsilon), 1 - epsilon)
        total += -(y * math.log(p) + (1 - y) * math.log(1 - p))
    return total / len(y_true)


def main():
    y_true = [1, 0, 1, 1, 0]
    models = {
        'A': [0.9, 0.2, 0.8, 0.7, 0.3],
        'B': [0.6, 0.4, 0.55, 0.65, 0.45],
    }
    results = {}
    for name, probabilities in models.items():
        manual = binary_log_loss(y_true, probabilities)
        check = log_loss(y_true, probabilities)
        assert abs(manual - check) < 1e-12
        results[name] = manual
        print(f'Model {name}: Log Loss = {manual:.5f} (sklearn = {check:.5f})')

    best = min(results, key=results.get)
    print(f'Lepszy model: {best}. Mniejszy Log Loss oznacza, że model nadaje większe')
    print('prawdopodobieństwo rzeczywistym klasom i rzadziej jest pewny błędnej odpowiedzi.')


if __name__ == '__main__':
    main()
