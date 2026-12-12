"""Lekcja 19, zadanie 6: stratyfikowany podział zbioru Iris 80/20."""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


def main():
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=0.8, test_size=0.2, stratify=y, random_state=42
    )
    print(f'Liczba próbek: train = {len(X_train)}, test = {len(X_test)}')
    print(f"{'Klasa':<16}{'Train':>8}{'Train %':>10}{'Test':>8}{'Test %':>10}")
    print('-' * 52)
    for class_id, class_name in enumerate(load_iris().target_names):
        n_train = int(np.sum(y_train == class_id))
        n_test = int(np.sum(y_test == class_id))
        print(f'{class_name:<16}{n_train:>8}{n_train / len(y_train) * 100:>9.1f}%'
              f'{n_test:>8}{n_test / len(y_test) * 100:>9.1f}%')
        assert abs(n_train / len(y_train) - n_test / len(y_test)) < 0.02
    print('Wniosek: dzięki stratify=y proporcje klas są zachowane.')


if __name__ == '__main__':
    main()
