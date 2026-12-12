"""Lekcja 19, zadanie 7: poprawna standaryzacja bez wycieku danych."""

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def stats(name, values, names):
    print(f'\n{name}')
    for col, feature in enumerate(names):
        print(f'  {feature:<12} mean = {values[:, col].mean():>10.5f}, '
              f'std = {values[:, col].std():>9.5f}')


def main():
    housing = fetch_california_housing()
    X = housing.data[:, :3]
    feature_names = housing.feature_names[:3]
    X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)

    correct = StandardScaler()
    X_train_correct = correct.fit_transform(X_train)
    X_test_correct = correct.transform(X_test)

    # BŁĄD 1: dopasowanie skalera do wszystkich danych przed podziałem.
    wrong_global = StandardScaler().fit(X)
    X_test_wrong_global = wrong_global.transform(X_test)

    # BŁĄD 2: osobne fit_transform testu. To inna skala niż na train.
    X_test_wrong_separate = StandardScaler().fit_transform(X_test)

    stats('Train przed skalowaniem:', X_train, feature_names)
    stats('Test przed skalowaniem:', X_test, feature_names)
    stats('Train po prawidłowym fit_transform:', X_train_correct, feature_names)
    stats('Test po prawidłowym transform (statystyki train):', X_test_correct, feature_names)
    stats('Test po BŁĘDNYM dopasowaniu globalnym:', X_test_wrong_global, feature_names)
    stats('Test po BŁĘDNYM osobnym fit_transform:', X_test_wrong_separate, feature_names)

    print('\nMaksymalna różnica wartości test względem poprawnej standaryzacji:')
    print(f'  Skaler dopasowany do CAŁOŚCI: '
          f'{np.max(np.abs(X_test_correct - X_test_wrong_global)):.6f}')
    print(f'  Osobny skaler dla TESTU:     '
          f'{np.max(np.abs(X_test_correct - X_test_wrong_separate)):.6f}')
    assert np.allclose(X_train_correct.mean(axis=0), 0.0, atol=1e-10)
    assert np.allclose(X_train_correct.std(axis=0), 1.0, atol=1e-10)
    print('Wniosek: scaler.fit tylko na train, następnie scaler.transform na test.')


if __name__ == '__main__':
    main()
