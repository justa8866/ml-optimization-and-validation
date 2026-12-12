"""Lekcja 19, zadanie 8: regresja SGD i ocena overfittingu."""

from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    X, y = fetch_california_housing(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = make_pipeline(
        StandardScaler(),
        SGDRegressor(max_iter=2000, tol=1e-4, alpha=0.001,
                     learning_rate='invscaling', eta0=0.001, random_state=42),
    )
    model.fit(X_train, y_train)
    train_prediction = model.predict(X_train)
    test_prediction = model.predict(X_test)
    train_mse = mean_squared_error(y_train, train_prediction)
    test_mse = mean_squared_error(y_test, test_prediction)
    train_r2 = r2_score(y_train, train_prediction)
    test_r2 = r2_score(y_test, test_prediction)
    gap_pct = 100 * (test_mse - train_mse) / max(train_mse, 1e-12)

    print('Zadanie 8: SGDRegressor, California Housing, podział 80/20')
    print(f'MSE train: {train_mse:.5f}; MSE test: {test_mse:.5f}')
    print(f'R² train:  {train_r2:.5f}; R² test:  {test_r2:.5f}')
    print(f'Względna różnica MSE (test względem train): {gap_pct:+.1f}%')
    if gap_pct > 25 and test_r2 < train_r2 - 0.10:
        print('Diagnoza: sygnał możliwego przeuczenia (test wyraźnie gorszy).')
        print('Propozycje: regularyzacja, więcej danych, cross-validation.')
    else:
        print('Diagnoza: brak mocnych przesłanek do dużego overfittingu.')
        print('Sama mała różnica MSE nie dowodzi jakości modelu: sprawdź też R².')


if __name__ == '__main__':
    main()
