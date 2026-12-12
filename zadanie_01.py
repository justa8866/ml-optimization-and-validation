"""Lekcja 19, zadanie 1: ręczne MSE i MAE oraz weryfikacja sklearn."""

from sklearn.metrics import mean_absolute_error, mean_squared_error


def main():
    y_true = [10, 20, 30, 40, 50]
    y_pred = [12, 18, 33, 37, 52]

    n = len(y_true)
    errors = [real - predicted for real, predicted in zip(y_true, y_pred)]
    mse_manual = sum(error ** 2 for error in errors) / n
    mae_manual = sum(abs(error) for error in errors) / n

    mse_sklearn = mean_squared_error(y_true, y_pred)
    mae_sklearn = mean_absolute_error(y_true, y_pred)

    print('Zadanie 1: MSE i MAE')
    print('Błędy:', errors)
    print(f'MSE ręcznie:    {mse_manual:.4f}')
    print(f'MSE sklearn:    {mse_sklearn:.4f}')
    print(f'MAE ręcznie:    {mae_manual:.4f}')
    print(f'MAE sklearn:    {mae_sklearn:.4f}')

    assert abs(mse_manual - mse_sklearn) < 1e-12
    assert abs(mae_manual - mae_sklearn) < 1e-12
    print('Weryfikacja: wyniki są zgodne.')


if __name__ == '__main__':
    main()
