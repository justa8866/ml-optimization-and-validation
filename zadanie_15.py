"""Lekcja 19, zadanie 15: GridSearchCV dla SGDRegressor na California Housing."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main():
    X, y = fetch_california_housing(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', SGDRegressor(random_state=42, tol=1e-4)),
    ])
    schedules = ['constant', 'optimal', 'adaptive']
    eta_values = [0.001, 0.01, 0.1]
    iterations = [500, 1000, 2000]
    param_grid = {
        'model__learning_rate': schedules,
        'model__eta0': eta_values,
        'model__max_iter': iterations,
    }
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring='neg_mean_squared_error',
        cv=3,
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    test_prediction = search.predict(X_test)

    print('GridSearchCV: 3 × 3 × 3 = 27 konfiguracji (3-fold CV).')
    print('Najlepsze hiperparametry:', search.best_params_)
    print(f'Najlepszy średni MSE w CV: {-search.best_score_:.5f}')
    print(f'MSE na zbiorze testowym: {mean_squared_error(y_test, test_prediction):.5f}')
    print(f'R² na zbiorze testowym:  {r2_score(y_test, test_prediction):.5f}')
    print("Uwaga: dla harmonogramu 'optimal' SGDRegressor ignoruje eta0; "
          'dlatego część ustawień jest równoważna.')

    # Heatmapa: dla każdego (schedule, eta0) najlepszy wynik spośród max_iter.
    matrix = np.full((len(schedules), len(eta_values)), np.nan)
    for params, mean_score in zip(search.cv_results_['params'],
                                  search.cv_results_['mean_test_score']):
        i = schedules.index(params['model__learning_rate'])
        j = eta_values.index(params['model__eta0'])
        value = -mean_score
        if np.isnan(matrix[i, j]) or value < matrix[i, j]:
            matrix[i, j] = value

    fig, ax = plt.subplots(figsize=(9, 5))
    image = ax.imshow(matrix, aspect='auto', cmap='viridis_r')
    ax.set_xticks(range(len(eta_values)), [str(value) for value in eta_values])
    ax.set_yticks(range(len(schedules)), schedules)
    ax.set(xlabel='eta0', ylabel='Harmonogram learning_rate',
           title='Najlepszy CV MSE (minimum po max_iter)')
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f'{matrix[i, j]:.3g}', ha='center', va='center',
                    color='white' if matrix[i, j] > np.nanmedian(matrix) else 'black')
    fig.colorbar(image, ax=ax, label='MSE (mniej = lepiej)')
    fig.tight_layout()
    output = Path(__file__).with_suffix('.png')
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f'Heatmapa zapisana: {output.name}')


if __name__ == '__main__':
    main()
