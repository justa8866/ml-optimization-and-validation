# ML Optimization & Validation

20 zadań z lekcji 19 kursu Data Science: funkcje straty, optymalizacja modeli i ocena jakości uczenia maszynowego w Pythonie.

## Zakres zadań

| Zadania | Tematy |
| --- | --- |
| 01–03 | MSE, MAE, wpływ wartości odstających i Log Loss |
| 04–05 | Gradient Descent i dobór współczynnika uczenia |
| 06–08 | Podział danych, standaryzacja bez wycieku danych i SGDRegressor |
| 09–10 | Regresja liniowa od zera oraz Batch, Mini-batch i Stochastic Gradient Descent |
| 11–12 | Walidacja krzyżowa, krzywe uczenia i ocena niedouczenia oraz przeuczenia |
| 13–17 | Harmonogramy learning rate, Early Stopping, GridSearchCV i momentum |
| 18–19 | Nested cross-validation oraz odporna na outliery funkcja straty Hubera |
| 20 | Pełny pipeline California Housing: EDA, porównanie modeli, tuning i raport wyników |

Każdy plik `zadanie_01.py`–`zadanie_20.py` jest osobnym skryptem.

## Uruchamianie

Wymagany jest Python oraz biblioteki wymienione w `requirements.txt`.

W PowerShell, w katalogu repozytorium:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe zadanie_01.py
```

Aby uruchomić inne zadanie, zmień nazwę pliku w ostatnim poleceniu, np. na `zadanie_20.py`.

Zadania korzystające z California Housing przy pierwszym uruchomieniu pobierają dane przez `scikit-learn` i wymagają dostępu do internetu. Zadanie 20 wykonuje porównanie modeli oraz strojenie hiperparametrów, więc może potrwać dłużej.

Skrypty z wizualizacjami zapisują wykresy PNG obok plików z kodem. Wygenerowane wykresy i lokalne środowisko Pythona są pomijane przez Git.
