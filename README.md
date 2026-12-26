![StreamLoop](docs/portfolio/cover.png)

**Español** · [English](README.en.md)

![Python · pandas · scikit-learn · Jupyter](docs/portfolio/stack.svg)

## ¿A cuántos clientes que se irán podemos detectar?

StreamLoop compara dos modelos Random Forest sobre 7.043 clientes de [IBM Telco](data/raw/Telco-Customer-Churn.csv). El objetivo es detectar más bajas antes de ofrecer una acción de retención.

[Notebook](streamloop_churn_tuning.ipynb) · [Informe](tuning_report.md) · [Métricas](reports/metrics.json)

## Resultados en 1.409 casos de prueba

| Modelo | Sensibilidad | Precisión | F1 | ROC AUC |
|---|---:|---:|---:|---:|
| Inicial | 47,59 % | 61,17 % | 0,5353 | 0,8160 |
| Ajustado | **81,55 %** | 46,85 % | 0,5951 | 0,8302 |

Por cada 100 bajas reales, el modelo ajustado identifica unas 82 frente a 48. A cambio, solo unas 47 de cada 100 alertas corresponden a bajas reales. Antes de elegir el modelo para una campaña habría que comparar el coste de contactar a un cliente con el coste de perderlo.

## Cómo reproducir el análisis

El [entrenamiento](src/train.py) reserva 5.634 registros para ajustar el modelo. RandomizedSearchCV explora combinaciones y GridSearchCV refina la búsqueda con cinco particiones estratificadas. La imputación, el escalado y la codificación se ajustan dentro de cada partición.

Usa Python 3.10+ y uv desde la raíz. El último comando vuelve a entrenar y sobrescribe el modelo y los resultados.

~~~bash
uv sync --locked
uv run pytest -q
uv run python -m src.train
~~~

Las [pruebas](tests/test_training.py) verifican la separación de datos y el preprocesamiento. El conjunto local procede de [IBM](https://github.com/IBM/telco-customer-churn-on-icp4d).
