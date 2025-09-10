
# Tests del modelo — guía rápida

## Ejecutar
Desde la **raíz del repo** (donde están tus módulos `utils/`, `engine/`, etc.):
```
pytest -q
```
o sin el E2E (marcado como `slow`):
```
pytest -m "not slow" -q
```

## Qué cubre
- `test_labels.py`: triple barrera / etiquetas (valores válidos, sin leakage futuro).
- `test_features.py`: features sin NaNs tras warmup y sin mirar al futuro.
- `test_splitter.py`: splits temporales sin solapamiento ni desorden.
- `test_thresholds.py`: thresholds en rango razonable (ajusta función/ubicación).
- `test_e2e_minimal.py`: mini pipeline end-to-end con LogisticRegression.

> Los tests son **defensivos**: si no encuentran tus funciones (nombres distintos), **auto-skip** con mensaje. Ajusta los nombres dentro de los tests cuando consolides tus APIs.
