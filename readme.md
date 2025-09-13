### Qué cambia
- Renombres E2E: [DAT]_data, [TRN]_models, [LOG]_logs, [CFG]_config
- MLflow: tracking en [LOG]_mlruns (o [LOG]_logs/mlruns)
- CLI única: pibot_cli.py (DAT/RSH/TRN/LIV)
- Hooks: pre-commit + ruff
- CI: GitHub Actions (lint + tests)
- Limpieza de raíz (.gitignore, mover .bat a [OPS]_scripts)

### Impacto
- Actualizar config.yaml (paths + mlflow.tracking_uri)
- Verificar que settings.S lee las rutas nuevas
- MLflow UI: usar la nueva URI

### Checklist
- [ ] `poetry lock && poetry install` ok
- [ ] `poetry run pre-commit run -a` ok
- [ ] `poetry run ruff check .` ok
- [ ] `poetry run pytest` (si hay tests)
- [ ] CLI: `python pibot_cli.py rsh cv --ticker AAPL --timeframe 5mins` ok
