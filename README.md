# FraudStream ML

**Detección de fraude financiero de extremo a extremo | Machine Learning Engineering + MLOps**

[![CI](https://github.com/felipegarcia123/FraudStreamML/actions/workflows/ci.yml/badge.svg)](https://github.com/felipegarcia123/FraudStreamML/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17-336791)](https://www.postgresql.org/)

FraudStream ML es un proyecto de portafolio que implementa el ciclo de vida de un sistema de detección de fraude sobre **PaySim**, un dataset de transacciones financieras simuladas: validación de datos, snapshots reproducibles, evaluación temporal de modelos, inferencia online y por lotes, persistencia en PostgreSQL, monitoreo de drift y automatización local. El objetivo es demostrar prácticas de **Data Science, ML Engineering y MLOps**, no simular un producto bancario en producción.

> **Estado:** pipeline local de inferencia, batch, monitoreo y persistencia probado con datos sintéticos; Docker Compose y scheduler implementados; primera ejecución de GitHub Actions completada exitosamente. El dataset y los modelos entrenados son artefactos locales, no se distribuyen en este repositorio.

## Resultados destacados

| Indicador | Resultado | Contexto |
|---|---:|---|
| Dataset PaySim | **6.362.620** transacciones | **8.213** fraudes; ~**0,129 %** de prevalencia global |
| Entrenamiento | **6.082.007** registros | Pasos simulados 1–520 |
| Validación | **191.147** registros | Pasos 521–631 |
| Test reservado | **89.466** registros | Pasos 632–743; evaluado una sola vez |
| Modelo elegido | **HistGradientBoosting** | Variante de features `without_step` |
| **Average Precision (test)** | **0,3560 (35,60 %)** | Métrica adecuada para desbalance; no equivale a precision |
| **Precision (test)** | **74,07 %** | Umbral elegido previamente en validación |
| **Recall (test)** | **23,96 %** | El modelo no detecta todos los fraudes |
| **F1 (test)** | **36,21 %** | Sin optimización sobre test |
| Pruebas locales | **138 unitarias + 9 de integración** | Última validación informada para la Etapa 19 |

**Interpretación:** la prevalencia de fraude cambia marcadamente entre los segmentos temporales. Los resultados de test pertenecen a un dataset sintético y no equivalen a desempeño esperado en una institución financiera. `risk_score` es un **score no calibrado**, no una probabilidad de fraude.

## Arquitectura

```mermaid
flowchart TD
  A[PaySim / CSV histórico] --> B[Contratos Pandera y perfilado]
  B --> C[Snapshot versionado y hashes SHA-256]
  C --> D[Features sin etiquetas ni señales de política]
  D --> E[Splits temporales train / validation / test]
  E --> F[Experimentos y selección congelada]
  F --> G[Modelo HistGradientBoosting verificado]
  G --> H[FastAPI: scoring online]
  G --> I[Batch scoring idempotente]
  I --> J[Predicciones verificadas]
  J --> K[(PostgreSQL Prediction Store\nbase de integración en demostraciones)]
  C --> L[Referencia estadística train]
  J --> M[Data / prediction drift]
  L --> M
  N[Scheduler local: cada hora / diario] --> I
  N --> M
  O[GitHub Actions: lint, tests e integración] -. valida código .-> H
  O -. valida código .-> I
  P[Docker Compose: API + herramientas ML] -. ejecuta .-> H
  P -. ejecuta .-> I
```

[Arquitectura y decisiones técnicas](docs/architecture.md) · [Demostración reproducible](docs/demo.md)

## Tecnologías

**Python 3.12**, pandas/scikit-learn, Pandera, FastAPI, PostgreSQL 17 (Psycopg), Docker, Docker Compose, `uv`, pytest, Ruff, GitHub Actions y scripts CLI reproducibles.

## Flujo MLOps implementado

1. **Datos y trazabilidad:** validación por bloques, snapshots con SHA-256 y separación de transacciones, etiquetas y señales de política.
2. **Modelado reproducible:** partición temporal, comparación de algoritmos, artefactos inmutables y selección por métricas de validación.
3. **Evaluación protegida:** test reservado, abierto una sola vez después de congelar modelo, features y umbral.
4. **Inferencia:** `POST /v1/score` en FastAPI y batch scoring mediante CSV `record_id,type,amount`, con hashes y reintentos idempotentes.
5. **Prediction Store:** migración aditiva `V003`, claves foráneas y escrituras transaccionales; las demostraciones se restringen a una base de integración.
6. **Monitoring:** PSI de importes y scores, distancia categórica y tasa de alertas. Lotes menores de 1.000 filas se marcan `insufficient_sample`.
7. **Operación:** contenedores Docker para API/herramientas ML, scheduler local (revisión horaria de entradas sintéticas y monitoreo diario) y CI de GitHub Actions.

## Inicio rápido — pruebas locales

Requisitos: Python 3.12 y [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --locked
uv run pytest -m 'not integration' -q
uv run ruff check .
uv run ruff format --check .
uv lock --check
```

Las pruebas de integración PostgreSQL requieren `FRAUDSTREAM_TEST_DATABASE_URL` apuntando a una base **separada y descartable** de pruebas; no apuntes a la base principal:

```bash
uv run pytest -m integration -v
```

GitHub Actions ejecuta estas comprobaciones con PostgreSQL 17 efímero. El **modelo entrenado no está incluido en Git**: para ejecutar inferencia real en local debes disponer del bundle y selección congelados, y configurar las rutas documentadas en el repositorio.

## Demo end-to-end con Docker

El proyecto utiliza dos archivos Compose separados: `compose.yaml` para el PostgreSQL existente y `compose.ml.yaml` para API/herramientas, sin recrear el servidor de datos. **No uses `docker compose down -v` ni limpiezas globales de Docker**.

Con el modelo local verificado y un `.env` configurado para integración:

```bash
docker compose --env-file .env -f compose.ml.yaml build api
docker compose --env-file .env -f compose.ml.yaml up -d --no-deps api
curl --fail http://127.0.0.1:18000/health
curl --fail http://127.0.0.1:18000/ready
curl --fail http://127.0.0.1:18000/v1/score \
  -H 'content-type: application/json' \
  -d '{"type":"TRANSFER","amount":150000.0}'
docker compose --env-file .env -f compose.ml.yaml run --rm pipeline scripts/docker_smoke.py
```

El smoke test crea **cinco transacciones sintéticas** y comprueba scoring HTTP/batch, monitoreo, persistencia y limpieza de un esquema PostgreSQL temporal. **No usa el split test.** Al finalizar puedes detener solo la API de esta etapa:

```bash
docker compose --env-file .env -f compose.ml.yaml stop api
```

Consulta [docs/demo.md](docs/demo.md) para un guion de demostración y [docs/architecture.md](docs/architecture.md) para el diseño.

## Reproducibilidad y límites

- Los artefactos de modelos, snapshots y reportes se verifican mediante manifiestos y hashes; **no** se deben reconstruir ni ajustar usando el conjunto test reservado.
- La referencia de score de monitoreo está construida con una muestra determinista de **train**, por lo que es *in-sample*. Un cambio en PSI **no demuestra por sí solo caída de desempeño**.
- Los experimentos usan datos **simulados** con cambios importantes de prevalencia temporal; el proyecto no incorpora etiquetas operativas diferidas ni mediciones en producción.
- El scheduler es **local**: solo funciona mientras el proceso y los servicios necesarios estén activos; no equivale a una ejecución cloud gestionada.
- GitHub Actions valida código, configuración y pruebas; **no despliega** automáticamente ni consume el modelo privado.

## Organización y documentación

- `src/fraudstream_ml/`: procesamiento, features, serving, batch, monitoring, persistencia y scheduler.
- `scripts/`: comandos CLI y pruebas smoke.
- `sql/migrations/`: esquema versionado de PostgreSQL.
- `.github/workflows/ci.yml`: pipeline de CI.
- `compose.yaml`, `compose.ml.yaml`, `Dockerfile`: infraestructura local.
- `tests/`: pruebas unitarias y de integración.
- `docs/technical_reference.md`: documentación técnica detallada del desarrollo original, preservada al instalar esta portada.

## Créditos

Proyecto de portafolio desarrollado por [Felipe García](https://github.com/felipegarcia123). Dataset: **PaySim**, transacciones financieras simuladas usadas con fines de aprendizaje y experimentación. No se publican datos de clientes reales.
