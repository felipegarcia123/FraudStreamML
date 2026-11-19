# FraudStream ML

Prototipo para construir una base de datos de transacciones PaySim y una ruta reproducible de datos.
El Sprint 01 comienza con la estructura del proyecto y sus herramientas de desarrollo. No incluye
entrenamiento de modelos.

## Requisitos

- Python 3.14, fijado para este workspace en `.python-version` (el proyecto acepta Python 3.12–3.14).
- [uv](https://docs.astral.sh/uv/).

## Preparar el entorno

```bash
uv sync
```

## Calidad y pruebas

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

## Perfilado y contratos de datos

El perfilador valida cada bloque con Pandera y produce un JSON determinista con conteos, faltantes,
clases, tipos de transacción, estadísticas de `amount`, cobertura de `step` y conteos de fraude por
step. Procesa 100.000 filas por bloque por defecto; el CSV original no se reescribe.

```bash
uv run python scripts/profile_dataset.py
```

El reporte se escribe en `reports/paysim_profile.json`. Para cambiar el tamaño de bloque o la ruta:

```bash
uv run python scripts/profile_dataset.py data/PS_20174392719_1491204439457_log.csv \
  --chunksize 50000 --output reports/paysim_profile.json
```

El contrato del origen exige las 11 columnas originales en orden, valida tipos, categorías de
transacción, etiquetas binarias, step positivo, montos y balances no negativos, y ausencia de
valores vacíos. `isFraud` y `isFlaggedFraud` pertenecen al contrato de origen, no al de features.
El contrato inicial de inferencia permite solo `step`, `type` y `amount`; excluye la etiqueta,
la señal de política, balances e identificadores.

## Dataset local

El CSV original se encuentra en `data/PS_20174392719_1491204439457_log.csv`. Se conserva en su
ubicación actual, no se modifica ni se copia. Todo el contenido local bajo `data/` está excluido de
Git; este README sí se versiona.

El perfil inicial encontró 6.362.620 filas, 11 columnas, ningún valor vacío, 8.213 fraudes y cinco
tipos de transacción. `step` tiene valores de 1 a 743 y representa horas simuladas de PaySim; no es
una fecha calendario. `ingested_at`, cuando se añada en una etapa posterior, representará el momento
de ingesta y no sustituirá a `step`. El dataset no incluye cuándo una etiqueta habría estado
disponible en producción; esa disponibilidad no se inferirá de `step`.

## División temporal propuesta

La siguiente división es provisional y se debe volver a revisar antes de fijarla para experimentos.
Los cortes son por valores de `step`, sin barajar transacciones:

| Segmento | `step` | Filas | Fraudes | Tasa de fraude |
| --- | ---: | ---: | ---: | ---: |
| Entrenamiento futuro | 1–520 | 6.082.007 | 5.781 | 0,095 % |
| Validación futura | 521–631 | 191.147 | 1.180 | 0,617 % |
| Evaluación reservada | 632–743 | 89.466 | 1.252 | 1,399 % |

Las tasas y tamaños varían mucho entre segmentos, y la evaluación final contiene una fracción
pequeña del total de transacciones. Esto refleja la distribución temporal del dataset y puede
hacer que la estimación sea sensible al periodo elegido. El segmento final debe permanecer fuera
del entrenamiento y de los ajustes; los límites se confirmarán tras revisar su distribución antes
de experimentar. Estas cifras son conteos observados, no una afirmación de fechas o disponibilidad
operativa de etiquetas.

## Alcance actual

Esta etapa solo inicializa la estructura Python, `uv`, Ruff, Pytest, Git y esta documentación. Los
contratos, las migraciones, la ingesta y los snapshots se implementarán en etapas posteriores.
