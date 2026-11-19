# FraudStream ML

Prototipo para construir una base de datos de transacciones PaySim y una ruta reproducible de datos.
El Sprint 01 comienza con la estructura del proyecto y sus herramientas de desarrollo. No incluye
entrenamiento de modelos.

## Requisitos

- Python 3.12, fijado para este workspace en `.python-version` y `pyproject.toml`.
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

## PostgreSQL Data Warehouse

La Etapa 3 define un almacén local PostgreSQL 17 con migraciones SQL versionadas y un ejecutor
sencillo basado en Psycopg 3. No se cargan transacciones en esta etapa.

### Iniciar y verificar PostgreSQL

```bash
cp .env.example .env
docker compose up -d --wait postgres
docker compose ps

set -a
source .env
set +a
docker compose exec postgres pg_isready -U "$POSTGRES_USER" -d "$POSTGRES_DB"
```

`.env.example` contiene credenciales ficticias solo para desarrollo local. `.env` está excluido de
Git. No reutilices esos valores fuera de una base de datos local desechable.

### Aplicar y verificar migraciones

```bash
set -a
source .env
set +a
uv run python scripts/migrate_db.py
uv run pytest
```

El ejecutor crea `schema_migrations`, serializa ejecuciones concurrentes y registra el SHA-256 de
cada archivo SQL. Repetirlo omite versiones ya aplicadas; si cambia el contenido de una migración
aplicada, falla y requiere crear una migración nueva.

Las pruebas marcadas `integration` usan un esquema temporal dentro de la base indicada por
`FRAUDSTREAM_TEST_DATABASE_URL`; si esa variable no está definida, se omiten.

Las tablas `transactions`, `transaction_labels` y `transaction_policy_signals` mantienen separados
atributos, etiquetas y señal de política. `inference_features_v1` expone únicamente `step`, `type`
y `amount`. Las columnas de balances y nombres se conservan como atributos de origen, pero quedan
fuera de esa vista. La clave de un registro es `(source_sha256, source_record_number)`: el número
es el ordinal 1-based del registro CSV después del encabezado, no un ID empresarial global.

`step` sigue siendo la hora simulada de PaySim. `ingested_at`, `registered_at` y los tiempos de
registro reflejan el reloj de la base de datos. `label_available_at` y `signal_observed_at` son
nulos mientras no exista un tiempo observado; no se calculan a partir de `step`.

Para detener PostgreSQL sin borrar los datos persistidos:

```bash
docker compose down
```

## Snapshots versionados

Los snapshots son materializados y autocontenidos: cada directorio contiene `data.csv.gz`,
`manifest.json` y `manifest.json.sha256`. El CSV original permanece en su ruta. El snapshot ID es
el SHA-256 de sus bytes originales; el manifiesto también registra el hash del artefacto comprimido,
su tamaño, la versión del contrato, el conteo de filas y el rango `step`. La compresión se realiza
por bloques y el artefacto se valida con Pandera antes de publicarlo.

Crear o verificar el mismo snapshot no sobrescribe los archivos existentes: una repetición valida y
reutiliza el directorio; si detecta alteraciones, falla. La publicación usa un directorio temporal y
un rename atómico. El artefacto gzip es una copia durable independiente del CSV original, con coste
de almacenamiento adicional comprimido. La estructura de directorios y las rutas relativas del
manifiesto permiten trasladar el snapshot a un prefijo de almacenamiento remoto en el futuro; no se
configura almacenamiento remoto en esta etapa.

```bash
uv run python scripts/create_snapshot.py \
  data/PS_20174392719_1491204439457_log.csv \
  --snapshot-dir data/snapshots

uv run python scripts/verify_snapshot.py data/snapshots/<snapshot_id>
```

El hash se calcula en streaming, se vuelve a comprobar mientras se comprime y se valida el artefacto
materializado por bloques. Esto evita cargar el dataset completo, a costa de leer el original dos
veces durante una creación nueva. Todos los artefactos bajo `data/` permanecen excluidos de Git.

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

La Etapa 4 permite crear y verificar snapshots reproducibles. No implementa ingesta a PostgreSQL,
carga de transacciones, almacenamiento remoto ni entrenamiento.
