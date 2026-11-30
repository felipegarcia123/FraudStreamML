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

El almacén local PostgreSQL 17 usa migraciones SQL versionadas y un ejecutor sencillo basado en
Psycopg 3. La migración V002 agrega el registro de intentos de ingesta; ambas migraciones son
repetibles y no eliminan datos existentes.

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

## Batch scoring local

El batch scorer acepta un CSV con exactamente estas columnas y en este orden: `record_id,type,amount`.
No admite etiquetas, señales de política, balances ni columnas adicionales. Los `record_id` deben
ser únicos dentro del archivo. El procesamiento lee filas de forma incremental y predice por bloques;
la comprobación global de duplicados usa SQLite temporal dentro del staging, que se elimina al
publicar correctamente. Los scores son valores de riesgo no calibrados.

El identificador `batch_id` depende del contenido del CSV y de los hashes de selección, modelo,
configuración y código. `execution_id` identifica cada publicación inicial. Repetir un batch ya
publicado verifica sus hashes y reutiliza el resultado sin volver a predecir. Staging interrumpido
permanece visible para `audit`; no se elimina automáticamente. Los lotes se publican bajo
`<output-root>/batches/<batch_id>` mediante rename atómico.

CSV sintético de ejemplo: `examples/batch/scoring_input_v1.csv`.

```bash
FRAUDSTREAM_SELECTION_ID=eb06b98a2b8faaff513a7b17e6f8c8432fdb4ee57e4036c1f73e2b1163dd58f9 \
  uv run python scripts/run_batch_scoring.py run \
  examples/batch/scoring_input_v1.csv reports/batch-scores --chunksize 2

uv run python scripts/run_batch_scoring.py verify reports/batch-scores <batch_id> \
  --input-csv examples/batch/scoring_input_v1.csv

uv run python scripts/run_batch_scoring.py audit reports/batch-scores
```

El CSV de entrada debe tratarse como datos potencialmente sensibles. Los mensajes CLI y logs no
incluyen filas ni valores de transacción. Esta etapa no conecta con PostgreSQL ni procesa datos
reales.

## Data drift y prediction drift

La referencia versionada se construye con `iter_snapshot_batches(..., split="train")`. Los histogramas
de `amount` usan bins fijos definidos en `monitoring_v1.toml` y conteos exactos del split train; la
distribución de `type` incluye todas las categorías aunque alguna tenga conteo cero. La distribución
de scores se calcula sobre una muestra uniforme determinista de train (por defecto 50.000 filas),
sin leer etiquetas para las estadísticas ni ajustar el modelo. Es una distribución in-sample, no una
estimación de calidad predictiva ni una distribución de probabilidades calibradas.

El monitor verifica los hashes del batch, referencia y selección antes de producir el reporte.
Calcula PSI para `amount` y `risk_score`, distancia de variación total para `type`, y el cambio
absoluto de la tasa `is_flagged` usando el umbral congelado. Los límites warning/alert y el tamaño
mínimo de lote están versionados en `src/fraudstream_ml/configs/monitoring_v1.toml`. Son umbrales
heurísticos para orientar investigación: no son pruebas estadísticas ni demuestran deterioro del
modelo. Lotes bajo el mínimo aparecen como `insufficient_sample`; sus señales siguen visibles, pero
no permiten una conclusión fiable.

Los builders y reportes se publican como bundles inmutables con hashes y staging auditable. Los
reintentos idénticos verifican y reutilizan los bundles publicados; los staging interrumpidos se
conservan para auditoría. Los datos de entrada no se copian al reporte. La verificación del snapshot
lee el artefacto comprimido completo por integridad; solo filas del split train entran a las
estadísticas. El monitor no accede a PostgreSQL, no evalúa test y no vuelve a entrenar.

Pruebas locales totalmente sintéticas:

```bash
uv run pytest tests/test_monitoring.py -q
```

CLI disponible para referencias y lotes publicados:

```bash
uv run python scripts/monitor_drift.py build-reference \
  <snapshot_dir> reports/drift --chunksize 100000 --sample-size 50000

uv run python scripts/monitor_drift.py verify-reference \
  reports/drift <reference_id>

uv run python scripts/monitor_drift.py monitor \
  <batch_root> <batch_id> reports/drift <reference_id> reports/drift-reports

uv run python scripts/monitor_drift.py verify-report \
  reports/drift-reports <monitor_id>

uv run python scripts/monitor_drift.py audit-references reports/drift
uv run python scripts/monitor_drift.py audit-reports reports/drift-reports
```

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

## Ingesta de snapshots

La ingesta usa únicamente el artefacto materializado `data.csv.gz`; primero verifica hashes y
metadatos del snapshot, luego procesa bloques Pandera validados. Cada bloque se carga mediante
PostgreSQL `COPY` a una tabla temporal y se mueve, dentro de una transacción, a `transactions`,
`transaction_labels` y `transaction_policy_signals`. No crea archivos intermedios persistentes.
La identidad continúa siendo `(source_sha256, source_record_number)`, el ordinal 1-based dentro del
CSV asociado al hash, no un ID empresarial global.

Los conflictos con una identidad existente se comparan campo a campo: un reintento idéntico inserta
cero duplicados; si los datos difieren, el bloque se revierte y el intento queda marcado como
fallido. Cada bloque confirmado es durable. Tras una interrupción se puede reejecutar el comando:
las filas ya cargadas se validan y omiten, y los bloques restantes continúan. Los conteos de
transacciones, etiquetas y señal de política se registran por intento en `snapshot_ingestion_runs`.
Las disponibilidades de etiqueta y observación de política quedan nulas; no se derivan de `step`.

Antes de ejecutar, inicia PostgreSQL y aplica la migración V002:

```bash
docker compose up -d --wait postgres
set -a
source .env
set +a
uv run python scripts/migrate_db.py
```

Primero ejecuta una ingesta limitada, por ejemplo 1.000 filas:

```bash
uv run python scripts/ingest_dataset.py \
  data/snapshots/16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b \
  --max-rows 1000 --chunksize 1000
```

La salida JSON incluye el `run_id`, estado, filas leídas, filas insertadas y duración. Repetir este
comando es seguro. Las pruebas de integración usan una base descartable indicada por
`FRAUDSTREAM_TEST_DATABASE_URL` y crean un esquema aislado:

```bash
FRAUDSTREAM_TEST_DATABASE_URL="$TEST_DATABASE_URL" uv run pytest -m integration
```

Verifica conteos y métricas con SQL:

```sql
SELECT r.run_id, r.source_sha256, r.status, r.expected_row_count, r.rows_read,
       r.transaction_rows_inserted, r.label_rows_inserted,
       r.policy_rows_inserted, r.started_at, r.finished_at
FROM snapshot_ingestion_runs AS r
ORDER BY r.run_id DESC;

SELECT 'transactions' AS table_name, count(*) AS row_count
FROM transactions WHERE source_sha256 = '16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b'
UNION ALL
SELECT 'transaction_labels', count(*) FROM transaction_labels
WHERE source_sha256 = '16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b'
UNION ALL
SELECT 'transaction_policy_signals', count(*) FROM transaction_policy_signals
WHERE source_sha256 = '16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b';

SELECT pg_size_pretty(pg_database_size(current_database())) AS database_size;
```

La carga completa requiere una orden explícita con `--all`; no se ejecuta automáticamente:

```bash
uv run python scripts/ingest_dataset.py \
  data/snapshots/16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b \
  --all --chunksize 10000
```

Antes de autorizarla, comprueba espacio libre con `df -h .` y el tamaño ocupado por la base con la
consulta anterior. Los bloques se confirman por separado para limitar memoria y permitir reintentos;
por ello, una interrupción deja bloques previos confirmados, pero nunca una mitad de bloque. El
tiempo total y el crecimiento del volumen dependen del equipo, índices y configuración PostgreSQL;
se deben medir en el entorno local tras la prueba pequeña.

## Validación integral de datos

`scripts/validate_dataset.py` verifica el snapshot completo en bloques y, si se proporciona una
conexión, contrasta en una transacción PostgreSQL de solo lectura el prefijo ya importado. El
reporte JSON se guarda por defecto en `reports/end_to_end_validation.json`, ruta excluida de Git.
Incluye hashes, filas escaneadas, clases y tipos por partición, y distingue los conteos del snapshot
completo de la cobertura parcial de PostgreSQL. No ingiere datos.

Genera primero el reporte del snapshot completo sin abrir una conexión PostgreSQL:

```bash
uv run python scripts/validate_dataset.py \
  data/snapshots/16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b \
  --snapshot-only
```

Para completar la comparación de PostgreSQL, el comando requiere una conexión `DATABASE_URL` y
lee solamente los registros existentes para ese hash. No ejecuta migraciones ni escrituras:

```bash
set -a
source .env
set +a
uv run python scripts/validate_dataset.py \
  data/snapshots/16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b \
  --database-url "$DATABASE_URL"
```

La comparación procesa el snapshot por bloques y coteja identidad, atributos, etiquetas y señal de
política con las filas cargadas. También verifica registro del snapshot, prefijos de ordinales sin
duplicados, cobertura de etiquetas y señales, migraciones aplicadas y columnas de
`inference_features_v1`. La vista debe exponer exactamente `step`, `type` y `amount`. Las
transacciones de auditoría usan `REPEATABLE READ, READ ONLY`. El reporte incluye la historia de
intentos de ingesta para distinguir carga parcial, completa y fallida.

Los cortes provisionales `train` (steps 1–520), `validation` (521–631) y `test` (632–743) son
horas ordinales simuladas, no fechas. El orden temporal evita mezclar pasos futuros dentro del
entrenamiento, pero PaySim es un simulador y la prevalencia de fraude y los tipos de operación
cambian entre periodos. La validación puede usarse para selección; el test final debe mantenerse
reservado. El dataset no informa cuándo una etiqueta estuvo disponible, así que no se puede
afirmar que estos cortes reproduzcan el retraso operativo de etiquetas.

Las pruebas unitarias no requieren PostgreSQL. Las pruebas `integration` crean un esquema temporal
con nombre aleatorio y lo eliminan al terminar; para ejecutarlas usa una base descartable indicada
por `FRAUDSTREAM_TEST_DATABASE_URL`:

```bash
FRAUDSTREAM_TEST_DATABASE_URL="$TEST_DATABASE_URL" uv run pytest -m integration
```

## Feature engineering reproducible

La configuración versionada está en `src/fraudstream_ml/configs/features_v1.toml`. Define como únicas entradas
permitidas `step`, `type` y `amount`; excluye la etiqueta, la señal de política, los cuatro balances
y los identificadores de origen/destino. La transformación es fija, no aprende parámetros de los
datos: `type` usa cinco columnas one-hot en orden explícito, las categorías desconocidas se rechazan,
`amount` conserva su valor como `float64` sin escalado y `step` se puede incluir o excluir.

La variante `without_step` permite comparar el pipeline sin la hora simulada. Ambas variantes
comparten el resto de las reglas y el mismo código para entrenamiento e inferencia. El generador
`iter_snapshot_batches` verifica el snapshot, valida cada bloque con Pandera y emite `X`, `y`, los
ordinales de registro y `step` como metadatos separados. Ninguna columna de etiqueta o política
entra en `X`. Cada lote incluye SHA-256 del snapshot, versión del contrato, versión y hash de la
configuración. No se escriben copias del dataset ni se carga entero en memoria.

Ejemplo para consumir solo train en bloques:

```python
from fraudstream_ml.features import iter_snapshot_batches, load_feature_config

config = load_feature_config(variant="with_step")
for batch in iter_snapshot_batches(
    "data/snapshots/16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b",
    config,
    split="train",
    chunksize=50000,
):
    X, y = batch.X, batch.y  # target separada; aún no se entrena ningún modelo
```

Para inferencia, aplica `transform_features` a las columnas devueltas por
`inference_features_v1`; la vista ya expone solo `step`, `type` y `amount`. El tratamiento de
`amount` es identidad en `float64`, igual al contrato Pandera actual; PaySim contiene valores a
centavos, pero IEEE-754 no representa todos los decimales exactamente. Si una etapa futura requiere
aritmética monetaria exacta, debe introducirse como una nueva versión explícita de transformación.

Las particiones train (1–520), validation (521–631) y test (632–743) están declaradas en la
configuración y se validan como intervalos contiguos y no solapados. La selección usa `step` de cada
transacción, por lo que todas las transacciones del mismo step quedan juntas. La auditoría streaming
comprueba que todas las filas pertenecen a un intervalo y que la suma de conteos cubre el snapshot.
Son horas ordinales simuladas, no fechas reales. Las tasas de fraude observadas en el snapshot
completo son aproximadamente 0,095 %, 0,617 % y 1,399 %, respectivamente; esta deriva del simulador
puede afectar la evaluación. Las particiones son además muy desiguales en tamaño: train contiene
6.082.007 filas, validation 191.147 y test 89.466; el fraude es extremadamente infrecuente en train
y su prevalencia aumenta en los periodos posteriores.

La variante `with_step` puede aprender una dependencia de hora que aproveche patrones propios del
simulador. Se debe comparar con `without_step` y reportar los resultados por periodo; no interpretar
`step` como calendario ni asumir que esta señal se generaliza a producción. PaySim no proporciona
tiempo de disponibilidad de las etiquetas, así que el corte no modela por sí solo el retraso real de
etiquetado.

El futuro entrenamiento debe recorrer `split="train"` para ajustar cualquier transformación con
parámetros, congelar esos parámetros y luego evaluar/seleccionar en `split="validation"`. El test
(steps 632–743) se reserva para una evaluación final después de fijar modelo e hiperparámetros; no
debe alimentar selección, ajuste ni decisiones iterativas. En la Etapa 8 no se ajusta ningún
transformador ni se entrena un modelo. Cada split se procesa por bloques y una pasada independiente;
no se materializa una copia completa del dataset.

Comandos de calidad:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

## Alcance actual

El Sprint 01 implementa contratos, perfilado, snapshots materializados, esquema PostgreSQL e ingesta
reanudable por bloques y validación integral de datos. Sprint 02 implementa preparación reproducible
de features, particionado temporal y código para entrenar un baseline lineal por bloques; XGBoost y
el entrenamiento automático permanecen fuera del alcance.

## Baseline lineal de fraude

El baseline de Sprint 02 compara una referencia constante con dos variantes incrementales de
`SGDClassifier(loss="log_loss")`: `with_step` y `without_step`. Las estadísticas de escalado y los
pesos inversos de clase se calculan solo con train. El estimador se actualiza por bloques; validation
se usa para Average Precision, métricas al umbral que maximiza F1 y Recall@1000. La selección usa
mayor Average Precision en validation y favorece `without_step` en un empate. Test no se lee durante
el entrenamiento y se reserva para una evaluación final.

El artefacto JSON pequeño combina las métricas de ambas variantes con los coeficientes y el escalado
del candidato seleccionado. Registra hash del snapshot y configuraciones, semilla, versiones y
parámetros. `/reports/` está excluido de Git. Repetir el comando con las mismas versiones, snapshot,
configuración, semilla y tamaño de bloque debe producir el mismo contenido JSON.

El artefacto usa pesos de clase inversos de train; por ello, sus scores no deben interpretarse como
probabilidades calibradas. El umbral que maximiza F1 en validation es un criterio inicial, no una
política de alertas aprobada. El K operativo queda fijado en 1.000 para poder comparar variantes.
`amount` tiene una cola extrema y StandardScaler es sensible a valores atípicos; un baseline lineal
puede quedar limitado aunque el escalado use solo estadísticas de train.

El límite de memoria operativo es un chunk de 50.000 filas. La matriz densa del modelo ocupa como
máximo cerca de 2,8 MB por variante (`50.000 × 7 × 8` bytes); los coeficientes y estadísticas son
mínimos. Pandas conserva temporalmente el chunk fuente y sus features, así que se reserva un margen
de proceso de 256 MiB y se puede reducir `--chunksize` en equipos más limitados. Ninguna partición
completa se escribe a disco.

El primer entrenamiento real es explícito y no se ejecuta como parte de las pruebas:

```bash
uv sync
uv run python scripts/train_baseline.py \
  data/snapshots/16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b \
  --output reports/baseline_model.json --chunksize 50000 --seed 42
```

## Framework de experimentación

`src/fraudstream_ml/configs/experiments_v1.toml` registra identificadores, versiones, estrategia,
parámetros y estimación conservadora de memoria por candidato. El runner carga features del snapshot
mediante el split solicitado, calcula escalado y pesos solo con train, y evalúa validation completo.
No tiene ruta de lectura de test. El catálogo incluye SGD, árbol, Random Forest, Extra Trees e
HistGradientBoosting de scikit-learn; XGBoost, LightGBM y CatBoost aparecen deshabilitados y no añaden
dependencias hasta implementarlos/activarlos explícitamente.

Las ejecuciones `pilot_train` seleccionan uniformemente, sin reemplazo, posiciones de train con
semilla fija. El reporte identifica filas disponibles/usadas y hash de los ordinales muestreados; los
pilots no son elegibles para leaderboard oficial. Validation siempre se evalúa completa. Las
ejecuciones `full_train` incrementales usan bloques; los estimadores materializados requieren
`--max-memory-mib`, pasan un preflight conservador y nunca cambian silenciosamente a un subconjunto.
El límite es una estimación, no un hard limit del sistema operativo; los reportes conservan RSS
máximo medido y duración para ajustar presupuestos futuros.

La identidad ahora tiene dos niveles. `experiment_id` es el SHA-256 completo de la configuración,
snapshot, variante, parámetros, semilla, protocolo, hashes de los módulos de ejecución y `uv.lock`,
versiones del entorno y procedencia Git. `run_id` es un UUID distinto para cada intento, incluso si
se repite el mismo experimento. La huella conserva commit y estado del árbol; un árbol dirty queda
marcado como no reproducible limpio e incluye solo un hash del cambio local, nunca sus contenidos ni
rutas personales.

Cada run moderno se prepara en un directorio único bajo `artifacts/experiments/.staging/`, con
`attempt.json` creado antes de empezar el ajuste. Después guarda `model.pkl`, `report.json`,
`reproduction.json` y `manifest.json`, verifica sus hashes y publica el directorio completo mediante
un rename atómico en `artifacts/experiments/runs/<run_id>/`. Si el proceso se interrumpe, el staging
queda visible y no aparece como ejecución publicada. Una colisión o un lock existente causa error;
no se reemplaza un bundle publicado. El filesystem no impide que alguien altere manualmente también
el manifiesto, por lo que `--verify-run` debe usarse para comprobar los archivos antes de consumo.
`--audit-store` muestra runs publicados inválidos, staging no publicado y locks. Si el proceso termina
de forma abrupta mientras mantiene el lock, el lock queda presente y bloquea nuevas publicaciones;
se inspecciona primero con esa orden y no se elimina automáticamente.

`artifacts/experiments/leaderboard.json` es un índice derivado de bundles publicados y verificados.
Se puede regenerar; los runs inválidos se enumeran y se excluyen. Pilotos y entrenamientos completos
permanecen separados y solo `full_train` puede ser elegible para comparación oficial. El leaderboard
histórico de `reports/experiments/` y los artefactos anteriores permanecen legacy; verificar un
reporte legacy no lo promueve a run moderno.

Lista candidatos, verifica el artefacto legacy del piloto y reconstruye el leaderboard moderno:

```bash
uv run python scripts/run_experiment.py --list-candidates
uv run python scripts/run_experiment.py \
  --verify-legacy-report reports/experiments/ee89a7752f55bb536ccd.json
uv run python scripts/run_experiment.py --rebuild-leaderboard
uv run python scripts/run_experiment.py --audit-store
```

El verificador legacy comprueba el SHA-256 del modelo contra el reporte y no escribe ni migra esos
archivos. La opción explícita `--import-baseline` sigue registrando el baseline antiguo en el índice
legacy indicado por `--reports-dir`; no lo añade al leaderboard moderno.

Ejecuta un piloto pequeño con validation completa:

```bash
uv run python scripts/run_experiment.py \
  data/snapshots/16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b \
  --candidate decision_tree --variant without_step --mode pilot_train \
  --pilot-train-rows 50000 --seed 42 --chunksize 10000 \
  --artifacts-dir artifacts/experiments
```

Verifica un run publicado sin cargarlo en memoria como modelo:

```bash
uv run python scripts/run_experiment.py \
  --verify-run <run_id> --artifacts-dir artifacts/experiments
```

Una ejecución completa materializada exige definir explícitamente un presupuesto después de comprobar
la RAM disponible. Por ejemplo, si el límite aprobado localmente es 4096 MiB:

```bash
uv run python scripts/run_experiment.py \
  data/snapshots/16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b \
  --candidate extra_trees --variant without_step --mode full_train \
  --max-memory-mib 4096 --seed 42 --chunksize 50000 \
  --artifacts-dir artifacts/experiments
```

SGD también puede ejecutarse completo por bloques, pero sigue siendo una orden explícita:

```bash
uv run python scripts/run_experiment.py \
  data/snapshots/16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b \
  --candidate sgd_logistic --variant without_step --mode full_train \
  --seed 42 --chunksize 50000 --artifacts-dir artifacts/experiments
```

## PostgreSQL Prediction Store

La migración aditiva `V003__prediction_store.sql` crea `prediction_batches` y
`transaction_predictions`; no altera las tablas del warehouse. Cada predicción conserva la identidad
exacta `(source_sha256, source_record_number)` y tiene una FK hacia `transactions`. Para que esa
relación sea verificable, el `record_id` del CSV de scoring debe tener el formato
`<source_sha256>:<source_record_number>`, con ordinal basado en uno. El importador rechaza IDs
genéricos y no intenta inferir su relación por el orden de filas.

La clave idempotente es `(batch_id, source_sha256, source_record_number)`. Un reintento idéntico se
reutiliza; si el mismo lote intenta asociar score, umbral, flag o procedencia diferentes, la
transacción completa falla. Un lote distinto se conserva como otra ejecución de scoring. El almacén
solo importa batches publicados que pasan `verify_batch`, coinciden con la selección congelada y
además pasan la verificación de selección y bundle; no carga el modelo ni vuelve a calcular scores.
Las filas se leen en chunks y las señales de labels/policy no forman parte del contrato de importación.

Para pruebas de integración, configura explícitamente `FRAUDSTREAM_TEST_DATABASE_URL` con una base
local descartable. La suite crea y elimina un esquema con nombre aleatorio dentro de esa base; nunca
usa `DATABASE_URL`. El CLI de esta etapa solo acepta `FRAUDSTREAM_TEST_DATABASE_URL` por diseño.
Las pruebas crean sus tablas mediante el migrador dentro del esquema de prueba y no ejecutan
migraciones productivas.

```bash
FRAUDSTREAM_TEST_DATABASE_URL="$TEST_DATABASE_URL" uv run pytest -m integration
FRAUDSTREAM_TEST_DATABASE_URL="$TEST_DATABASE_URL" uv run python scripts/store_predictions.py migrate-integration
FRAUDSTREAM_TEST_DATABASE_URL="$TEST_DATABASE_URL" uv run python scripts/store_predictions.py persist \
  artifacts/batches "$BATCH_ID" --chunksize 1000
FRAUDSTREAM_TEST_DATABASE_URL="$TEST_DATABASE_URL" uv run python scripts/store_predictions.py audit \
  --transaction "$SOURCE_SHA256:$SOURCE_RECORD_NUMBER"
FRAUDSTREAM_TEST_DATABASE_URL="$TEST_DATABASE_URL" uv run python scripts/store_predictions.py audit \
  --batch-id "$BATCH_ID"
FRAUDSTREAM_TEST_DATABASE_URL="$TEST_DATABASE_URL" uv run python scripts/store_predictions.py audit \
  --model-run-id 56f895ec207e4e1fbea55695c43a18c0 \
  --selection-id eb06b98a2b8faaff513a7b17e6f8c8432fdb4ee57e4036c1f73e2b1163dd58f9
```

`persist` no aplica migraciones automáticamente. En esta etapa se limita de forma intencional a la
base de integración; no configura conexión de producción. Un score no representa una probabilidad
calibrada. La unicidad impide duplicar una fila dentro del mismo batch y permite conservar batches
separados como eventos auditables.

## Docker local de inferencia y monitoreo

`Dockerfile` construye una imagen de Python 3.12.16 con dependencias fijadas por `uv.lock`, sin las
dependencias de desarrollo y con usuario no root. La imagen se comparte entre `api` y `pipeline`.
Los directorios de runs y selections se montan de solo lectura: la imagen no copia ni duplica los
modelos. `.dockerignore` excluye datasets, reportes, artefactos, secretos, tests y entornos locales
del contexto de build.

`compose.ml.yaml` es independiente del Compose que administra PostgreSQL. Declara solo la API y el
servicio de herramientas, usa la red externa ya existente `fraudstreamml_default` y no declara el
servicio PostgreSQL ni su volumen. La API se publica solo en loopback en el puerto 18000 por defecto;
usa un worker y tiene límites de 2 GiB RAM y 2 CPU. El servicio `pipeline` comparte la imagen, monta
el modelo y snapshots en modo lectura, escribe outputs en el volumen `fraudstreamml_ml_runtime` y
recibe únicamente la URL de integración. Dentro de Docker, el cliente traduce la URL local validada
a `postgres:5432` en esa red; exige una base cuyo nombre identifique `test` o `integration`.

Antes de arrancar, `.env` debe tener `FRAUDSTREAM_TEST_DATABASE_URL` apuntando a una base separada.
`.env.example` usa `fraudstreamml_integration_test`; no copies el URL de `DATABASE_URL` sobre esa
variable. Los artefactos seleccionados deben existir en `artifacts/experiments` y
`artifacts/selections` en el host.

Construye la imagen y arranca solo la API:

```bash
docker compose --env-file .env -f compose.ml.yaml build api
docker compose --env-file .env -f compose.ml.yaml up -d --no-deps api
docker compose --env-file .env -f compose.ml.yaml ps
curl --fail http://127.0.0.1:18000/health
curl --fail http://127.0.0.1:18000/ready
curl --fail http://127.0.0.1:18000/v1/score \
  -H 'content-type: application/json' \
  -d '{"type":"TRANSFER","amount":150000.0}'
```

Ejecuta la prueba end-to-end sintética mientras la API está lista:

```bash
docker compose --env-file .env -f compose.ml.yaml run --rm pipeline scripts/docker_smoke.py
```

El smoke crea cinco filas PaySim sintéticas con steps 1–5, construye un snapshot temporal, referencia
de drift usando solo train, genera un batch, compara un score HTTP con batch, produce y verifica un
reporte de drift, y persiste/audita las cinco predicciones en un esquema UUID temporal dentro de la
base de integración. Al terminar, elimina únicamente ese esquema. No utiliza el snapshot PaySim real,
test, ni las tablas de `fraudstream`.

Para usar las herramientas con archivos propios, móntalos explícitamente en modo lectura y guarda
los resultados en el volumen runtime. Por ejemplo, para construir una referencia desde un snapshot
existente:

```bash
: "${SNAPSHOT_PATH:?set SNAPSHOT_PATH to a mounted snapshot directory}"
docker compose --env-file .env -f compose.ml.yaml run --rm pipeline \
  scripts/monitor_drift.py build-reference \
  "$SNAPSHOT_PATH" /app/runtime/drift-reference
```

Batch scoring, monitor y Prediction Store se ejecutan con la misma imagen:

```bash
: "${INPUT_DIRECTORY:?set INPUT_DIRECTORY to a host directory containing the CSV}"
: "${INPUT_CSV:?set INPUT_CSV to the CSV filename inside INPUT_DIRECTORY}"
: "${BATCH_ID:?set BATCH_ID to the published batch identifier}"
: "${REFERENCE_ID:?set REFERENCE_ID to the published reference identifier}"
docker compose --env-file .env -f compose.ml.yaml run --rm \
  -v "$INPUT_DIRECTORY:/app/input:ro" pipeline \
  scripts/run_batch_scoring.py run "/app/input/$INPUT_CSV" /app/runtime/batches

docker compose --env-file .env -f compose.ml.yaml run --rm pipeline \
  scripts/monitor_drift.py monitor \
  /app/runtime/batches "$BATCH_ID" \
  /app/runtime/drift-reference "$REFERENCE_ID" \
  /app/runtime/drift-reports

docker compose --env-file .env -f compose.ml.yaml run --rm pipeline \
  scripts/store_predictions.py persist /app/runtime/batches "$BATCH_ID"
```

La entrada batch debe usar `record_id=<source_sha256>:<source_record_number>` y las transacciones
deben existir en la base de integración para que la FK las valide. `pipeline` no recibe
`DATABASE_URL`. Para detener solo la API creada por este Compose:

```bash
docker compose --env-file .env -f compose.ml.yaml stop api
```

No hay un servicio PostgreSQL en `compose.ml.yaml`; `stop api` no detiene el contenedor
`fraudstreamml-postgres-1`. Los outputs manuales permanecen en el volumen runtime, y los artefactos
del modelo permanecen en los mounts host de solo lectura.

## CI y scheduler local

`.github/workflows/ci.yml` ejecuta lint, formato, verificación de `uv.lock`, pruebas unitarias y
pruebas PostgreSQL en push y pull request. Las pruebas de integración usan un servicio PostgreSQL
17 efímero de GitHub Actions con `fraudstreamml_integration_test` y credenciales exclusivas del job;
no leen `.env`, el modelo local, ni requieren secretos. El workflow valida ambos archivos Compose y
no despliega ni entrena.

El scheduler es un proceso local, sin servicio externo. Revisa cada hora
`runtime/scheduler/inbox/` y acepta archivos cuyo nombre termine en `.synthetic.csv`. Para evitar
leer una escritura parcial, genera el CSV con otro nombre y renómbralo al nombre final cuando esté
completo. El CSV debe cumplir el contrato batch `record_id,type,amount`; cada `record_id` debe tener
la forma `<snapshot_sha256>:<source_record_number>` y referirse a una transacción sintética ya
registrada en `fraudstreamml_integration_test`. Labels y señales de política no forman parte del
contrato de scoring. El scheduler solo acepta `FRAUDSTREAM_TEST_DATABASE_URL`, que debe apuntar a una
base local identificada como test o integration; nunca utiliza `DATABASE_URL`.

Antes de iniciarlo, configura la URL de integración en `.env` y carga sus variables en el shell:

```bash
set -a
source .env
set +a
```

Inicializa las tablas una vez en la base de integración. El comando rechaza destinos fuera de una
base local `test` o `integration`; no usa `DATABASE_URL`:

```bash
uv run python scripts/store_predictions.py migrate-integration
```

Genera o identifica una referencia de monitoring construida exclusivamente desde el split train y
copia su ID de la salida:

```bash
: "${SNAPSHOT_PATH:?set SNAPSHOT_PATH to a local snapshot directory}"
uv run python scripts/monitor_drift.py build-reference \
  "$SNAPSHOT_PATH" runtime/drift-reference
```

Inicia el polling horario; el monitoreo de todos los batches publicados se ejecuta cada 24 horas.
State y eventos van bajo `runtime/`, que está ignorado por Git:

```bash
: "${REFERENCE_ID:?copy the reference_id from build-reference output}"
uv run python scripts/run_scheduler.py \
  --inbox runtime/scheduler/inbox \
  --batch-root runtime/batches \
  --reference-root runtime/drift-reference \
  --reference-id "$REFERENCE_ID" \
  --report-root runtime/drift-reports \
  --state-path runtime/scheduler/state.json \
  --events-path runtime/scheduler/events.jsonl
```

Para una ejecución manual inmediata usa los mismos argumentos y agrega `--once`. El scheduler mantiene
un lock de proceso, guarda su estado con reemplazo atómico y registra solo hashes, identificadores,
conteos, estados y tipos de error; no registra filas de transacciones ni mensajes de excepción que
pudieran contener datos. Batch scoring, persistencia y reportes de monitoring reutilizan las
identidades idempotentes e inmutables existentes. Detén el modo continuo con `Ctrl-C`.

Prueba el flujo programado con el modelo congelado y cinco filas sintéticas. El smoke crea y elimina
un esquema UUID temporal en la base de integración, comprueba la segunda ejecución idempotente y no
usa el snapshot PaySim, test ni `fraudstream`:

```bash
uv run python scripts/scheduler_smoke.py
```

El smoke requiere que los artefactos locales de la selección congelada estén disponibles. No es un
paso de CI porque estos artefactos se mantienen fuera del repositorio.
