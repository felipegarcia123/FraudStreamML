# Demo de portafolio — FraudStream ML

Duración orientativa: **3–5 minutos**. Demostración local con **datos sintéticos**, no una simulación de producción.

## 0. Preparación (antes de grabar)

- Confirmar que el modelo congelado y su selección estén disponibles en los directorios de artefactos **locales**.
- Tener PostgreSQL `fraudstreamml-postgres-1` saludable y la base `fraudstreamml_integration_test` configurada. No usar la base principal `fraudstream` para la demo.
- Tener `.env` con datos de integración válidos; no mostrar secretos en pantalla.
- Verificar Docker/Compose y que el puerto `127.0.0.1:18000` esté disponible.

## 1. Contexto y resultados (45 segundos)

> “FraudStream ML es un pipeline end-to-end de detección de fraude sobre 6,36 millones de transacciones sintéticas de PaySim. Construí validación y versionado de datos, entrenamiento con división temporal y una arquitectura MLOps reproducible. El modelo elegido alcanzó 35,6 % de Average Precision en el test reservado, con 74,1 % de precision y 24,0 % de recall al umbral congelado.”

Subrayar que **Average Precision** y **precision** son métricas distintas; el modelo deja fraudes sin detectar y los resultados no representan un banco real.

## 2. Arquitectura (30–45 segundos)

Abrir `docs/architecture.md` en GitHub y recorrer: PaySim → validación → snapshots → features → selección → FastAPI/batch → PostgreSQL → drift. Aclarar que GitHub Actions verifica el código y que el scheduler local busca archivos sintéticos periódicamente.

## 3. API en vivo (45 segundos)

```bash
docker compose --env-file .env -f compose.ml.yaml up -d --no-deps api
curl --fail http://127.0.0.1:18000/health
curl --fail http://127.0.0.1:18000/ready
curl --fail http://127.0.0.1:18000/v1/score \
  -H 'content-type: application/json' \
  -d '{"type":"TRANSFER","amount":150000.0}'
```

Explicar `risk_score`, `threshold`, `is_flagged` y `calibrated_probability: false`. **No** interpretar `risk_score` como probabilidad.

## 4. Smoke end-to-end (60–90 segundos)

```bash
docker compose --env-file .env -f compose.ml.yaml run --rm pipeline scripts/docker_smoke.py
```

El smoke crea un snapshot sintético, puntúa 5 transacciones, compara HTTP vs batch, genera reporte de drift y persiste/audita 5 predicciones en un esquema de integración temporal que se elimina al concluir. Es normal ver `insufficient_sample`: 5 filas son menos que el mínimo de 1.000.

Como alternativa de demostración del scheduler:

```bash
uv run python scripts/scheduler_smoke.py
```

Esperar `status: passed`, `stored_predictions: 5`, `repeat_skipped_input: true` y `database_schema_dropped: true`.

## 5. CI y cierre (30–45 segundos)

Abrir [GitHub Actions](https://github.com/felipegarcia123/FraudStreamML/actions) y enseñar la ejecución CI exitosa. Explicar que corre Ruff, pruebas unitarias/integración PostgreSQL y verificaciones de Compose, **sin requerir el modelo local y sin despliegue**.

Cerrar con: “El valor del proyecto está en la trazabilidad y reproducibilidad del recorrido completo: desde el dataset hasta las predicciones, la persistencia, el monitoreo y la automatización.”

## Comprobaciones de cierre

```bash
docker compose --env-file .env -f compose.ml.yaml stop api
git status --short
```

**No ejecutar:** `docker compose down -v`, `docker system prune`, ni migraciones sobre `fraudstream`.

## Capturas recomendadas

1. Diagrama Mermaid de arquitectura.
2. Tabla de resultados del modelo y distinción AP/precision/recall.
3. Respuesta JSON de la API.
4. Resultado `passed` del smoke test.
5. Check verde de GitHub Actions.
