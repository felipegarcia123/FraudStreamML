# Arquitectura técnica — FraudStream ML

## Diagrama de componentes

```mermaid
flowchart LR
  subgraph Offline[Preparación y entrenamiento offline]
    A[PaySim CSV] --> B[Pandera + perfiles]
    B --> C[Snapshots SHA-256]
    C --> D[Feature engineering]
    D --> E[Train / validation / test temporal]
    E --> F[Experimentos + leaderboard]
    F --> G[Selección congelada + modelo verificado]
  end
  subgraph Runtime[Inferencia local Docker]
    G --> H[FastAPI /v1/score]
    G --> I[Batch scorer]
    S[Scheduler: 1 h] --> I
    I --> J[Bundle de predicciones + hashes]
    J --> K[Prediction Store PostgreSQL]
  end
  subgraph Observability[Monitoreo]
    C --> L[Referencia solo train]
    L --> M[PSI + TVD + tasas de alertas]
    J --> M
    T[Scheduler: 24 h] --> M
    M --> N[Reporte inmutable + auditoría]
  end
  CI[GitHub Actions: CI] -. testea .-> Runtime
  CI -. testea .-> Offline
```

## Decisiones y contratos

| Decisión | Razón | Limitación |
|---|---|---|
| PaySim con división por `step` | Evitar mezclar periodos simulados futuros en entrenamiento | `step` no es una fecha real |
| `without_step` como variante seleccionada | Mantener transformación controlada y sin la hora simulada | Features disponibles limitadas a `amount` y `type` |
| Modelo y umbral congelados antes de test | Proteger evaluación final frente a ajuste retrospectivo | Test evaluado una sola vez |
| Batch idempotente mediante SHA-256 y manifiestos | Reintentos trazables y resultados verificables | El input debe cumplir el contrato CSV estricto |
| FK `(source_sha256, source_record_number)` | Vincular una predicción a una transacción identificable | IDs genéricos no son aptos para persistir |
| `V003` aditiva | Separar predicciones sin alterar warehouse histórico | La demo escribe solo en integración |
| Drift con PSI + distancia categórica | Detectar cambios observables | Drift no equivale a deterioro de precisión |
| Compose ML separado | No recrear ni modificar PostgreSQL existente | Depende de red y artefactos locales preexistentes |
| GitHub Actions | Reproducibilidad de tests en PR/push | No publica ni despliega modelo |

## Flujo de inferencia y persistencia

```mermaid
sequenceDiagram
  participant U as Entrada sintética CSV
  participant B as Batch scorer
  participant V as Verificador de bundle
  participant P as PostgreSQL integración
  participant M as Drift monitor
  U->>B: record_id,type,amount
  B->>B: validar + puntuar por chunks
  B-->>V: batch_id + predictions.csv + hashes
  V->>V: verificar selección y artefactos
  V->>P: persistir transaccionalmente
  P-->>V: reintento idéntico = reutilización
  V->>M: lote verificado
  M-->>U: reporte PSI / TVD / insufficient_sample
```

## Métricas de evaluación final

Test temporal: **89.466** filas, **1.252** fraudes (prevalencia **1,399 %**).

| Métrica | Valor |
|---|---:|
| Average Precision | 0,3560 |
| Precision | 0,7407 |
| Recall | 0,2396 |
| F1 | 0,3621 |
| TP / FP / FN / TN | 300 / 105 / 952 / 88.109 |
| Fraudes en Top 1000 | 395 |

El threshold fue elegido usando validation (aprox. **0,969394**) y no se reajustó con test. Los scores son **no calibrados**.

## CI y scheduler: ámbitos separados

- **CI:** ejecuta verificaciones del código en GitHub ante push/pull request, con PostgreSQL temporal; no ejecuta el scheduler del usuario ni despliega el servicio.
- **Scheduler local:** revisa `runtime/scheduler/inbox/` por `*.synthetic.csv` cada hora y monitorea cada 24 horas; exige modelo local, referencia train y base de integración configurada. No funciona si el proceso está apagado.
