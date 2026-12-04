# Configuración Central

El archivo `config/config.yaml` centraliza los parámetros de todo el pipeline: rutas del proyecto, endpoints y datasets de SIMEM, ventana temporal, reglas de preprocesamiento causal, ingeniería de características, entrenamiento, arquitecturas de modelos, búsqueda de hiperparámetros con Optuna y evaluación.

## `config/config.yaml`

```yaml title="config/config.yaml" linenums="1"
--8<-- "config/config.yaml"
```

## Módulo de carga (`src.config`)

::: src.config
