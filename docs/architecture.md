# Arquitectura técnica

## Flujo y componentes

```text
SIMEM / exportaciones locales
  -> src.data.make_dataset: snapshot, manifiesto y revisiones
  -> src.data.preprocess: tablas horaria y diaria
  -> src.features.build_features: variables, particiones, escaladores y ventanas
  -> src.models.train_model y src.models.optimize: modelos y campeón
  -> src.models.predict_model: predicciones y métricas de prueba
  -> src.visualization.visualize: figuras y gradientes integrados
  -> dashboards/app.py y documentación
```

La configuración central es `config/config.yaml`. En `scripts/`, `setup_env.sh` y
`setup_env.ps1` preparan el entorno virtual en Bash y PowerShell, mientras que
`run_pipeline.sh` y `run_pipeline.ps1` encadenan el pipeline completo (ingesta,
preprocesamiento, características, entrenamiento, optimización, evaluación y figuras).
También es posible ejecutar cada etapa por separado como módulo de `src`; sus comandos
están detallados en el `README.md` de la raíz.

## Red campeona

`models/trained/champion.json` identifica `tcn`. El checkpoint `champion.pt` guarda
34 características, entrada de 96 pasos, 24 salidas puntuales, pérdida Huber y parámetros
de arquitectura: 256 canales, seis bloques, kernel 3 y dropout 0,262378.
Cada bloque residual contiene dos convoluciones causales dilatadas con normalización de
pesos; las dilataciones son 1, 2, 4, 8, 16 y 32. El campo receptivo teórico es
253 pasos, aunque la entrada efectiva se recorta a 96. La cabeza normaliza el último
estado, aplica dropout y proyecta directamente al horizonte completo.
`models/trained/best_params.json` registra 2.210.584 parámetros, tasa de aprendizaje
0,002607 y mejor época 5. Las ventanas originales de Sprint 2 contienen 168 pasos;
el campeón usa sus últimos 96.

Las alternativas son LSTM con atención, N-BEATS multivariado y Ridge; se reportan además
persistencias estacionales. Una configuración de pérdida cuantílica existe en el código,
pero **el campeón guardado usa Huber y no produce cuantiles**.

## Artefactos y aplicación

Para inferencia retrospectiva, `dashboards/app.py` carga `champion.json`, `champion.pt`
(o `champion.pkl` para un campeón Ridge), `scaler.pkl`, `feature_metadata.json` y los
tensores `validation.npz` y `test.npz`. Reconstruye el modelo desde el archivo local
en `models/trained/`, sin depender de la ruta absoluta guardada en el JSON. Elige un
corte de prueba y muestra hasta 24 horas, con precios reales y pronosticados.

Las bandas son cuantiles 5 y 95 % del residual `real - pronóstico`, calculados por horizonte
en validación y sumados a cada predicción. Se indican como **bandas empíricas de
predicción nominales del 90 %**, no como intervalos de confianza. Como validación
también seleccionó el campeón y las ventanas se solapan, no existe garantía de cobertura;
la cobertura en prueba no está documentada. Faltantes o incompatibilidades se informan
en la interfaz, sin ocultar las tablas de métricas disponibles.

`reports/metrics/test_metrics.csv`, `test_metrics_by_horizon.csv`,
`test_summary.json` e `importancia_gradientes_integrados.csv` alimentan las vistas de
resultados. Estas son salidas guardadas, por lo que deben regenerarse junto con el
modelo si se modifica el experimento; no se garantiza su correspondencia automática
con un campeón sustituido. Los binarios y datos intermedios están ignorados por Git.
Carga únicamente archivos de modelos y `joblib` de una fuente de confianza.

El pipeline existente de evaluación y visualización lee la ruta absoluta de `path` en
`champion.json`. Al trasladar un conjunto ya entrenado, debe ajustarse esa ruta al
archivo local o regenerarse el campeón; la aplicación no tiene esa dependencia.
