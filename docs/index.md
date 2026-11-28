# Pronóstico del precio de bolsa de energía en Colombia

Este proyecto académico del curso de Deep Learning de la Universidad Nacional de Colombia,
Sede Medellín, utiliza datos de SIMEM para estudiar el pronóstico horario del precio de bolsa
en COP/kWh. El campeón registrado es una red convolucional temporal (TCN) que genera
simultáneamente 24 precios futuros a partir de 96 horas de entrada.

## Resultados registrados

En prueba, el MAE de la TCN es **122,69 COP/kWh** y su RMSE es **186,96 COP/kWh**.
La persistencia de 24 horas obtiene **106,17** y **161,52 COP/kWh**, respectivamente:
el campeón tiene un MAE **15,56 % mayor** que esta referencia. Su selección se hizo por
MAE de validación entre los modelos optimizados y Ridge; la persistencia se informó como
referencia, pero no participó en esa selección.

La evaluación comprende 249 ventanas y 5.976 pares ventana-horizonte, no 5.976 horas
independientes. Los objetivos abarcan del 19 de septiembre de 2026 a las 16:00 al
30 de septiembre a las 23:00, hora de Colombia. Los resultados detallados están en
`reports/metrics/test_summary.json` y `reports/metrics/test_metrics.csv`.

## Lectura y ejecución

- [Arquitectura](architecture.md): componentes, artefactos y aplicación.
- [Metodología](methodology.md): datos, particiones, evaluación y limitaciones.
- El `README.md` de la raíz contiene instalación y comandos reproducibles.
- `reports/informe_final_unal.md` es el borrador del artículo y enlaza las figuras.

La aplicación se ejecuta desde la raíz con `python -m streamlit run dashboards/app.py`.
Requiere los artefactos locales compatibles: muchos no se versionan y deben restaurarse
o regenerarse. Es una exploración retrospectiva de prueba, no una API operativa.
