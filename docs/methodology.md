# Metodología y reproducibilidad

## Datos y disponibilidad

La configuración usa SIMEM: precio nacional horario (`EC6945`, COP/kWh), demanda
horaria (`14fabb`, kWh), aportes hídricos diarios (`BA1C55`) y generación real estimada
hidráulica y térmica diaria (`E17D25`). El periodo configurado y registrado es
2026-06-01 a 2026-09-30, en `America/Bogota`. El reporte de preprocesamiento registra
2.928 filas horarias. Cada snapshot incluye manifiesto y SHA-256; para reproducir los
valores exactos se requiere el mismo snapshot, no solo el mismo rango.

La ingesta selecciona una revisión mensual con el calendario SIMEM `24914F`; con
`revision_as_of: null` usa la vigente en el momento de la ingesta, con fallback de
cobertura para demanda si corresponde. Una revisión posterior puede introducir
información no disponible al corte histórico. El procesamiento desplaza las fuentes
diarias un día, según el supuesto configurado, pero esto no demuestra su disponibilidad
real a cada origen. Para una evaluación operativa se requiere reconstrucción *as-of*
por origen y verificación de publicación de todas las fuentes.

Los huecos se rellenan hacia adelante con límites de seis horas o dos días. El reporte
registra 24 horas imputadas de aportes y 24 horas aún faltantes en las variables
diarias al inicio; las ventanas incompletas no se usan. `feature_metadata.json` lista
34 variables: precio, demanda, aportes, generación, banderas de imputación, rezagos
del precio de 1, 24, 48 y 168 horas, diferencias de 1 y 24 horas, estadísticas móviles
de 24 y 168 horas, `brecha_demanda_aportes`, `participacion_termica` y ciclos de hora,
día de semana y mes. El escalador robusto se ajusta solo en entrenamiento; las banderas
y funciones seno/coseno no se escalan.

## Diseño experimental

La división cronológica configurada es 70/15/15 por filas, sin ventanas que crucen
las fronteras. Se registran 1.690 ventanas de entrenamiento, 248 de validación y 249 de
prueba; cada ventana guardada tiene forma `(168, 34)` y 24 objetivos. El campeón recorta
la entrada a 96 horas. Las ventanas consecutivas se solapan.

La búsqueda Optuna configura 20 pruebas por arquitectura, hasta 40 épocas por prueba y
parada temprana. Se selecciona por MAE de validación en COP/kWh entre las redes y Ridge.
En `best_params.json`, el TCN optimizado obtiene MAE/RMSE de validación
114,45/150,85; la referencia de persistencia diaria obtiene 85,44/135,83 y no integra
el ranking de selección. La configuración usa semilla 42, AdamW, Huber y recorte de
gradiente; consulta los módulos y el checkpoint para los parámetros efectivos.

## Evaluación e interpretación

En prueba, la TCN registra MAE 122,69, RMSE 186,96 COP/kWh, MAPE acotado 17,70 %,
sMAPE 17,08 % y acierto direccional 67,14 %. La persistencia 24 h registra MAE
106,17 y RMSE 161,52; la de 168 h MAE 129,45 y RMSE 175,31; Ridge MAE 277,39
y RMSE 322,43. El MAE del campeón es 15,56 % mayor que el de la persistencia diaria,
5,23 % menor que el de la semanal y 55,77 % menor que el de Ridge.

MAE y RMSE se agregan sobre 249 × 24 = 5.976 pares ventana-horizonte; son observaciones
solapadas, no 5.976 horas únicas. MAPE usa denominador `max(|real|, 50 COP/kWh)`;
el resumen registra cero pares por debajo del piso. El acierto direccional compara
el cambio de cada trayectoria con la hora anterior; excluye los cambios reales nulos
y penaliza predicciones planas.

La tabla de gradientes integrados de prueba usa 64 pasos y una referencia de ceros
en el espacio de entrada. Cero representa la mediana de entrenamiento solo para las
variables con escalador robusto; no necesariamente para ciclos y banderas. El código
suma las atribuciones absolutas en el tiempo y promedia sobre ventanas para el
pronóstico medio de 24 horas. Las mayores atribuciones registradas corresponden a
`precio_bolsa_diff_1`, `precio_bolsa_diff_24` y `aportes_hidricos`. No demuestran
causalidad y dependen de la referencia y de variables correlacionadas.

Para instalación, comandos, advertencias de sobrescritura y disponibilidad de archivos,
véase el `README.md` de la raíz. La evaluación exacta requiere los artefactos y el
snapshot originales; una nueva ingesta o entrenamiento puede producir otros resultados.
