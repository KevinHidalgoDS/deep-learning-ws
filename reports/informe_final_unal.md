# Pronóstico horario del precio de bolsa del mercado eléctrico colombiano mediante redes convolucionales temporales

**Borrador técnico — curso de Deep Learning, Universidad Nacional de Colombia, Sede Medellín**

## Resumen

El precio de bolsa de la electricidad cambia con el tiempo y condiciona las decisiones de
los participantes del mercado. Este trabajo estudia si una red neuronal puede anticipar
los próximos 24 precios horarios usando información histórica de SIMEM. La red
seleccionada, una red convolucional temporal (TCN), utiliza 96 horas de observaciones
y variables derivadas del precio, la demanda, los aportes hídricos y la generación.
En una evaluación retrospectiva de 249 ventanas, su error absoluto medio fue de
122,69 COP/kWh. La referencia sencilla que repite el precio de la misma hora del día
anterior obtuvo 106,17 COP/kWh; por tanto, el modelo neuronal no superó esa referencia.
El estudio ilustra tanto el potencial de la representación multivariable como la
necesidad de validar frente a métodos simples y comprobar la disponibilidad histórica
de los datos antes de cualquier uso operativo.

## Introducción al Mercado Eléctrico Colombiano

En Colombia, el Sistema Interconectado Nacional coordina la generación y el consumo de
electricidad. En el mercado mayorista, el precio de bolsa es una señal horaria asociada
al intercambio de energía; no debe confundirse directamente con la tarifa final de
un usuario, que incorpora otros componentes. El precio puede variar por cambios en
la demanda y en las condiciones de oferta, incluidas las condiciones hídricas y la
disponibilidad de generación. Anticiparlo puede apoyar el análisis de riesgo, pero las
observaciones históricas no permiten garantizar el comportamiento futuro.

Se plantea un problema supervisado multisalida: con información histórica hasta un
corte, estimar el precio de cada una de las 24 horas siguientes. Las fuentes
seleccionadas pertenecen al [portal SIMEM](https://www.simem.co/); su interpretación
operativa exige conocer cuándo se publicaron y revisaron realmente los datos.

## Metodología y Arquitectura Neuronal

Se usan precio nacional horario (`EC6945`, COP/kWh), demanda nacional horaria
(`14fabb`), aportes hídricos diarios (`BA1C55`) y generación real estimada hidráulica
y térmica diaria (`E17D25`). El periodo configurado abarca del 1 de junio al
30 de septiembre de 2026, zona `America/Bogota`. El preprocesamiento alinea las
series, desplaza la disponibilidad de datos diarios un día según el supuesto
configurado e imputa hacia adelante con límites de seis horas o dos días.

Las 34 características registradas incluyen `precio_bolsa`, `demanda_nacional`,
aportes y generación, indicadores de imputación, rezagos de precio de 1, 24, 48
y 168 horas, diferencias de 1 y 24 horas, estadísticas móviles de 24 y 168 horas,
`brecha_demanda_aportes`, `participacion_termica` y codificaciones cíclicas.
El escalador robusto se ajusta solo en entrenamiento; los indicadores y ciclos no
se escalan.

El campeón es una TCN en PyTorch con seis bloques residuales de dos convoluciones
causales dilatadas por bloque, kernel 3, 256 canales y dropout 0,262378. Sus
dilataciones de 1 a 32 dan un campo receptivo teórico de 253 pasos; el modelo recibe
las últimas 96 horas de la ventana guardada de 168 y emite 24 pronósticos simultáneos.
El checkpoint registra 2.210.584 parámetros entrenables, pérdida Huber, tasa de
aprendizaje 0,002607 y mejor época 5. Huber produce una salida puntual por hora:
el campeón no es un modelo cuantílico ni aporta intervalos propios.

## Diseño Experimental

La división cronológica configurada es 70 % para entrenamiento, 15 % para validación
y 15 % para prueba. Una ventana y sus objetivos permanecen dentro de su partición.
El registro contiene 1.690 ventanas de entrenamiento, 248 de validación y 249 de
prueba, cada una con 24 objetivos. Optuna exploró hasta 20 pruebas por arquitectura
y hasta 40 épocas por prueba, con parada temprana. Se compararon TCN, LSTM con atención,
N-BEATS multivariado y Ridge; se escogió el menor MAE en validación. Las persistencias
de 24 y 168 horas son referencias, no candidatas del ranking de selección.

La TCN optimizada obtuvo MAE de validación 114,45 COP/kWh, mientras que la
persistencia de 24 horas obtuvo 85,44 COP/kWh. La prueba cubre objetivos desde
2026-09-19 16:00 hasta 2026-09-30 23:00, hora de Colombia. Sus 5.976 pares
ventana-horizonte no son 5.976 horas independientes: las ventanas y sus objetivos
se solapan. El MAPE usa un piso de 50 COP/kWh en el denominador; ningún par de
prueba quedó por debajo de ese piso. La dirección se evalúa frente a la hora
anterior, excluyendo cambios reales nulos.

## Resultados y Discusión

| Modelo | MAE (COP/kWh) | RMSE (COP/kWh) | MAPE acotado (%) | sMAPE (%) | Acierto direccional (%) |
|---|---:|---:|---:|---:|---:|
| TCN campeona | 122,69 | 186,96 | 17,70 | 17,08 | 67,14 |
| Persistencia 24 h | 106,17 | 161,52 | 15,53 | 15,52 | 57,02 |
| Persistencia 168 h | 129,45 | 175,31 | 18,78 | 20,64 | 65,86 |
| Ridge | 277,39 | 322,43 | 47,43 | 36,08 | 69,48 |

Fuente: `reports/metrics/test_summary.json`. El MAE de la TCN es 15,56 % mayor
que el de la persistencia diaria, pero 5,23 % menor que el de la semanal y
55,77 % menor que el de Ridge. La dirección acertada no equivale a menor error en
el nivel: Ridge presenta el mayor acierto direccional de la tabla y, a la vez,
el mayor MAE. No se dispone aquí de intervalos de incertidumbre de estas métricas
ni de pruebas estadísticas de diferencias.

![Serie observada, TCN y persistencia diaria](figures/evaluacion/serie_real_vs_pronostico.png)

**Figura 1.** Precio real, campeón y persistencia de 24 h para cortes a las 23:00,
con acercamiento a 72 horas de mayor volatilidad. Esta vista *day-ahead* es un
subconjunto del conjunto de ventanas utilizado en la tabla.

![Residuales del campeón](figures/evaluacion/residuales.png)

**Figura 2.** Residuales `pronóstico - real` en la serie *day-ahead* y distribución
de residuales para todos los horizontes.

![Error por hora del día](figures/evaluacion/error_por_hora.png)

**Figura 3.** Distribución del error absoluto según la hora objetivo, con MAE del
campeón y de la persistencia diaria; las horas de punta configuradas se sombrean.

![MAE por horizonte](figures/evaluacion/mae_por_horizonte.png)

**Figura 4.** MAE por anticipación para el campeón y las referencias. Por ejemplo,
en el horizonte 1 h los MAE de TCN y persistencia diaria son 112,21 y
112,24 COP/kWh; en 24 h son 134,54 y 107,33 COP/kWh.

![Importancia global de variables](figures/evaluacion/importancia_variables.png)

**Figura 5.** Importancia global mediante gradientes integrados para la media del
pronóstico de 24 h. La mayor atribución registrada corresponde a
`precio_bolsa_diff_1`, seguida de `precio_bolsa_diff_24` y `aportes_hidricos`.
Se emplean 64 pasos y referencia de ceros en el espacio de entrada; el valor se
agrega sobre el tiempo y promedia sobre las ventanas. Las atribuciones dependen
de esa referencia y no establecen causalidad.

![Importancia temporal](figures/evaluacion/importancia_temporal.png)

**Figura 6.** Atribución absoluta agregada según la posición temporal de la entrada
respecto del corte para la ventana efectiva del campeón.

La aplicación de acompañamiento muestra bandas empíricas de predicción obtenidas
sumando los cuantiles 5 y 95 % del residual de validación por horizonte a la
predicción. Su nivel nominal es 90 %, pero no son intervalos de confianza ni
tienen cobertura garantizada: la validación también se utilizó para seleccionar
el modelo y las ventanas se solapan. No hay una cobertura de prueba registrada.

Las revisiones SIMEM se seleccionan por mes y la configuración registrada usa la
revisión vigente al momento de la ingesta, no necesariamente la disponible en cada
origen histórico. El desplazamiento diario es un supuesto de publicación, no una
verificación por origen. Estas limitaciones impiden afirmar que el resultado sea
una simulación operativa libre de información posterior.

## Conclusiones y Trabajo Futuro

La TCN fue el mejor candidato del ranking de modelos ajustados, pero no mejoró la
persistencia diaria en validación ni en prueba. El resultado respalda conservar esa
referencia como criterio mínimo de comparación y evita justificar el despliegue
operativo solo por la complejidad neuronal.

Como próximos pasos se propone reconstruir datos *as-of* para cada origen, verificar
fechas de publicación, evaluar periodos y regímenes adicionales con validación
temporal rodante, y seleccionar también entre las referencias estacionales. Para
incertidumbre, se requiere una partición de calibración independiente o un método
apropiado para series dependientes y una evaluación de cobertura y amplitud por
horizonte en prueba. Antes de operar, deben añadirse monitoreo de datos, deriva y
errores, y una política de actualización y procedencia de artefactos.

**Fuentes de los resultados:** `models/trained/champion.json`,
`models/trained/best_params.json`, `data/processed/feature_metadata.json`,
`reports/metrics/test_summary.json`, `reports/metrics/test_metrics_by_horizon.csv`
y `reports/metrics/importancia_gradientes_integrados.csv`. Los archivos binarios y
datos intermedios asociados se deben conservar o regenerar de manera consistente.
