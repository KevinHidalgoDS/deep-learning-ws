# 🧠 Deep Learning - 3011087

## Proyecto: pronóstico del precio de bolsa colombiano

El campeón registrado es una TCN que usa 96 horas de entrada para pronosticar
simultáneamente 24 precios horarios. En prueba obtuvo MAE **122,69 COP/kWh**,
RMSE **186,96 COP/kWh** y MAPE acotado **17,70 %**. La persistencia diaria logró
MAE **106,17 COP/kWh**: el MAE de la TCN es **15,56 % mayor**. La evaluación
incluye 249 ventanas y 5.976 pares ventana-horizonte solapados; los objetivos van
de 2026-09-19 16:00 a 2026-09-30 23:00, hora de Colombia.
Fuente: `reports/metrics/test_summary.json`. La selección del campeón excluyó
las persistencias, aunque estas se reportan como referencias.

**Punto de partida reproducible:** se requiere Python 3.14, acceso a SIMEM o
exportaciones locales y espacio para modelos y datos. En PowerShell, desde la raíz:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-docs.txt
```

En Linux/macOS activa con `source .venv/bin/activate`; alternativamente,
`bash scripts/setup_env.sh` crea el entorno e instala `requirements.txt`.
Para Conda usa `conda env create -f environment.yml` y
`conda activate simem-energy-price-forecast`; instala también
`requirements-docs.txt` si vas a usar MkDocs.

**Pipeline desde la raíz**, con la configuración de `config/config.yaml`:

```powershell
python -m src.data.make_dataset
python -m src.data.preprocess
python -m src.features.build_features
python -m src.models.train_model
python -m src.models.optimize
python -m src.models.predict_model
python -m src.visualization.visualize
python -m streamlit run dashboards/app.py
```

La ingesta admite `--start AAAA-MM-DD --end AAAA-MM-DD` o
`--local-dir RUTA`; preprocesamiento admite `--snapshot RUTA`. Los módulos
aceptan `--config RUTA`; entrenamiento y optimización permiten `--models` y
`--epochs`, y optimización también `--trials`. Consulta `--help` para los detalles.
El rango de configuración es 2026-06-01 a 2026-09-30; el cálculo completo puede
ser costoso. Los comandos posteriores a ingesta sobrescriben salidas con nombres
fijos: respalda los artefactos si deseas conservar el experimento anterior.

Muchos binarios, snapshots y Parquet están ignorados por Git. En un clon limpio
hay que restaurar los archivos originales o ejecutar el pipeline; reingestar puede
seleccionar revisiones más recientes y reentrenar puede cambiar los resultados.
La evaluación y visualización existentes usan la ruta absoluta guardada en
`models/trained/champion.json`: si se trasladan artefactos, actualiza `path` a
la ubicación local o vuelve a exportar el campeón. La app carga el checkpoint local
sin usar esa ruta; requiere `champion.json`, `champion.pt`, `scaler.pkl`,
`feature_metadata.json`, `validation.npz` y `test.npz` correspondientes entre sí.
Usa solo checkpoints y archivos joblib de confianza.

La aplicación explora cortes históricos de prueba, no datos en vivo. Sus bandas
de predicción nominales del 90 % usan cuantiles 5 y 95 % de residuos por horizonte
en validación; no son intervalos de confianza ni tienen cobertura garantizada.
Validación también seleccionó el modelo y sus ventanas se solapan; no se ha
registrado cobertura de prueba. Las tablas de métricas y explicabilidad son
artefactos estáticos y deben regenerarse al cambiar el experimento.

Consulta [arquitectura](docs/architecture.md), [metodología](docs/methodology.md)
y el [informe final](reports/informe_final_unal.md). Para el sitio:

```powershell
python -m mkdocs serve
# o generar el sitio estático:
python -m mkdocs build
```

[![Python Version](https://img.shields.io/badge/python-3.14%2B-blue.svg)](https://www.python.org/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Linter: Flake8 & SonarQube](https://img.shields.io/badge/linter-flake8_|_sonarqube-brightgreen.svg)](https://flake8.pycqa.org/)
[![Data Versioning: DVC](https://img.shields.io/badge/data-DVC-orange.svg)](https://dvc.org/)

## 📖 Descripción del Proyecto

Este repositorio establece la estructura estándar y las mejores prácticas para los proyectos,
prácticas y talleres del curso **Deep Learning** del Departamento de
Ciencias de la Computación y la Decisión de la **Universidad Nacional de Colombia, Sede Medellín**.

Repositorio oficial y guia del curso Deep Learning (3011087). Este curso abarca desde los
fundamentos teoricos de las redes neuronales totalmente conectadas hasta arquitecturas avanzadas
como CNNs, GANs, RNNs, GNNs y Transformers/LLMs.

## Informacion del Docente

* **Profesor:** John R. Ballesteros, Ph.D.
  * **Formacion:** Ph.D. en Informatica, MSc. en Geoinformatica, Ingeniero Geologo.

---

## 📂 Estructura de Directorios

Para mantener un ciclo de vida analítico organizado, reproducible y listo para integrarse en
pipelines de datos, se recomienda la siguiente jerarquía de archivos:

```text
├── config/              # Parámetros del proyecto (rutas, hiperparámetros, credenciales de ejemplo).
├── data/
│   ├── raw/             # Datos originales e inmutables.
│   ├── interim/         # Datos en transformación, resultados parciales de limpieza.
│   ├── processed/       # Datos limpios y listos para modelado.
│   └── external/        # Datos de terceros o fuentes externas.
├── docs/                # Documentación del proyecto (Sphinx/MkDocs), guías y referencias.
├── models/              # Modelos entrenados y serializados (ej. .pkl, .h5).
│   ├── trained/         # Modelos finales listos para inferencia.
│   ├── checkpoints/     # Puntos de guardado durante entrenamiento.
├── notebooks/           # Jupyter Notebooks para exploración y visualización (nombrados secuencialmente).
├── src/                 # Código fuente principal del proyecto.
│   ├── __init__.py
│   ├── data/            # Scripts para ingesta y transformación de datos.
│   ├── utils/           # Funciones utilitarias y helpers.
│   ├── features/        # Scripts de feature engineering.
│   ├── models/          # Scripts para entrenamiento, optimización y predicción.
│   └── visualization/   # Generación de gráficos y pósteres digitales.
├── tests/               # Pruebas unitarias y de integración.
├── dashboards/          # Aplicaciones interactivas.
├── reports/             # Resultados y comunicación.
│   ├── figures/         # imágenes generadas por scripts/notebooks (versionadas o regenerables).
├── scripts/             # Automatización.
├── .gitignore           # Archivos ignorados por Git.
├── environment.yml      # Dependencias para Conda.
├── requirements.txt     # Dependencias para pip.
└── README.md            # Este archivo.
```

---

## ⚙️ Requisitos y Dependencias

Para las sesiones prácticas y el desarrollo general, se recomienda el uso de **Anaconda** para la
gestión de entornos virtuales o **Google Colab** para la ejecución en la nube.

El proyecto gestiona sus dependencias de la siguiente forma:

| Herramienta | Archivo            | Propósito principal                                                                              |
| :---------- | :----------------- | :----------------------------------------------------------------------------------------------- |
| **Conda**   | `environment.yml`  | Ideal para resolver dependencias complejas en ciencia de datos (ej. librerías con binarios C++). |
| **Pip**     | `requirements.txt` | Instalación estándar de paquetes de Python en contenedores o entornos ligeros.                   |

**Librerías principales requeridas:**

- `numpy`, `pandas`, `scipy` (Manipulación matemática y de datos).
- `scikit-learn`, `tensorflow` / `pytorch` (Implementación de Random Forest y Redes Neuronales).
- `matplotlib`, `seaborn` (Visualización de convergencia).

---

## 🚀 Instalación y Configuración

Sigue estos pasos para replicar el entorno de desarrollo de manera consistente. Es imperativo tener
el entorno debidamente configurado antes de iniciar las ejecuciones prácticas.

**1. Clonar el repositorio:**

```bash
git clone https://github.com/KevinHidalgoDS/deep-learning-ws.git
cd deep-learning-ws
```

**2. Crear y activar el entorno virtual (Recomendado: Anaconda):**

```bash
conda env create -f environment.yml
conda activate simem-energy-price-forecast
```

**3. (Alternativa) Instalación vía pip:**

```bash
python -m venv .venv
source .venv/bin/activate  # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 💻 Uso y Ejecución

### Sprint 1 — SIMEM y precio de bolsa

Desde la raíz, ejecuta `python -m src.data.make_dataset`. El rango de ejemplo
es junio–septiembre de 2026; cámbialo en `config/config.yaml` o pasa
`--start 2024-04-01 --end 2024-04-30` (ambas fechas inclusive). La
[API pública de XM](https://github.com/EquipoAnaliticaXM/API_XM#simem-1)
no requiere token. Para trabajar sin red, añade `--local-dir RUTA` con
un archivo por fuente, `<nombre>.csv` en UTF-8 y separado por comas con las
columnas originales, o `<nombre>.json` con la respuesta `PublicData`.
Los nombres y columnas esperados están en `simem.datasets`.

| Fuente | Dataset | Serie devuelta por `read_snapshot` |
|---|---|---|
| `precio_bolsa` | `EC6945` | Nacional (`PB_Nal`), horaria, COP/kWh |
| `demanda_nacional` | `14fabb` | Horaria, kWh; suma por agente y tipo de mercado |
| `aportes_hidricos` | `BA1C55` | Diaria por serie hidrológica; no se suman series potencialmente solapadas |
| `generacion_real` | `E17D25` | Generación real estimada SCADA, diaria, por tipo hidráulico/térmico |

Para el precio y la demanda, la ingesta selecciona una revisión por mes
con el calendario oficial SIMEM `24914F`. Obtiene un único precio por hora
sin promediar revisiones, y suma la demanda solo después de seleccionar la
revisión. Por defecto usa la revisión marcada como
vigente (`EsMaximaVersion=1`). Si se configura `revision_as_of` en
la fuente correspondiente de `simem.datasets`, usa la última revisión publicada hasta
esa fecha de corte inclusive. El corte es fijo para toda la ingesta: para un
backtest con varios orígenes, aplícalo por origen según los datos disponibles.
Si la revisión oficial no cubre todas las horas observadas de la demanda,
`revision_fallback` permite elegir la revisión más reciente del calendario
que sí las cubre. El manifiesto registra la revisión preferida y la usada.
Para el precio no se aplica esa alternativa. Se rechazan revisiones nulas o
ambiguas; no se mezclan revisiones dentro de un mes ni se imputan huecos. El calendario y la selección se
guardan en el snapshot, junto con la cobertura horaria del precio. En modo
local, incluye `calendario_liquidacion_24914F.csv`
o `.json` junto a las exportaciones.
Para pronosticar, verifica también las fechas
de publicación de las revisiones y exógenas para evitar fuga de información.

Cada ejecución válida crea un snapshot nuevo en
`data/raw/simem/<fecha UTC>/<id>/`. Contiene bytes de origen sin modificar,
un manifiesto con parámetros y SHA-256 por archivo. `read_snapshot` verifica
las huellas y aplica el esquema guardado sin escribir en `raw/`.
Abre `notebooks/01_eda_simem_precio_bolsa.ipynb` con el kernel del entorno.
El cuaderno usa el último snapshot completo por defecto (se puede fijar con
`SIMEM_SNAPSHOT`) y exporta sus figuras a `reports/figures/simem/`.
Para ejecutar también el análisis de contraste con XM (SINERGOX), establece
`XM_ENABLED = True` en la sección 7 del cuaderno. La consulta usa `ReadDB` y
`PrecBolsNaci` para 2025 por defecto. También puedes indicar `XM_WIDE_CSV`
con la ruta de una exportación XM en formato ancho; no se mezcla con SIMEM.
La ingesta y el cuaderno envían eventos con cuerpo JSON a la consola y a
`logs\` mediante el logger compartido. El nivel se controla con `LOG_LEVEL`.
Para las pruebas sin red: `python -m pytest tests/test_data_ingestion.py`.

El código está modularizado para separar las pruebas interactivas de la ejecución en lotes.

- **Exploración:** Utiliza la carpeta `notebooks/` para experimentación inicial o al ejecutar
  prácticas sincrónicas en **Google Colab**.
- **Entrenamiento:** Ejecuta los módulos reales desde la raíz:

```bash
python -m src.models.train_model
python -m src.models.optimize
```

---

## 📏 Estándares de Código

La legibilidad y el "clean-code" son fundamentales, especialmente al realizar tareas de refactoring
algorítmico o al orquestar modelos analíticos para entornos productivos.

1. **Estilo base:** Todo el código en Python debe seguir el estándar **PEP 8**.
2. **Formateadores:** Se debe utilizar **Black** (longitud de línea de 88 caracteres) para unificar
   el estilo de forma automática.
3. **Linters:** Se emplea **Flake8** para identificar violaciones de estilo. En integraciones más
   avanzadas y despliegues, es altamente recomendado integrar **SonarQube** en el flujo local para
   detectar vulnerabilidades, asegurar una correcta parametrización del linter y evitar errores de
   _backtracking_ al optimizar expresiones regulares complejas dentro de funciones de parseo.
4. **Docstrings:** Documentar clases y funciones utilizando el formato de _NumPy_ o _Google_.

**Ejemplo de formato de función:**

```python
def optimize_hyperparameters(model, param_grid: dict) -> dict:
    """
    Optimiza los hiperparámetros del modelo usando búsqueda en grilla.

    Args:
        model: Estimador base de machine learning.
        param_grid (dict): Diccionario con los parámetros a evaluar.

    Returns:
        dict: Mejores hiperparámetros encontrados.
    """
    pass
```

---

## 📦 Versionado de Datos y Modelos

Nunca incluyas datasets grandes (`.csv`, `.parquet`) ni artefactos de modelos (`.h5`, `.pkl`)
directamente en Git.

- **DVC (Data Version Control):** Utiliza DVC para rastrear cambios en los datos. Los archivos
  `.dvc` se añaden a Git, mientras que los datos reales se almacenan en un _remote storage_ (como
  un blob storage de nube empresarial, ej. Azure Blob Storage administrado con identidades locales
  para desarrollo).
- **Git LFS (Large File Storage):** Alternativa para versionar binarios grandes directamente
  vinculados al repositorio.

---

## 🧪 Testing y Validación

La validación es crítica para asegurar que las funciones matemáticas (ej. derivadas del gradiente)
converjan correctamente.

- Estructura las pruebas dentro de la carpeta `tests/`.
- Utiliza **Pytest** para la ejecución de pruebas unitarias.

```bash
# Ejecutar todas las pruebas
pytest tests/
```

---

## 📚 Documentación

- Mantén el `README.md` actualizado frente a nuevos requerimientos del proyecto.
- Para el **Proyecto de Clase**, la entrega requiere documentar la implementación en Python,
  generar un póster digital y preparar una presentación final. [cite: 1] Los recursos visuales para
  esto deben almacenarse en la carpeta `docs/` o `src/visualization/`.
- Comenta de manera justificada las decisiones complejas en el código (ej. por qué se eligió un
  hiperparámetro o se modificó el "learning rate" en un método quasi-Newton).

### Exportar la presentación sin MkDocs

Se puede generar un sitio HTML con [reveal-md](https://github.com/webpro/reveal-md) directamente
desde `docs\presentacion.md`. Se necesitan Node.js, npm e internet para descargar el paquete la
primera vez. Los siguientes comandos son para PowerShell, desde la raíz del repositorio:

```powershell
cd docs

# Crear el CSS solo si aún no existe; no sobrescribe una personalización previa.
if (-not (Test-Path .\slides-scroll.css)) {
  '.reveal .slides section:not(:has(> section)) { max-height: 100%; overflow-y: auto; scrollbar-gutter: stable; }' |
    Set-Content -Encoding utf8 .\slides-scroll.css
}

npx --yes reveal-md@6.1.2 presentacion.md --theme serif `
  --separator '\r?\n---[ \t]*\r?\n' `
  --css slides-scroll.css --static ..\presentacion-export\presentacion --static-dirs img
if ($LASTEXITCODE -ne 0) { throw "Falló la exportación de reveal-md." }

# La presentación usa ../img; copiar las imágenes también al nivel superior.
Copy-Item -Recurse .\img ..\presentacion-export\img
cd ..
python -m http.server 8000 --directory presentacion-export
```

Usa una carpeta `presentacion-export` nueva para evitar mezclar o sobrescribir archivos de una
exportación anterior. Abre `http://localhost:8000/presentacion/` y detén el servidor con
`Ctrl+C`. Comparte la carpeta completa: el HTML depende de los recursos que contiene.

El tema `serif` se aproxima al original y el CSS agrega scroll a las diapositivas largas. El
separador explícito acepta espacios después de `---`; `----` sigue creando subdiapositivas.
Reveal-md incluye fragments, notas (`S`), resaltado de código y navegación con teclado; el
ejemplo de matemáticas usa MathML. Los enlaces y el diseño HTML se conservan cuando sus destinos
y recursos están disponibles.

**Diferencias importantes:** el front matter `revealjs:` y sus ajustes de MkDocs, como la
sincronización de temas y `transition: none`, no se aplican automáticamente. Para configurar
transiciones en reveal-md se puede agregar `revealOptions: { transition: none }` al front matter,
al mismo nivel que `revealjs`. El lightbox requiere GLightbox y una inicialización propia de
reveal-md; `docs\javascripts\presentacion.js` escucha un evento específico de MkDocs y no basta
con pasarlo mediante `--scripts`. Sin esa adaptación, el enlace de la imagen abre el archivo
normalmente. El enlace a la documentación no exporta el sitio completo; el iframe de la demo
necesita `presentacion-export\assets\lstm_demo.html`, que debe existir y copiarse aparte.
Los logos externos requieren internet. Revel-md ya no está en desarrollo activo; considera sus
alternativas si se necesita mantenimiento a largo plazo.

cd docs
npx --yes reveal-md presentacion.md --theme serif --static ..\presentacion-html --static-dirs img
'.reveal .slides section:not(:has(> section)) { max-height: 100%; overflow-y: auto; scrollbar-gutter: stable; }' | Set-Content -Encoding utf8 slides-scroll.css
npx --yes reveal-md presentacion.md --theme serif --css slides-scroll.css --static ..\presentacion-html --static-dirs img

### Exportar un notebook a diapositivas con nbconvert

Con Jupyter y `nbconvert` disponibles en el entorno activo, ejecuta en PowerShell:

```powershell
jupyter nbconvert D:\deep-learning-ws\notebooks\02_presentacion.ipynb --to slides `
  --SlidesExporter.reveal_theme=serif `
  --SlidesExporter.reveal_scroll=True `
  --SlidesExporter.reveal_transition=none
```

El comando genera `notebooks\02_presentacion.slides.html` junto al notebook, sin ejecutarlo:
incluye las salidas guardadas. Si se necesita actualizarlas, ejecuta y guarda el notebook antes
de exportarlo. El tema es `serif`, se habilita el desplazamiento dentro de cada diapositiva y se
desactivan las transiciones.

La estructura depende de los metadatos de presentación de las celdas: `slide` inicia una
diapositiva, `subslide` una vertical, `fragment` revela contenido progresivamente, `skip`
lo omite y `notes` lo reserva para el expositor. Las celdas sin tipo se incorporan a la
diapositiva actual. El HTML utiliza Reveal.js desde un CDN por defecto y puede contener recursos
externos o archivos locales enlazados; conserva sus rutas y comprueba su disponibilidad al
compartirlo. Esta exportación parte del notebook, no de `docs\presentacion.md`.

---

## 🤝 Contribuciones

Para mantener la integridad del código al trabajar en equipo:

1. Crea una rama para tu feature: `git checkout -b feature/algoritmo-genetico`
2. Realiza commits descriptivos y atómicos.
3. Asegúrate de que el código pase el linter localmente antes de subir los cambios
   (`black . && flake8 .`).
4. Abre un Pull Request (PR) y solicita revisión de al menos un compañero antes del merge.

```text
feature/<nombre-breve> (Nuevas características o modelos).
bugfix/<nombre-breve> (Correcciones en desarrollo).
hotfix/<nombre-breve> (Correcciones críticas en main).
release/vX.Y.Z (Preparación de pases a producción).
```

---

## 📄 Licencia y Atribuciones

Este material está estructurado para fines académicos de la **Universidad Nacional de Colombia,
Sede Medellín**.

**Licencia sugerida para el código:** MIT License (permite uso, modificación y distribución). Por
favor, asegúrate de referenciar adecuadamente la literatura o los fragmentos de código reutilizados
en tus módulos u optimizadores.
