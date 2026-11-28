"""Exploración histórica del campeón y bandas empíricas de predicción."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.architectures import point_forecast  # noqa: E402
from src.models.train_model import load_network, load_split, predict, to_cop  # noqa: E402

TRAINED = ROOT / "models" / "trained"
PROCESSED = ROOT / "data" / "processed"
METRICS = ROOT / "reports" / "metrics"


def signature(paths: list[Path]) -> tuple[tuple[str, int, int], ...]:
    """Identifica los archivos para invalidar la caché cuando cambian."""
    return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in paths)


@st.cache_resource
def load_predictor(files: tuple, trained: Path, processed: Path):
    """Carga el campeón local y valida el orden de las características."""
    champion = json.loads((trained / "champion.json").read_text(encoding="utf-8"))
    metadata = json.loads((processed / "feature_metadata.json").read_text(encoding="utf-8"))
    scalers = joblib.load(trained / "scaler.pkl")
    if scalers["target_column"] != metadata["target"]:
        raise ValueError("El objetivo del escalador no coincide con los metadatos.")
    if champion["kind"] == "torch":
        model, net = load_network(trained / "champion.pt")
        if net["architecture"] != champion["architecture"]:
            raise ValueError("La arquitectura del checkpoint no coincide con champion.json.")
        if net["feature_columns"] != metadata["feature_columns"]:
            raise ValueError("Las características del checkpoint no coinciden con los metadatos.")
        if net["lookback"] != champion["lookback"]:
            raise ValueError("La ventana del checkpoint no coincide con champion.json.")
    elif champion["kind"] == "sklearn":
        model = joblib.load(trained / "champion.pkl")
        net = None
    else:
        raise ValueError(f"Tipo de campeón no soportado: {champion['kind']}")
    return champion, metadata, scalers, model, net


def forecast(model, net: dict | None, champion: dict, scalers: dict, x: np.ndarray) -> np.ndarray:
    """Predice ventanas escaladas en COP/kWh, respetando el lookback guardado."""
    lookback = champion["lookback"]
    if x.ndim != 3 or not 0 < lookback <= x.shape[1]:  # noqa: PLR2004
        raise ValueError("La forma de las ventanas no es compatible con el campeón.")
    x = x[:, -lookback:, :]
    if net is None:
        scaled = model.predict(x)[..., 0]
    else:
        output = predict(model, x, batch_size=8, device="cpu")
        scaled = point_forecast(output, {"loss": net["loss"], "quantiles": net["quantiles"]})
    result = to_cop(scaled, scalers)
    if not np.isfinite(result).all():
        raise ValueError("El campeón produjo pronósticos no finitos.")
    return result


def residual_bounds(actual: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Cuantiles 5 y 95 % del residual real - pronóstico por horizonte."""
    if actual.ndim != 2 or actual.shape != predicted.shape or not len(actual):  # noqa: PLR2004
        raise ValueError("Los pronósticos y objetivos de validación son incompatibles o vacíos.")
    residuals = actual - predicted
    if not np.isfinite(residuals).all():
        raise ValueError("Los residuos de validación contienen valores no finitos.")
    return np.quantile(residuals, [0.05, 0.95], axis=0)


@st.cache_data
def validation_bounds(files: tuple, trained: Path, processed: Path) -> np.ndarray:
    champion, metadata, scalers, model, net = load_predictor(files, trained, processed)
    validation = load_split(processed, "validation")
    if validation.x.shape[2] != len(metadata["feature_columns"]):
        raise ValueError("El número de características de validación no coincide.")
    return residual_bounds(
        to_cop(validation.y, scalers), forecast(model, net, champion, scalers, validation.x)
    )


def forecast_frame(
    input_end: str, actual: np.ndarray, predicted: np.ndarray, bounds: np.ndarray, horizon: int
) -> pd.DataFrame:
    """Construye la trayectoria para un corte histórico de prueba."""
    if actual.shape != predicted.shape or bounds.shape != (2, len(predicted)):
        raise ValueError("El horizonte del modelo, los objetivos y las bandas no coinciden.")
    if not 1 <= horizon <= len(predicted):
        raise ValueError("El horizonte seleccionado está fuera del rango del modelo.")
    times = pd.to_datetime(input_end, utc=True).tz_convert("America/Bogota")
    return pd.DataFrame(
        {
            "fecha": times + pd.to_timedelta(np.arange(1, horizon + 1), unit="h"),
            "Real": actual[:horizon],
            "Pronóstico": predicted[:horizon],
            "Inferior": predicted[:horizon] + bounds[0, :horizon],
            "Superior": predicted[:horizon] + bounds[1, :horizon],
        }
    )


def show_forecast() -> None:
    st.subheader("Pronóstico histórico en prueba")
    st.caption("Elige un corte observado: no es un servicio de pronóstico en tiempo real.")
    try:
        meta = json.loads((TRAINED / "champion.json").read_text(encoding="utf-8"))
        model_file = TRAINED / ("champion.pt" if meta["kind"] == "torch" else "champion.pkl")
        files = signature([
            TRAINED / "champion.json", model_file, TRAINED / "scaler.pkl",
            PROCESSED / "feature_metadata.json", PROCESSED / "validation.npz",
            PROCESSED / "test.npz",
        ])
        champion, metadata, scalers, model, net = load_predictor(files, TRAINED, PROCESSED)
        test = load_split(PROCESSED, "test")
        validation = load_split(PROCESSED, "validation")
        if test.x.shape[2] != len(metadata["feature_columns"]) or not len(test.x):
            raise ValueError("Las ventanas de prueba no corresponden a los metadatos o están vacías.")
        val_end = pd.Timestamp(pd.to_datetime(validation.input_end, utc=True).max())
        test_start = pd.Timestamp(pd.to_datetime(test.input_end, utc=True).min())
        if val_end + pd.Timedelta(hours=int(validation.y.shape[1])) > test_start:
            raise ValueError("Los objetivos de validación se solapan con los cortes de prueba.")
        cuts = pd.to_datetime(test.input_end, utc=True).tz_convert("America/Bogota")
        selected = st.selectbox(
            "Última hora observada (hora de Colombia)",
            range(len(cuts)),
            index=len(cuts) - 1,
            format_func=lambda i: cuts[i].strftime("%Y-%m-%d %H:%M %z"),
        )
        horizon = test.y.shape[1]
        if horizon > 1:
            horizon = st.slider("Horizonte mostrado (horas)", 1, horizon, horizon)
        bounds = validation_bounds(files, TRAINED, PROCESSED)
        prediction = forecast(model, net, champion, scalers, test.x[selected : selected + 1])[0]
        frame = forecast_frame(
            test.input_end[selected], to_cop(test.y[selected], scalers), prediction, bounds, horizon
        )
    except (OSError, ValueError, KeyError, RuntimeError, EOFError, IndexError) as exc:
        st.error(f"No se pudo cargar o ejecutar el pronóstico: {exc}")
        st.info("Restaura los artefactos compatibles o ejecuta el pipeline indicado en el README.")
        return

    st.warning(
        "Banda empírica nominal del 90 %: cuantiles 5 y 95 % de los residuos "
        "(real - pronóstico) por horizonte en validación. La misma validación se usó "
        "para seleccionar el modelo; las ventanas se solapan. No es un intervalo de "
        "confianza ni ofrece cobertura garantizada; no se ha evaluado su cobertura en prueba."
    )
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(frame["fecha"], frame["Inferior"], frame["Superior"], alpha=0.2,
                    label="Banda empírica nominal 90 %")
    ax.plot(frame["fecha"], frame["Pronóstico"], label="Pronóstico")
    ax.plot(frame["fecha"], frame["Real"], label="Real", linestyle="--")
    ax.set_ylabel("Precio (COP/kWh)")
    ax.set_xlabel("Hora objetivo (Colombia)")
    ax.legend()
    fig.autofmt_xdate()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(frame, hide_index=True)


def show_metrics() -> None:
    st.subheader("Desempeño fuera de muestra")
    try:
        summary = json.loads((METRICS / "test_summary.json").read_text(encoding="utf-8"))
        metrics = pd.read_csv(METRICS / "test_metrics.csv")
        horizons = pd.read_csv(METRICS / "test_metrics_by_horizon.csv")
        st.caption(
            f"{summary['test']['windows']} ventanas y {summary['test']['hours_evaluated']} "
            "pares ventana-horizonte; los objetivos horarios pueden repetirse."
        )
        st.dataframe(metrics, hide_index=True)
        st.caption("MAE y RMSE en COP/kWh; MAPE acotado, sMAPE y acierto direccional en %.")
        st.caption("Las columnas mejora_mae son proporciones: -0,1556 equivale a -15,56 %.")
        st.line_chart(horizons.set_index("horizonte_h"))
        st.caption("MAE por horizonte (COP/kWh); 1 es la hora siguiente al corte.")
    except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
        st.error(f"No se pudieron cargar las métricas: {exc}")
        st.info("Ejecuta `python -m src.models.predict_model` con los artefactos completos.")


def show_explanations() -> None:
    st.subheader("Explicabilidad global")
    try:
        importance = pd.read_csv(METRICS / "importancia_gradientes_integrados.csv")
        importance = importance.sort_values("importancia_cop_kwh", ascending=False)
        st.bar_chart(importance.head(15).set_index("variable")["importancia_cop_kwh"])
        st.dataframe(importance, hide_index=True)
        st.caption(
            "Gradientes integrados calculados sobre prueba: media absoluta de atribuciones "
            "al pronóstico medio de 24 horas, con referencia de ceros en el espacio de "
            "entrada. Son asociaciones respecto de esa referencia, no efectos causales."
        )
    except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
        st.error(f"No se pudo cargar la explicabilidad: {exc}")
        st.info("Ejecuta `python -m src.visualization.visualize` después de la evaluación.")


def main() -> None:
    st.set_page_config(page_title="Precio de bolsa SIMEM", layout="wide")
    st.title("Pronóstico del precio de bolsa colombiano")
    st.caption("Exploración retrospectiva del modelo campeón y resultados guardados.")
    forecast_tab, metrics_tab, explain_tab = st.tabs(["Pronóstico", "Métricas", "Explicabilidad"])
    with forecast_tab:
        show_forecast()
    with metrics_tab:
        show_metrics()
    with explain_tab:
        show_explanations()


if __name__ == "__main__":
    main()
