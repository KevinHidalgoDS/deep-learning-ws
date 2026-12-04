"""Comprobaciones de los datos y bandas del tablero."""

import dashboards.app as dashboard
import numpy as np
import pytest
from dashboards.app import forecast, forecast_frame, residual_bounds, signature


def test_residual_bands_use_signed_validation_errors_by_horizon() -> None:
    actual = np.array([[1.0, 20.0], [3.0, 24.0], [5.0, 28.0]])
    predicted = np.array([[0.0, 10.0], [0.0, 10.0], [0.0, 10.0]])
    bounds = residual_bounds(actual, predicted)
    np.testing.assert_allclose(bounds, [[1.2, 10.4], [4.8, 17.6]])
    with pytest.raises(ValueError, match="incompatibles"):
        residual_bounds(actual, predicted[:, :1])
    with pytest.raises(ValueError, match="no finitos"):
        residual_bounds(np.array([[np.nan]]), np.array([[0.0]]))


def test_forecast_frame_uses_cut_and_adds_asymmetric_residuals() -> None:
    frame = forecast_frame(
        "2026-09-19T15:00:00-0500",
        np.array([10.0, 20.0]),
        np.array([11.0, 21.0]),
        np.array([[-2.0, -3.0], [4.0, 5.0]]),
        1,
    )
    assert str(frame["fecha"][0]) == "2026-09-19 16:00:00-05:00"
    assert frame[["Real", "Pronóstico", "Inferior", "Superior"]].iloc[0].tolist() == [
        10.0,
        11.0,
        9.0,
        15.0,
    ]
    with pytest.raises(ValueError, match="horizonte seleccionado"):
        forecast_frame("2026-09-19", np.ones(2), np.ones(2), np.zeros((2, 2)), 3)


def test_forecast_crops_history_and_inverts_target_scale() -> None:
    class Model:
        def predict(self, x):
            assert x.shape == (1, 2, 1)
            np.testing.assert_array_equal(x[0, :, 0], [2, 3])
            return np.array([[[1.0], [2.0]]])

    class Scaler:
        def inverse_transform(self, values):
            return values * 10 + 100

    result = forecast(
        Model(),
        None,
        {"lookback": 2},
        {"target": Scaler()},
        np.array([[[1.0], [2.0], [3.0]]]),
    )
    np.testing.assert_array_equal(result, [[110.0, 120.0]])
    with pytest.raises(ValueError, match="forma"):
        forecast(Model(), None, {"lookback": 4}, {"target": Scaler()}, np.ones((1, 3, 1)))


def test_missing_artifact_is_explicit(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        signature([tmp_path / "champion.pt"])


def test_missing_champion_reports_error_without_hiding_other_views(tmp_path, monkeypatch) -> None:
    errors = []
    monkeypatch.setattr(dashboard, "TRAINED", tmp_path)
    monkeypatch.setattr(dashboard.st, "subheader", lambda *args: None)
    monkeypatch.setattr(dashboard.st, "caption", lambda *args: None)
    monkeypatch.setattr(dashboard.st, "info", lambda *args: None)
    monkeypatch.setattr(dashboard.st, "error", errors.append)
    dashboard.show_forecast()
    assert len(errors) == 1
    assert "champion.json" in errors[0]
