"""Smoke and regression tests for the web system."""

from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from webapp.app import create_app
from webapp.model_service import VolatilityService

ROOT = Path(__file__).resolve().parents[2]


class WebSystemTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.service = VolatilityService(project_root=ROOT)
        cls.app = create_app(service=cls.service)
        cls.app.config.update(TESTING=True)
        cls.client = cls.app.test_client()
        cls.stage7 = pd.read_csv(
            ROOT / "models" / "test_predictions.csv",
            parse_dates=["Date"],
        )

    def test_health(self) -> None:
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["status"], "ok")
        self.assertTrue(payload["model_loaded"])

    def test_dashboard_renders_five_horizons(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        html = response.data.decode("utf-8")
        self.assertEqual(html.count('class="prediction-card'), 5)
        self.assertIn("Volatilitas yang diperkirakan", html)
        self.assertIn("Bukan saran investasi", html)

    def test_prediction_matches_stage7(self) -> None:
        response = self.client.get("/api/predict?date=2025-08-01")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["as_of_date"], "2025-08-01")
        saved = self.stage7.loc[self.stage7["Date"] == pd.Timestamp("2025-08-01")].iloc[0]
        for item in payload["horizons"]:
            expected = float(saved[f"lstm_h{item['horizon']}"])
            self.assertAlmostEqual(item["value"], expected, delta=1e-8)

    def test_latest_prediction_is_outside_evaluation(self) -> None:
        response = self.client.get("/api/predict")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["as_of_date"], "2026-01-13")
        self.assertEqual(payload["split"], "unused")
        self.assertTrue(payload["evaluation"]["outside_evaluation"])
        self.assertEqual(len(payload["horizons"]), 5)

    def test_date_after_data_snaps_to_latest(self) -> None:
        response = self.client.get("/api/predict?date=2026-01-30")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["as_of_date"], "2026-01-13")
        self.assertTrue(payload["snapped"])

    def test_invalid_date_returns_400(self) -> None:
        response = self.client.get("/api/predict?date=1900-01-01")
        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.get_json())

    def test_evaluation_page(self) -> None:
        response = self.client.get("/evaluasi")
        self.assertEqual(response.status_code, 200)
        html = response.data.decode("utf-8")
        self.assertIn("Metrik per horizon", html)
        self.assertIn("Kinerja kategori LSTM", html)
        self.assertIn("0,287%", html)

    def test_about_page(self) -> None:
        response = self.client.get("/tentang")
        self.assertEqual(response.status_code, 200)
        html = response.data.decode("utf-8")
        self.assertIn("Kontrak inferensi", html)
        self.assertIn("q50/q80 training", html)

    def test_metrics_and_backtest_api(self) -> None:
        metrics = self.client.get("/api/metrics")
        self.assertEqual(metrics.status_code, 200)
        self.assertEqual(len(metrics.get_json()["per_horizon"]), 5)

        backtest = self.client.get("/api/backtest?horizon=30")
        self.assertEqual(backtest.status_code, 200)
        payload = backtest.get_json()
        self.assertEqual(payload["horizon"], 30)
        self.assertEqual(payload["n"], 759)

    def test_post_predict(self) -> None:
        response = self.client.post("/api/predict", json={"date": "2025-08-01"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["as_of_date"], "2025-08-01")


if __name__ == "__main__":
    unittest.main()
