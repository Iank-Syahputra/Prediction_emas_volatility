"""Inference service for the locked multi-output LSTM.

The web application deliberately does not train, tune, or recalibrate anything.
It loads the artifacts produced by Stages 06-08 and applies the same inference
contract used by the Stage 07 evaluation:

1. take the last 30 feature-ready daily rows inside one data segment,
2. scale the 20 features with the training scaler,
3. run the locked LSTM checkpoint,
4. inverse-transform the five targets with the training target scaler,
5. clip the result at zero and assign the training q50/q80 risk categories.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "xauusd_daily_modeling.csv"

RISK_LABELS = {0: "Rendah", 1: "Sedang", 2: "Tinggi"}
RISK_KEYS = {0: "low", 1: "medium", 2: "high"}
HORIZON_CAPTIONS = {
    1: "1 hari bursa",
    5: "5 hari bursa",
    7: "7 hari bursa",
    14: "14 hari bursa",
    30: "30 hari bursa",
}

SPLIT_CONTEXT = {
    "train": {
        "status": "train",
        "label": "Data latih (in-sample)",
        "tone": "neutral",
        "description": (
            "Tanggal ini berada di periode training. Model sudah melihat data ini "
            "saat pelatihan, sehingga prediksi bukan bukti kinerja out-of-sample."
        ),
    },
    "validation": {
        "status": "validation",
        "label": "Data validasi",
        "tone": "info",
        "description": (
            "Tanggal ini berada di periode validation. Data ini dipakai untuk memilih "
            "model dan mengaudit ambang, bukan sebagai uji akhir."
        ),
    },
    "purged": {
        "status": "purged",
        "label": "Periode purged",
        "tone": "info",
        "description": (
            "Tanggal ini berada di periode purged di antara train dan validation. "
            "Periode ini tidak dipakai untuk pelatihan maupun evaluasi akhir."
        ),
    },
    "test": {
        "status": "test",
        "label": "Periode evaluasi test",
        "tone": "info",
        "description": (
            "Tanggal ini termasuk cakupan evaluasi Stage 07. Prediksi dihasilkan "
            "tanpa memakai target aktual dan dapat dibandingkan dengan hasil evaluasi."
        ),
    },
    "unused": {
        "status": "unused",
        "label": "Di luar periode evaluasi",
        "tone": "warning",
        "description": (
            "Tanggal ini berada setelah cakupan evaluasi test. Prediksi bersifat "
            "eksploratif: belum ada ground truth dan performa pada rezim ini belum diuji."
        ),
    },
}


class InferenceError(ValueError):
    """Raised when a requested date cannot form a valid 30-step sequence."""


class MultiOutputLSTM(nn.Module):
    """Architecture copied exactly from Stage 06."""

    def __init__(
        self,
        n_features: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        n_outputs: int,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, n_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        return self.head(output[:, -1, :])


@dataclass(frozen=True)
class Threshold:
    q50: float
    q80: float

    def assign(self, value: float) -> int:
        if value <= self.q50:
            return 0
        if value <= self.q80:
            return 1
        return 2


class VolatilityService:
    """Loads the locked model and serves date-based predictions."""

    def __init__(
        self,
        project_root: str | Path | None = None,
        model_dir: str | Path | None = None,
        data_path: str | Path | None = None,
    ) -> None:
        self.project_root = Path(project_root) if project_root else PROJECT_ROOT
        self.model_dir = Path(model_dir) if model_dir else self.project_root / "models"
        self.data_path = Path(data_path) if data_path else self.project_root / "data" / "processed" / "xauusd_daily_modeling.csv"

        self.config = self._read_json(self.model_dir / "model_config.json")
        self.features = [str(value) for value in self.config["features"]]
        self.targets = [str(value) for value in self.config["targets"]]
        self.horizons = [int(value) for value in self.config["horizons"]]
        self.lookback = int(self.config["lookback"])

        if len(self.features) != int(self.config["n_features"]):
            raise RuntimeError("model_config.json tidak konsisten: n_features tidak sama dengan jumlah features.")

        self.feature_scaler = joblib.load(self.model_dir / "feature_scaler.joblib")
        self.target_scaler = joblib.load(self.model_dir / "target_scaler.joblib")
        self.model = self._load_model()
        self.thresholds = self._load_thresholds()
        self.frame = self._load_frame()
        self.ready = self.frame.loc[
            self.frame["feature_ready"].eq(True)
            & self.frame[self.features].notna().all(axis=1)
        ].copy()
        self.endpoints = self._build_endpoints()

        if self.endpoints.empty:
            raise RuntimeError("Tidak ada endpoint dengan 30 observasi fitur yang lengkap.")

        self.available_start = pd.Timestamp(self.endpoints["Date"].min())
        self.available_end = pd.Timestamp(self.endpoints["Date"].max())

        evaluation_path = self.model_dir / "evaluation_summary.json"
        evaluation = self._read_json(evaluation_path) if evaluation_path.exists() else {}
        coverage = evaluation.get("coverage", {})
        self.test_start = pd.Timestamp(coverage.get("prediction_start", "2022-08-24"))
        self.test_end = pd.Timestamp(coverage.get("prediction_end", "2025-08-01"))

    # ------------------------------------------------------------------
    # Loading helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def _load_model(self) -> MultiOutputLSTM:
        checkpoint = torch.load(
            self.model_dir / "lstm_multioutput.pt",
            map_location="cpu",
            weights_only=False,
        )
        checkpoint_features = [str(value) for value in checkpoint["features"]]
        checkpoint_targets = [str(value) for value in checkpoint["targets"]]
        if checkpoint_features != self.features:
            raise RuntimeError("Urutan fitur checkpoint tidak sama dengan model_config.json.")
        if checkpoint_targets != self.targets:
            raise RuntimeError("Urutan target checkpoint tidak sama dengan model_config.json.")
        if int(checkpoint["lookback"]) != self.lookback:
            raise RuntimeError("Lookback checkpoint tidak sama dengan model_config.json.")

        model = MultiOutputLSTM(
            n_features=len(self.features),
            hidden_size=int(self.config["hidden_size"]),
            num_layers=int(self.config["num_layers"]),
            dropout=float(self.config["dropout"]),
            n_outputs=len(self.targets),
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return model

    def _load_thresholds(self) -> dict[str, Threshold]:
        frame = pd.read_csv(self.model_dir / "risk_thresholds.csv")
        required = {"Horizon", "q50", "q80"}
        if not required.issubset(frame.columns):
            raise RuntimeError("risk_thresholds.csv tidak memiliki kolom Horizon, q50, dan q80.")

        thresholds: dict[str, Threshold] = {}
        for _, row in frame.iterrows():
            label = str(row["Horizon"])
            q50 = float(row["q50"])
            q80 = float(row["q80"])
            if not (np.isfinite(q50) and np.isfinite(q80)) or q50 <= 0 or q80 <= q50:
                raise RuntimeError(f"Ambang tidak valid untuk {label}.")
            thresholds[label] = Threshold(q50=q50, q80=q80)

        for horizon in self.horizons:
            if f"H+{horizon}" not in thresholds:
                raise RuntimeError(f"Ambang untuk H+{horizon} tidak ditemukan.")
        return thresholds

    def _load_frame(self) -> pd.DataFrame:
        frame = pd.read_csv(self.data_path, parse_dates=["Date"])
        frame = frame.sort_values("Date").reset_index(drop=True)
        missing = [feature for feature in self.features if feature not in frame.columns]
        if missing:
            raise RuntimeError(f"Fitur tidak ditemukan di data: {missing}")
        if "feature_ready" not in frame.columns:
            raise RuntimeError("Kolom feature_ready tidak ditemukan di data modeling.")
        if "segment_id" not in frame.columns:
            raise RuntimeError("Kolom segment_id tidak ditemukan di data modeling.")
        return frame

    def _build_endpoints(self) -> pd.DataFrame:
        records: list[dict[str, Any]] = []
        for segment_id, sub in self.ready.groupby("segment_id", sort=True):
            sub = sub.sort_values("Date").reset_index(drop=True)
            if len(sub) < self.lookback:
                continue
            for position in range(self.lookback - 1, len(sub)):
                records.append(
                    {
                        "Date": pd.Timestamp(sub.at[position, "Date"]),
                        "segment_id": int(segment_id),
                    }
                )
        if not records:
            return pd.DataFrame(columns=["Date", "segment_id"])
        return pd.DataFrame(records).sort_values("Date").reset_index(drop=True)

    # ------------------------------------------------------------------
    # Public contract
    # ------------------------------------------------------------------
    def snap_date(self, requested_date: str | pd.Timestamp | None = None) -> pd.Timestamp:
        """Return the latest valid endpoint on or before the requested date."""
        if requested_date is None or requested_date == "":
            return self.available_end

        try:
            requested = pd.Timestamp(requested_date).normalize()
        except (TypeError, ValueError) as exc:
            raise InferenceError(
                "Format tanggal tidak valid. Gunakan format YYYY-MM-DD."
            ) from exc

        if pd.isna(requested):
            raise InferenceError("Format tanggal tidak valid. Gunakan format YYYY-MM-DD.")
        if requested < self.available_start:
            raise InferenceError(
                f"Tanggal {requested.date()} berada sebelum data prediksi pertama "
                f"({self.available_start.date()})."
            )

        candidates = self.endpoints.loc[self.endpoints["Date"] <= requested, "Date"]
        if candidates.empty:
            raise InferenceError(
                f"Tidak ada sequence 30 observasi yang berakhir pada atau sebelum {requested.date()}."
            )
        return pd.Timestamp(candidates.max())

    def predict(self, requested_date: str | pd.Timestamp | None = None) -> dict[str, Any]:
        """Predict five volatility horizons for a date using the locked model."""
        requested = None
        if requested_date not in (None, ""):
            try:
                requested = pd.Timestamp(requested_date).normalize()
            except (TypeError, ValueError) as exc:
                raise InferenceError(
                    "Format tanggal tidak valid. Gunakan format YYYY-MM-DD."
                ) from exc

        as_of = self.snap_date(requested)
        endpoint_rows = self.endpoints.loc[self.endpoints["Date"] == as_of]
        if endpoint_rows.empty:
            raise InferenceError(f"Endpoint {as_of.date()} tidak ditemukan.")
        segment_id = int(endpoint_rows.iloc[0]["segment_id"])

        sequence = self.ready.loc[
            (self.ready["segment_id"] == segment_id)
            & (self.ready["Date"] <= as_of)
        ].sort_values("Date").tail(self.lookback)

        if len(sequence) != self.lookback:
            raise InferenceError(
                f"Sequence untuk {as_of.date()} hanya memiliki {len(sequence)} baris; "
                f"dibutuhkan {self.lookback} baris."
            )
        if pd.Timestamp(sequence["Date"].max()) != as_of:
            raise InferenceError(
                f"Sequence tidak berakhir tepat pada {as_of.date()}."
            )

        raw_values = sequence[self.features].to_numpy(dtype=np.float32)
        scaled_values = self.feature_scaler.transform(
            raw_values.reshape(-1, len(self.features))
        ).reshape(1, self.lookback, len(self.features)).astype(np.float32)

        with torch.no_grad():
            scaled_prediction = self.model(
                torch.tensor(scaled_values, dtype=torch.float32)
            ).cpu().numpy()

        values = np.clip(
            self.target_scaler.inverse_transform(scaled_prediction)[0],
            1e-8,
            None,
        )

        end_row = self.frame.loc[
            (self.frame["Date"] == as_of)
            & (self.frame["segment_id"] == segment_id)
        ].iloc[0]
        split = str(end_row.get("split", "unused"))
        evaluation = dict(SPLIT_CONTEXT.get(split, SPLIT_CONTEXT["unused"]))
        evaluation["outside_evaluation"] = split not in {"test", "train", "validation", "purged"}
        evaluation["test_start"] = str(self.test_start.date())
        evaluation["test_end"] = str(self.test_end.date())

        horizon_rows: list[dict[str, Any]] = []
        for index, horizon in enumerate(self.horizons):
            value = float(values[index])
            threshold = self.thresholds[f"H+{horizon}"]
            risk_id = threshold.assign(value)
            scale_max = max(threshold.q80 * 1.35, value * 1.15, 1e-8)
            horizon_rows.append(
                {
                    "horizon": int(horizon),
                    "caption": HORIZON_CAPTIONS.get(horizon, f"{horizon} hari bursa"),
                    "value": value,
                    "value_pct": value * 100.0,
                    "risk_id": int(risk_id),
                    "risk_label": RISK_LABELS[risk_id],
                    "risk_key": RISK_KEYS[risk_id],
                    "q50": float(threshold.q50),
                    "q80": float(threshold.q80),
                    "q50_pct": float(threshold.q50 * 100.0),
                    "q80_pct": float(threshold.q80 * 100.0),
                    "q50_pos": float(min(threshold.q50 / scale_max * 100.0, 97.0)),
                    "q80_pos": float(min(threshold.q80 / scale_max * 100.0, 98.0)),
                    "value_pos": float(min(max(value / scale_max * 100.0, 1.5), 98.5)),
                }
            )

        values_pct = np.asarray([row["value_pct"] for row in horizon_rows], dtype=float)
        highest_index = int(np.argmax(values_pct))
        risk_counts = {label: 0 for label in RISK_LABELS.values()}
        for row in horizon_rows:
            risk_counts[row["risk_label"]] += 1

        h1 = float(values_pct[0])
        h30 = float(values_pct[-1])
        if h30 > h1 * 1.05:
            trend, trend_label = "up", "Meningkat"
        elif h30 < h1 * 0.95:
            trend, trend_label = "down", "Menurun"
        else:
            trend, trend_label = "flat", "Relatif stabil"

        requested_iso = requested.strftime("%Y-%m-%d") if requested is not None else None
        snapped = requested is not None and requested != as_of

        return {
            "requested_date": requested_iso,
            "as_of_date": as_of.strftime("%Y-%m-%d"),
            "as_of_label": self.format_date_id(as_of),
            "snapped": bool(snapped),
            "segment_id": segment_id,
            "split": split,
            "lookback": {
                "rows": int(len(sequence)),
                "start": pd.Timestamp(sequence["Date"].min()).strftime("%Y-%m-%d"),
                "end": as_of.strftime("%Y-%m-%d"),
                "span_days": int((as_of - pd.Timestamp(sequence["Date"].min())).days),
            },
            "market": {
                "close": float(end_row["Close"]),
                "daily_change_pct": float(end_row["log_return"]) * 100.0,
                "vol_5_pct": float(end_row["vol_5"]) * 100.0,
                "vol_20_pct": float(end_row["vol_20"]) * 100.0,
                "vol_30_pct": float(end_row["vol_30"]) * 100.0,
                "atr_14_pct": float(end_row["atr_14"]) * 100.0,
                "high_low_range_pct": float(end_row["high_low_range"]) * 100.0,
                "drawdown_30_pct": float(end_row["drawdown_30"]) * 100.0,
                "volume_rel_20": float(end_row["volume_rel_20"]),
                "volume": int(end_row["Volume"]),
            },
            "horizons": horizon_rows,
            "summary": {
                "mean_estimate_pct": float(values_pct.mean()),
                "highest_horizon": int(horizon_rows[highest_index]["horizon"]),
                "highest_value_pct": float(values_pct[highest_index]),
                "max_risk_id": int(max(row["risk_id"] for row in horizon_rows)),
                "max_risk_label": RISK_LABELS[max(row["risk_id"] for row in horizon_rows)],
                "risk_counts": risk_counts,
                "trend": trend,
                "trend_label": trend_label,
            },
            "evaluation": evaluation,
            "limitations": [
                "Kategori risiko adalah interpretasi ordinal, bukan probabilitas kerugian.",
                "Recall kategori Tinggi masih rendah, terutama pada H+1.",
                "Prediksi setelah 1 Agustus 2025 berada di luar cakupan evaluasi test.",
                "Model tidak memprediksi arah harga dan bukan saran investasi.",
            ],
        }

    def history(
        self,
        requested_date: str | pd.Timestamp | None = None,
        days: int = 240,
    ) -> dict[str, Any]:
        """Return the recent realized-volatility series for the selected segment."""
        try:
            days = int(days)
        except (TypeError, ValueError) as exc:
            raise InferenceError("Parameter days harus berupa bilangan bulat.") from exc
        if days < 30 or days > 730:
            raise InferenceError("Parameter days harus berada di antara 30 dan 730.")

        as_of = self.snap_date(requested_date)
        endpoint_rows = self.endpoints.loc[self.endpoints["Date"] == as_of]
        segment_id = int(endpoint_rows.iloc[0]["segment_id"])
        subset = self.ready.loc[
            (self.ready["segment_id"] == segment_id)
            & (self.ready["Date"] <= as_of)
        ].sort_values("Date")

        window = subset.loc[subset["Date"] >= as_of - pd.Timedelta(days=days)]
        if len(window) < 2:
            window = subset.tail(60)

        points = [
            {
                "date": pd.Timestamp(row["Date"]).strftime("%Y-%m-%d"),
                "close": float(row["Close"]),
                "vol_20_pct": float(row["vol_20"]) * 100.0,
            }
            for _, row in window.iterrows()
        ]
        return {
            "as_of_date": as_of.strftime("%Y-%m-%d"),
            "segment_id": segment_id,
            "days": days,
            "points": points,
        }

    def backtest(self, horizon: int = 30) -> dict[str, Any]:
        """Return actual versus LSTM test predictions for one horizon."""
        try:
            horizon = int(horizon)
        except (TypeError, ValueError) as exc:
            raise InferenceError("Horizon harus berupa bilangan bulat.") from exc
        if horizon not in self.horizons:
            raise InferenceError(
                f"Horizon H+{horizon} tidak tersedia. Pilih salah satu dari {self.horizons}."
            )

        frame = pd.read_csv(self.model_dir / "test_predictions.csv", parse_dates=["Date"])
        actual_column = f"actual_h{horizon}"
        predicted_column = f"lstm_h{horizon}"
        missing = [column for column in [actual_column, predicted_column] if column not in frame.columns]
        if missing:
            raise RuntimeError(f"Kolom backtest tidak ditemukan: {missing}")

        points = [
            {
                "date": pd.Timestamp(row["Date"]).strftime("%Y-%m-%d"),
                "actual_pct": float(row[actual_column]) * 100.0,
                "predicted_pct": float(row[predicted_column]) * 100.0,
            }
            for _, row in frame.iterrows()
        ]
        last = points[-1]
        errors = [abs(point["actual_pct"] - point["predicted_pct"]) for point in points]
        return {
            "horizon": horizon,
            "points": points,
            "n": len(points),
            "start": points[0]["date"],
            "end": points[-1]["date"],
            "last": last,
            "mae_pct": float(np.mean(errors)),
        }

    def metrics(self) -> dict[str, Any]:
        """Build the evaluation payload used by the evaluation page and API."""
        comparison = pd.read_csv(self.model_dir / "test_comparison.csv")
        risk = pd.read_csv(self.model_dir / "risk_metrics.csv")
        improvement = pd.read_csv(self.model_dir / "test_improvement.csv")
        evaluation_path = self.model_dir / "evaluation_summary.json"
        evaluation = self._read_json(evaluation_path) if evaluation_path.exists() else {}

        models = [
            {"key": "lstm", "label": "LSTM"},
            {"key": "ridge", "label": "Ridge"},
            {"key": "naive", "label": "Naive vol_20"},
        ]
        model_names = {"lstm": "LSTM", "ridge": "Ridge", "naive": "Naive vol_20"}

        per_horizon: list[dict[str, Any]] = []
        for horizon in self.horizons:
            label = f"H+{horizon}"
            row: dict[str, Any] = {"horizon": label}
            for model in models:
                match = comparison.loc[
                    (comparison["model"] == model_names[model["key"]])
                    & (comparison["Horizon"] == label)
                ]
                if match.empty:
                    raise RuntimeError(f"Metrik {model['label']} {label} tidak ditemukan.")
                record = match.iloc[0]
                row[f"{model['key']}_mae"] = float(record["MAE (%)"])
                row[f"{model['key']}_rmse"] = float(record["RMSE (%)"])
                row[f"{model['key']}_r2"] = float(record["R2"])
                row[f"{model['key']}_corr"] = float(record["Corr"])
            per_horizon.append(row)

        risk_rows: list[dict[str, Any]] = []
        for horizon in self.horizons:
            label = f"H+{horizon}"
            match = risk.loc[
                (risk["model"] == "LSTM") & (risk["horizon"] == label)
            ]
            if match.empty:
                raise RuntimeError(f"Metrik risiko LSTM {label} tidak ditemukan.")
            record = match.iloc[0]
            risk_rows.append(
                {
                    "horizon": label,
                    "accuracy": float(record["accuracy"]),
                    "adjacent_accuracy": float(record["adjacent_accuracy"]),
                    "macro_f1": float(record["macro_f1"]),
                    "high_precision": float(record["high_precision"]),
                    "high_recall": float(record["high_recall"]),
                    "high_f1": float(record["high_f1"]),
                    "actual_high_rate": float(record["actual_high_rate"]),
                    "predicted_high_rate": float(record["predicted_high_rate"]),
                }
            )

        lstm_rows = comparison.loc[comparison["model"] == "LSTM"]
        lstm_mean = {
            "mae_pct": float(lstm_rows["MAE (%)"].mean()),
            "rmse_pct": float(lstm_rows["RMSE (%)"].mean()),
            "r2": float(lstm_rows["R2"].mean()),
            "corr": float(lstm_rows["Corr"].mean()),
        }

        risk_lstm = risk.loc[risk["model"] == "LSTM"]
        risk_mean = {
            "macro_f1": float(risk_lstm["macro_f1"].mean()),
            "high_recall": float(risk_lstm["high_recall"].mean()),
            "high_precision": float(risk_lstm["high_precision"].mean()),
            "adjacent_accuracy": float(risk_lstm["adjacent_accuracy"].mean()),
        }

        naive_improvement = improvement.loc[improvement["Pembanding"] == "Naive vol_20"]
        improvement_payload = {
            str(row["Metrik"]): float(row["Perbaikan relatif (%)"])
            for _, row in naive_improvement.iterrows()
        }

        coverage = evaluation.get("coverage", {})
        return {
            "models": models,
            "per_horizon": per_horizon,
            "risk_rows": risk_rows,
            "lstm_mean": lstm_mean,
            "risk_mean": risk_mean,
            "improvement": improvement_payload,
            "coverage": {
                "test_sequences": int(coverage.get("test_sequences", 0)),
                "test_model_ready": int(coverage.get("test_model_ready", 0)),
                "coverage_pct": float(coverage.get("coverage_pct", 0.0)),
                "prediction_start": coverage.get("prediction_start"),
                "prediction_end": coverage.get("prediction_end"),
                "test_period_end": coverage.get("test_period_end"),
                "post_gap_sequences": int(coverage.get("post_gap_sequences", 0)),
            },
            "limitations": list(evaluation.get("limitations", [])),
        }

    def threshold_payload(self) -> list[dict[str, Any]]:
        return [
            {
                "horizon": f"H+{horizon}",
                "q50_pct": float(self.thresholds[f"H+{horizon}"].q50 * 100.0),
                "q80_pct": float(self.thresholds[f"H+{horizon}"].q80 * 100.0),
            }
            for horizon in self.horizons
        ]

    def model_info(self) -> dict[str, Any]:
        return {
            "name": str(self.config.get("model_name", "MultiOutputLSTM")),
            "framework": str(self.config.get("framework", "PyTorch")),
            "lookback": self.lookback,
            "n_features": len(self.features),
            "n_targets": len(self.targets),
            "hidden_size": int(self.config["hidden_size"]),
            "num_layers": int(self.config["num_layers"]),
            "dropout": float(self.config["dropout"]),
            "features": self.features,
            "targets": self.targets,
            "horizons": self.horizons,
        }

    @staticmethod
    def format_date_id(value: str | pd.Timestamp) -> str:
        months = [
            "Januari", "Februari", "Maret", "April", "Mei", "Juni",
            "Juli", "Agustus", "September", "Oktober", "November", "Desember",
        ]
        timestamp = pd.Timestamp(value)
        return f"{timestamp.day} {months[timestamp.month - 1]} {timestamp.year}"
