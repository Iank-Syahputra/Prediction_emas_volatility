"""Flask application for the gold volatility dashboard."""

from __future__ import annotations

import os
import sys
from datetime import date
from pathlib import Path

from flask import Flask, jsonify, render_template, request

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from webapp.charts import line_chart
    from webapp.model_service import InferenceError, VolatilityService
else:
    from .charts import line_chart
    from .model_service import InferenceError, VolatilityService

MONTHS_LONG = [
    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
]
MONTHS_SHORT = [
    "Jan", "Feb", "Mar", "Apr", "Mei", "Jun",
    "Jul", "Agu", "Sep", "Okt", "Nov", "Des",
]


def format_number(value: float, decimals: int = 2) -> str:
    text = f"{float(value):,.{int(decimals)}f}"
    return text.replace(",", "\u00a0").replace(".", ",").replace("\u00a0", ".")


def format_date_id(value: str, style: str = "long") -> str:
    import pandas as pd

    timestamp = pd.Timestamp(value)
    if style == "short":
        return f"{timestamp.day} {MONTHS_SHORT[timestamp.month - 1]} {timestamp.year}"
    return f"{timestamp.day} {MONTHS_LONG[timestamp.month - 1]} {timestamp.year}"


def create_app(service: VolatilityService | None = None) -> Flask:
    app = Flask(__name__)
    app.config.update(
        JSON_SORT_KEYS=False,
        TEMPLATES_AUTO_RELOAD=True,
    )
    svc = service or VolatilityService()
    app.extensions["volatility_service"] = svc

    @app.template_filter("num")
    def number_filter(value: float, decimals: int = 2) -> str:
        try:
            return format_number(value, decimals)
        except (TypeError, ValueError):
            return "—"

    @app.template_filter("date_id")
    def date_filter(value: str, style: str = "long") -> str:
        try:
            return format_date_id(value, style)
        except (TypeError, ValueError):
            return str(value)

    @app.context_processor
    def inject_layout_context() -> dict[str, object]:
        active_page = {
            "index": "dashboard",
            "evaluation": "evaluation",
            "about": "about",
        }.get(request.endpoint or "", "")
        return {
            "active_page": active_page,
            "current_year": date.today().year,
            "model_name": svc.config.get("model_name", "MultiOutputLSTM"),
        }

    @app.after_request
    def add_response_headers(response):
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        return response

    # ------------------------------------------------------------------
    # Pages
    # ------------------------------------------------------------------
    @app.route("/", methods=["GET"])
    def index():
        raw_date = request.args.get("date", "").strip()
        try:
            result = svc.predict(raw_date or None)
        except InferenceError as exc:
            return render_template(
                "error.html",
                title="Tanggal tidak dapat diproses",
                message=str(exc),
            ), 400

        history = svc.history(result["as_of_date"], days=240)
        close_chart = line_chart(
            history["points"],
            [
                {
                    "key": "close",
                    "label": "Harga penutupan",
                    "color": "#9b7a2f",
                    "area": True,
                }
            ],
            y_prefix="$",
            y_decimals=0,
            aria_label="Harga penutupan emas pada sequence terpilih",
        )
        volatility_chart = line_chart(
            history["points"],
            [
                {
                    "key": "vol_20_pct",
                    "label": "Volatilitas 20 hari",
                    "color": "#2f6f8f",
                    "area": True,
                }
            ],
            y_suffix="%",
            y_decimals=2,
            y_zero=True,
            aria_label="Volatilitas realized 20 hari pada sequence terpilih",
        )

        notices: list[dict[str, str]] = []
        if result["snapped"]:
            notices.append(
                {
                    "tone": "info",
                    "text": (
                        f"Tanggal {format_date_id(result['requested_date'])} belum memiliki "
                        f"30 observasi siap fitur. Sistem memakai data terdekat yang valid, "
                        f"yaitu {format_date_id(result['as_of_date'])}."
                    ),
                }
            )
        if result["evaluation"]["tone"] == "warning":
            notices.append(
                {
                    "tone": "warning",
                    "text": result["evaluation"]["description"],
                }
            )
        elif result["split"] != "test":
            notices.append(
                {
                    "tone": "neutral",
                    "text": result["evaluation"]["description"],
                }
            )

        return render_template(
            "index.html",
            result=result,
            history=history,
            close_chart=close_chart,
            volatility_chart=volatility_chart,
            metrics=svc.metrics(),
            notices=notices,
            form_date=result["as_of_date"],
            min_date=svc.available_start.strftime("%Y-%m-%d"),
            max_date=svc.available_end.strftime("%Y-%m-%d"),
            latest_date=svc.available_end.strftime("%Y-%m-%d"),
            test_end=svc.test_end.strftime("%Y-%m-%d"),
        )

    @app.route("/evaluasi", methods=["GET"])
    def evaluation():
        metrics = svc.metrics()
        backtest = svc.backtest(30)
        backtest_chart = line_chart(
            backtest["points"],
            [
                {
                    "key": "actual_pct",
                    "label": "Aktual",
                    "color": "#8a6d3b",
                    "dash": True,
                },
                {
                    "key": "predicted_pct",
                    "label": "Prediksi LSTM",
                    "color": "#b23b3b",
                },
            ],
            y_suffix="%",
            y_zero=True,
            aria_label="Perbandingan volatilitas aktual dan prediksi LSTM H+30 pada test",
        )
        return render_template(
            "evaluation.html",
            metrics=metrics,
            backtest=backtest,
            backtest_chart=backtest_chart,
        )

    @app.route("/tentang", methods=["GET"])
    def about():
        return render_template(
            "about.html",
            config=svc.config,
            model_info=svc.model_info(),
            thresholds=svc.threshold_payload(),
            metrics=svc.metrics(),
        )

    # ------------------------------------------------------------------
    # JSON API
    # ------------------------------------------------------------------
    @app.route("/api/health", methods=["GET"])
    def api_health():
        return jsonify(
            {
                "status": "ok",
                "model_loaded": True,
                "model": svc.model_info()["name"],
                "available_start": svc.available_start.strftime("%Y-%m-%d"),
                "available_end": svc.available_end.strftime("%Y-%m-%d"),
            }
        )

    @app.route("/api/meta", methods=["GET"])
    def api_meta():
        return jsonify(
            {
                "model": svc.model_info(),
                "horizons": svc.horizons,
                "thresholds": svc.threshold_payload(),
                "available": {
                    "start": svc.available_start.strftime("%Y-%m-%d"),
                    "end": svc.available_end.strftime("%Y-%m-%d"),
                    "latest": svc.available_end.strftime("%Y-%m-%d"),
                },
                "evaluation": {
                    "test_start": svc.test_start.strftime("%Y-%m-%d"),
                    "test_end": svc.test_end.strftime("%Y-%m-%d"),
                },
                "disclaimer": (
                    "Output adalah estimasi volatilitas, bukan probabilitas kerugian "
                    "dan bukan saran investasi."
                ),
            }
        )

    @app.route("/api/predict", methods=["GET", "POST"])
    def api_predict():
        raw_date = request.args.get("date")
        if request.method == "POST":
            payload = request.get_json(silent=True)
            if isinstance(payload, dict) and payload.get("date") is not None:
                raw_date = payload.get("date")
        try:
            result = svc.predict(raw_date)
        except InferenceError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(result)

    @app.route("/api/history", methods=["GET"])
    def api_history():
        raw_date = request.args.get("date") or request.args.get("end")
        try:
            days = int(request.args.get("days", 240))
            result = svc.history(raw_date, days=days)
        except (InferenceError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(result)

    @app.route("/api/backtest", methods=["GET"])
    def api_backtest():
        try:
            horizon = int(request.args.get("horizon", 30))
            result = svc.backtest(horizon)
        except (InferenceError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(result)

    @app.route("/api/metrics", methods=["GET"])
    def api_metrics():
        return jsonify(svc.metrics())

    # ------------------------------------------------------------------
    # Error handling
    # ------------------------------------------------------------------
    @app.errorhandler(404)
    def not_found(error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Endpoint tidak ditemukan."}), 404
        return render_template(
            "error.html",
            title="Halaman tidak ditemukan",
            message="Alamat yang diminta tidak tersedia.",
        ), 404

    @app.errorhandler(500)
    def server_error(error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Terjadi kesalahan internal."}), 500
        return render_template(
            "error.html",
            title="Terjadi kesalahan",
            message="Permintaan tidak dapat diproses saat ini.",
        ), 500

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
