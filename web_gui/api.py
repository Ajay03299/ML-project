"""Pure-ASGI live ML inference backend for the Madrid Traffic Forecasting Web GUI.

Run from ML-project root:
    .venv/bin/uvicorn web_gui.api:app --host 127.0.0.1 --port 8080

Integrates directly with the implemented ML pipeline (src.data, app.forecast_data,
src.artifacts, and saved models/*.joblib) without modifying any existing project code.
"""
from __future__ import annotations

import io
import json
import mimetypes
import sys
from functools import lru_cache
from pathlib import Path
from urllib.parse import parse_qs

import joblib
import numpy as np
import pandas as pd

GUI_DIR = Path(__file__).resolve().parent
REPO_DIR = GUI_DIR.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from app.forecast_data import day_forecasts, serving_dataset
from src.artifacts import file_hash
from src.data import load_panel

MODELS_DIR = REPO_DIR / "models"
_CTX: dict | None = None


def _get_context() -> dict:
    """Lazy-load panel, held-out serving dataset, and manifest once."""
    global _CTX
    if _CTX is not None:
        return _CTX

    meta_path = MODELS_DIR / "meta.json"
    if not meta_path.exists():
        raise RuntimeError("models/meta.json not found. Run experiments.run_benchmark first.")

    info = json.loads(meta_path.read_text(encoding="utf-8"))
    panel = load_panel(info["source"], n_sensors=info["n_sensors"])
    X, y, meta = serving_dataset(panel, info)

    # Sensor P95 capacity from training period for congestion classification
    train_mask = panel.index <= pd.Timestamp(info["train_end"])
    train_flow = panel.flow[train_mask]
    p50 = np.nanpercentile(train_flow, 50, axis=0)
    p80 = np.nanpercentile(train_flow, 80, axis=0)
    p95 = np.nanpercentile(train_flow, 95, axis=0)
    capacity = {
        int(sid): {
            "p50": round(float(p50[i]), 1),
            "p80": round(float(p80[i]), 1),
            "p95": round(float(p95[i]), 1),
        }
        for i, sid in enumerate(panel.sensors)
    }

    dates = sorted({d.strftime("%Y-%m-%d") for d in meta["target_time"].dt.date.unique()})
    sensors = sorted(int(s) for s in meta["sensor"].unique().tolist())

    # Order models with best ML models first
    preferred = [
        "XGBoost", "LightGBM", "RandomForest", "HistGradientBoosting",
        "DecisionTree", "Ridge", "SeasonalNaive_week", "Persistence",
    ]
    avail = list(info["model_runs"].keys())
    ordered = [m for m in preferred if m in avail] + [m for m in avail if m not in preferred]

    _CTX = {
        "info": info,
        "panel": panel,
        "X": X,
        "y": y,
        "meta": meta,
        "models": ordered,
        "dates": dates,
        "sensors": sensors,
        "capacity": capacity,
    }
    return _CTX


@lru_cache(maxsize=10)
def _load_model(name: str, expected_sha: str):
    path = MODELS_DIR / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Saved model missing: {name}")
    if file_hash(path) != expected_sha:
        raise ValueError(f"Hash mismatch for {name}. Re-run experiments.run_benchmark.")
    return joblib.load(path)


def _model_for(ctx: dict, name: str):
    rec = ctx["info"]["model_runs"].get(name)
    if not rec:
        raise KeyError(f"Model {name} not in models/meta.json")
    return _load_model(name, rec["sha256"])


def _congestion_level(flow: float, cap: dict) -> dict:
    if flow >= cap["p95"]:
        return {"level": "Congested", "color": "#b91c1c", "pct_cap": round(flow / max(cap["p95"], 1) * 100, 1)}
    if flow >= cap["p80"]:
        return {"level": "Heavy", "color": "#d97706", "pct_cap": round(flow / max(cap["p95"], 1) * 100, 1)}
    if flow >= cap["p50"]:
        return {"level": "Moderate", "color": "#1d4ed8", "pct_cap": round(flow / max(cap["p95"], 1) * 100, 1)}
    return {"level": "Free Flow", "color": "#0f766e", "pct_cap": round(flow / max(cap["p95"], 1) * 100, 1)}


def _metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - actual
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = float(np.sum(np.abs(actual)))
    wape = float(np.sum(np.abs(err)) / denom) if denom > 0 else 0.0
    ss_tot = float(np.sum((actual - np.mean(actual)) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else 0.0
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "R2": round(r2, 4), "WAPE": round(wape, 4)}


async def _read_body(receive) -> bytes:
    chunks = []
    while True:
        msg = await receive()
        chunks.append(msg.get("body", b""))
        if not msg.get("more_body", False):
            break
    return b"".join(chunks)


async def _send_bytes(send, body: bytes, content_type: str, status: int = 200, extra_headers=None):
    headers = [
        (b"content-type", content_type.encode("utf-8")),
        (b"content-length", str(len(body)).encode("utf-8")),
        (b"cache-control", b"no-store"),
    ]
    if extra_headers:
        headers.extend(extra_headers)
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


async def _send_json(send, payload, status: int = 200):
    await _send_bytes(send, json.dumps(payload, default=str).encode("utf-8"), "application/json; charset=utf-8", status)


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            msg = await receive()
            if msg["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            elif msg["type"] == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return
        return

    if scope["type"] != "http":
        return

    method = scope["method"].upper()
    path = scope["path"]
    qs = parse_qs(scope.get("query_string", b"").decode("utf-8"))

    try:
        # ---- API ROUTES ----
        if path == "/api/status" and method == "GET":
            ctx = _get_context()
            info = ctx["info"]
            await _send_json(send, {
                "live": True,
                "source": info["source"],
                "unit": info["unit"],
                "horizon_min": info["horizon_min"],
                "n_sensors": len(ctx["sensors"]),
                "n_features": len(info["columns"]),
                "columns": info["columns"],
                "models": ctx["models"],
                "dates": ctx["dates"],
                "sensors": ctx["sensors"],
                "run_id": info["run_id"][:12],
                "train_end": info["train_end"],
                "val_end": info["val_end"],
            })
            return

        if path == "/api/live_day" and method == "GET":
            ctx = _get_context()
            sensor = int(qs.get("sensor", [ctx["sensors"][0]])[0])
            date_str = qs.get("date", [ctx["dates"][-2]])[0]
            req_models = [m.strip() for m in qs.get("models", ["XGBoost,LightGBM,RandomForest,Ridge"])[0].split(",") if m.strip()]
            names = [m for m in req_models if m in ctx["models"]] or ctx["models"][:3]

            loaded = {m: _model_for(ctx, m) for m in names}
            day = day_forecasts(ctx["X"], ctx["y"], ctx["meta"], loaded, sensor, pd.Timestamp(date_str).date(), names)
            if day.empty:
                await _send_json(send, {"error": "No valid held-out intervals for this sensor/date."}, 404)
                return

            actual = day["actual"].to_numpy(dtype=float)
            rows = []
            ml_names = [m for m in names if m not in ("Persistence", "SeasonalNaive_week")]
            band_names = ml_names if len(ml_names) >= 2 else names

            for _, r in day.iterrows():
                preds = {m: round(float(r[m]), 1) for m in names}
                bvals = [float(r[m]) for m in band_names]
                rows.append({
                    "target_time": r["target_time"].strftime("%Y-%m-%d %H:%M"),
                    "label": r["target_time"].strftime("%H:%M"),
                    "actual": round(float(r["actual"]), 1),
                    "preds": preds,
                    "band_min": round(float(min(bvals)), 1),
                    "band_max": round(float(max(bvals)), 1),
                    "consensus": round(float(np.mean(bvals)), 1),
                })

            model_metrics = {m: _metrics(actual, day[m].to_numpy(dtype=float)) for m in names}
            if len(band_names) >= 2:
                ens = np.mean([day[m].to_numpy(dtype=float) for m in band_names], axis=0)
                model_metrics["EnsembleMean"] = _metrics(actual, ens)

            cap = ctx["capacity"].get(sensor, {"p50": 300, "p80": 600, "p95": 900})
            await _send_json(send, {
                "sensor": sensor,
                "date": date_str,
                "models": names,
                "capacity": cap,
                "rows": rows,
                "metrics": model_metrics,
                "peak_congestion": _congestion_level(float(np.max(actual)), cap),
            })
            return

        if path == "/api/live_point" and method == "GET":
            ctx = _get_context()
            sensor = int(qs.get("sensor", [ctx["sensors"][0]])[0])
            date_str = qs.get("date", [ctx["dates"][-2]])[0]
            hour = int(qs.get("hour", ["14"])[0])
            req_models = [m.strip() for m in qs.get("models", ["XGBoost,LightGBM,RandomForest,Ridge"])[0].split(",") if m.strip()]
            names = [m for m in req_models if m in ctx["models"]] or ctx["models"][:3]

            target = pd.Timestamp(f"{date_str} {hour:02d}:00:00")
            origin = target - pd.Timedelta(minutes=ctx["info"]["horizon_min"])
            sel = (ctx["meta"]["sensor"] == sensor) & (ctx["meta"]["target_time"] == target)
            if not sel.any():
                await _send_json(send, {"error": "No valid forecast at this timestamp (missing/faulty reading)."}, 404)
                return

            X_row = ctx["X"].loc[sel]
            actual = float(ctx["y"].loc[sel].iloc[0])
            preds = {}
            for m in names:
                p = float(_model_for(ctx, m).predict(X_row)[0])
                preds[m] = {"pred": round(p, 1), "abs_err": round(abs(p - actual), 1)}

            # 24h observed history before origin
            panel = ctx["panel"]
            pos = int(np.flatnonzero(panel.sensors == sensor)[0])
            mask = (panel.index >= origin - pd.Timedelta(hours=23)) & (panel.index <= origin)
            history = [
                {"time": ts.strftime("%Y-%m-%d %H:%M"), "label": ts.strftime("%H:%M"),
                 "flow": None if np.isnan(v) else round(float(v), 1)}
                for ts, v in zip(panel.index[mask], panel.flow[mask, pos])
            ]

            cap = ctx["capacity"].get(sensor, {"p50": 300, "p80": 600, "p95": 900})
            best_pred = next(iter(preds.values()))["pred"]
            features = {k: round(float(v), 4) if isinstance(v, (int, float, np.floating, np.integer)) else v
                        for k, v in X_row.iloc[0].to_dict().items()}

            await _send_json(send, {
                "sensor": sensor,
                "origin_time": origin.strftime("%Y-%m-%d %H:%M"),
                "target_time": target.strftime("%Y-%m-%d %H:%M"),
                "actual": round(actual, 1),
                "predictions": preds,
                "congestion": _congestion_level(best_pred, cap),
                "capacity": cap,
                "history": history,
                "features": features,
            })
            return

        if path == "/api/what_if" and method == "POST":
            ctx = _get_context()
            body = json.loads((await _read_body(receive)).decode("utf-8"))
            sensor = int(body.get("sensor", ctx["sensors"][0]))
            date_str = body.get("date", ctx["dates"][-2])
            hour = int(body.get("hour", 14))
            req_models = body.get("models") or ["XGBoost", "LightGBM", "RandomForest", "HistGradientBoosting", "Ridge"]
            names = [m for m in req_models if m in ctx["models"]] or ctx["models"][:4]
            ov = body.get("overrides") or {}

            target = pd.Timestamp(f"{date_str} {hour:02d}:00:00")
            sel = (ctx["meta"]["sensor"] == sensor) & (ctx["meta"]["target_time"] == target)
            if not sel.any():
                # Fallback to nearest available hour on that date for this sensor
                sel_day = (ctx["meta"]["sensor"] == sensor) & (ctx["meta"]["target_time"].dt.date == pd.Timestamp(date_str).date())
                if not sel_day.any():
                    await _send_json(send, {"error": "No valid feature row for this sensor/date."}, 404)
                    return
                idx_first = ctx["meta"].index[sel_day][0]
                X_base = ctx["X"].loc[[idx_first]].copy()
                actual = float(ctx["y"].loc[idx_first])
                target = ctx["meta"].loc[idx_first, "target_time"]
            else:
                X_base = ctx["X"].loc[sel].copy()
                actual = float(ctx["y"].loc[sel].iloc[0])

            X_mod = X_base.copy()
            # Apply realistic, consistent feature perturbations
            flow_scale = 1.0 + float(ov.get("flow_scale_pct", 0.0)) / 100.0
            if flow_scale != 1.0:
                for col in X_mod.columns:
                    if col.startswith("flow_lag") or col.startswith("flow_roll_mean") or col.startswith("flow_roll_max") or col.startswith("flow_roll_min"):
                        X_mod[col] = X_mod[col] * flow_scale
                    elif col == "flow_diff":
                        X_mod[col] = X_mod[col] * flow_scale

            seasonal_scale = 1.0 + float(ov.get("seasonal_scale_pct", 0.0)) / 100.0
            if seasonal_scale != 1.0:
                for col in ("flow_yesterday", "flow_lastweek"):
                    if col in X_mod.columns:
                        X_mod[col] = X_mod[col] * seasonal_scale

            nbr_scale = 1.0 + float(ov.get("neighbor_scale_pct", 0.0)) / 100.0
            if nbr_scale != 1.0:
                for col in X_mod.columns:
                    if col.startswith("nbr_"):
                        X_mod[col] = X_mod[col] * nbr_scale

            if "target_hour" in ov and ov["target_hour"] is not None:
                th = int(ov["target_hour"]) % 24
                if "slot" in X_mod.columns:
                    X_mod["slot"] = float(th)
                angle = 2.0 * np.pi * th / 24.0
                if "tod_sin" in X_mod.columns:
                    X_mod["tod_sin"] = float(np.sin(angle))
                if "tod_cos" in X_mod.columns:
                    X_mod["tod_cos"] = float(np.cos(angle))

            if "is_weekend" in ov and ov["is_weekend"] is not None and "is_weekend" in X_mod.columns:
                X_mod["is_weekend"] = float(1 if ov["is_weekend"] else 0)
            if "is_holiday" in ov and ov["is_holiday"] is not None and "is_holiday" in X_mod.columns:
                X_mod["is_holiday"] = float(1 if ov["is_holiday"] else 0)

            cap = ctx["capacity"].get(sensor, {"p50": 300, "p80": 600, "p95": 900})
            results = []
            for m in names:
                mdl = _model_for(ctx, m)
                p_base = float(mdl.predict(X_base)[0])
                p_mod = float(mdl.predict(X_mod)[0])
                delta = p_mod - p_base
                pct = (delta / max(abs(p_base), 1.0)) * 100.0
                results.append({
                    "model": m,
                    "baseline": round(p_base, 1),
                    "scenario": round(p_mod, 1),
                    "delta": round(delta, 1),
                    "delta_pct": round(pct, 1),
                    "congestion": _congestion_level(p_mod, cap),
                })

            await _send_json(send, {
                "sensor": sensor,
                "target_time": target.strftime("%Y-%m-%d %H:%M"),
                "actual": round(actual, 1),
                "capacity": cap,
                "results": results,
            })
            return

        if path == "/api/sample_csv" and method == "GET":
            ctx = _get_context()
            n = max(1, min(50, int(qs.get("n", ["15"])[0])))
            sample_X = ctx["X"].iloc[-n:].copy()
            sample_X.insert(0, "target_time", ctx["meta"]["target_time"].iloc[-n:].dt.strftime("%Y-%m-%d %H:%M").to_numpy())
            sample_X["actual"] = np.round(ctx["y"].iloc[-n:].to_numpy(), 1)
            csv_bytes = sample_X.to_csv(index=False).encode("utf-8")
            await _send_bytes(
                send,
                csv_bytes,
                "text/csv; charset=utf-8",
                200,
                [(b"content-disposition", b'attachment; filename="madrid_sample_features.csv"')],
            )
            return

        if path == "/api/batch_predict" and method == "POST":
            ctx = _get_context()
            body = json.loads((await _read_body(receive)).decode("utf-8"))
            model_name = body.get("model", ctx["models"][0])
            csv_text = body.get("csv_text", "")
            if model_name not in ctx["models"]:
                await _send_json(send, {"error": f"Unknown model: {model_name}"}, 400)
                return

            df = pd.read_csv(io.StringIO(csv_text))
            cols = ctx["info"]["columns"]
            missing = [c for c in cols if c not in df.columns]
            if missing:
                await _send_json(send, {"error": f"CSV missing required feature columns: {missing[:8]}"}, 400)
                return

            X_in = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
            preds = _model_for(ctx, model_name).predict(X_in)
            out_df = pd.DataFrame({
                "row": np.arange(1, len(df) + 1),
                "target_time": df["target_time"].astype(str) if "target_time" in df.columns else "",
                "sensor_id": df["sensor_id"] if "sensor_id" in df.columns else "",
                "flow_lag0": np.round(X_in["flow_lag0"], 1) if "flow_lag0" in X_in.columns else None,
                "predicted_flow": np.round(preds, 1),
            })

            eval_metrics = None
            if "actual" in df.columns:
                actual = pd.to_numeric(df["actual"], errors="coerce")
                valid = actual.notna()
                out_df["actual"] = np.round(actual, 1)
                out_df["abs_error"] = np.round(np.abs(out_df["predicted_flow"] - actual), 1)
                if valid.any():
                    eval_metrics = _metrics(actual[valid].to_numpy(dtype=float), preds[valid.to_numpy()])

            await _send_json(send, {
                "model": model_name,
                "n_rows": len(out_df),
                "metrics": eval_metrics,
                "rows": out_df.where(pd.notna(out_df), None).to_dict(orient="records"),
                "csv": out_df.to_csv(index=False),
            })
            return

        # ---- STATIC FILES FROM web_gui/ ----
        rel = path.lstrip("/") or "index.html"
        target_file = (GUI_DIR / rel).resolve()
        if not str(target_file).startswith(str(GUI_DIR.resolve())) or not target_file.is_file():
            await _send_json(send, {"error": "Not found"}, 404)
            return

        ctype, _ = mimetypes.guess_type(str(target_file))
        await _send_bytes(send, target_file.read_bytes(), ctype or "application/octet-stream", 200)

    except Exception as exc:
        await _send_json(send, {"error": str(exc)}, 500)
