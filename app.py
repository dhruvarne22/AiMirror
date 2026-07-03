"""Flask routes for Smart Mirror."""

import base64
import sqlite3
from datetime import date, datetime
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file

import analyzer
import storage
import suggestions

app = Flask(__name__)
storage.init()


def _decode_data_url(data_url):
    """Decode a 'data:image/jpeg;base64,...' payload."""
    if not data_url:
        raise ValueError("empty image data")
    if data_url.startswith("data:"):
        _, b64 = data_url.split(",", 1)
    else:
        b64 = data_url
    return base64.b64decode(b64)


def _time_label(hour):
    if hour < 5:  return "late night"
    if hour < 9:  return "early morning"
    if hour < 12: return "morning"
    if hour < 14: return "midday"
    if hour < 17: return "afternoon"
    if hour < 20: return "evening"
    if hour < 23: return "night"
    return "late night"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/scan", methods=["POST"])
def api_scan():
    payload = request.get_json(silent=True) or {}
    if "front" not in payload:
        return jsonify({"error": "missing front image"}), 400

    try:
        front_bytes = _decode_data_url(payload["front"])
        left_bytes  = _decode_data_url(payload.get("left",  payload["front"]))
        right_bytes = _decode_data_url(payload.get("right", payload["front"]))
    except Exception as e:
        return jsonify({"error": f"could not decode image: {e}"}), 400

    metrics = analyzer.analyze(front_bytes)
    if metrics is None:
        return jsonify({
            "error": "No face detected in the front image. Make sure your face is well-lit and centered, then try again.",
        }), 400

    now = datetime.now()
    timestamp = now.isoformat(timespec="seconds")
    scan_id = storage.save_scan(timestamp, front_bytes, left_bytes, right_bytes, metrics)

    day_offset = (now.date() - date(1970, 1, 1)).days
    prev = storage.find_comparable_scan(now.hour, day_offset)

    delta_hours = None
    if prev:
        try:
            prev_dt = datetime.fromisoformat(prev["timestamp"])
            delta_hours = (now - prev_dt).total_seconds() / 3600
        except Exception:
            pass

    time_ctx = {"hour": now.hour, "label": _time_label(now.hour), "delta_hours": delta_hours}
    sugg = suggestions.generate(metrics, prev["metrics"] if prev else None, time_ctx)

    return jsonify({
        "scan_id":    scan_id,
        "timestamp":  timestamp,
        "time_label": time_ctx["label"],
        "metrics":    metrics,
        "current_image_url": f"/api/image/{scan_id}/front",
        "previous":   {
            "scan_id":   prev["id"],
            "timestamp": prev["timestamp"],
            "metrics":   prev["metrics"],
            "image_url": f"/api/image/{prev['id']}/front",
            "delta_hours": delta_hours,
        } if prev else None,
        **sugg,
    })


@app.route("/api/image/<int:scan_id>/<which>")
def api_image(scan_id, which):
    if which not in ("front", "left", "right"):
        return jsonify({"error": "bad which"}), 400
    conn = sqlite3.connect(storage.DB_PATH)
    try:
        col = f"{which}_path"
        row = conn.execute(f"SELECT {col} FROM scans WHERE id = ?", (scan_id,)).fetchone()
    finally:
        conn.close()
    if not row or not row[0] or not Path(row[0]).exists():
        return jsonify({"error": "not found"}), 404
    return send_file(row[0], mimetype="image/jpeg")


@app.route("/api/history")
def api_history():
    scans = storage.recent_scans(limit=8)
    # Strip large payloads (just send what the UI needs)
    out = []
    for s in scans:
        out.append({
            "scan_id":  s["id"],
            "timestamp": s["timestamp"],
            "hour":     s["hour"],
            "image_url": f"/api/image/{s['id']}/front",
        })
    return jsonify(out)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)