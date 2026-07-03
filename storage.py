"""SQLite-backed scan history. Stores images on disk, metrics as JSON in DB."""

import json
import sqlite3
from datetime import datetime, date
from pathlib import Path

DB_PATH  = Path("data/scans.db")
IMG_DIR  = Path("data/images")


def init():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS scans (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp    TEXT    NOT NULL,
            hour         INTEGER NOT NULL,
            day_offset   INTEGER NOT NULL,
            front_path   TEXT,
            left_path    TEXT,
            right_path   TEXT,
            metrics_json TEXT
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_day_hour ON scans(day_offset, hour)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON scans(timestamp)")
    conn.commit()
    conn.close()


def _day_offset(d: date) -> int:
    return (d - date(1970, 1, 1)).days


def save_scan(timestamp_iso, front_bytes, left_bytes, right_bytes, metrics):
    dt   = datetime.fromisoformat(timestamp_iso)
    hour = dt.hour
    dayo = _day_offset(dt.date())

    base        = dt.strftime("%Y%m%d_%H%M%S")
    front_path  = IMG_DIR / f"{base}_front.jpg"
    left_path   = IMG_DIR / f"{base}_left.jpg"
    right_path  = IMG_DIR / f"{base}_right.jpg"

    front_path.write_bytes(front_bytes)
    left_path.write_bytes(left_bytes)
    right_path.write_bytes(right_bytes)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.execute("""
        INSERT INTO scans (timestamp, hour, day_offset, front_path, left_path, right_path, metrics_json)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (timestamp_iso, hour, dayo, str(front_path), str(left_path), str(right_path), json.dumps(metrics)))
    scan_id = cur.lastrowid
    conn.commit()
    conn.close()
    return scan_id


def find_comparable_scan(current_hour, current_day):
    """Find prior scan within +/-2h of current_hour, prefer most recent prior day.
    Expands window if nothing found within +/-2h."""
    conn = sqlite3.connect(DB_PATH)
    try:
        for window in (2, 3, 5):
            for days_back in range(1, 31):
                target_day = current_day - days_back
                row = conn.execute("""
                    SELECT id, timestamp, hour, day_offset, front_path, left_path, right_path, metrics_json
                    FROM scans
                    WHERE day_offset = ?
                      AND ABS(hour - ?) <= ?
                    ORDER BY ABS(hour - ?) ASC, timestamp DESC
                    LIMIT 1
                """, (target_day, current_hour, window, current_hour)).fetchone()
                if row:
                    return _row_to_dict(row)
        return None
    finally:
        conn.close()


def get_scan(scan_id):
    conn = sqlite3.connect(DB_PATH)
    try:
        row = conn.execute("""
            SELECT id, timestamp, hour, day_offset, front_path, left_path, right_path, metrics_json
            FROM scans WHERE id = ?
        """, (scan_id,)).fetchone()
        return _row_to_dict(row) if row else None
    finally:
        conn.close()


def recent_scans(limit=8):
    conn = sqlite3.connect(DB_PATH)
    try:
        rows = conn.execute("""
            SELECT id, timestamp, hour, day_offset, front_path, left_path, right_path, metrics_json
            FROM scans ORDER BY timestamp DESC LIMIT ?
        """, (limit,)).fetchall()
        return [_row_to_dict(r) for r in rows]
    finally:
        conn.close()


def _row_to_dict(row):
    return {
        "id":         row[0],
        "timestamp":  row[1],
        "hour":       row[2],
        "day_offset": row[3],
        "front_path": row[4],
        "left_path":  row[5],
        "right_path": row[6],
        "metrics":    json.loads(row[7] or "{}"),
    }