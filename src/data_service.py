import os

import pandas as pd

from config import (
    CLASS_LABELS,
    COLLECTION_DATA_PATH,
    DEFAULT_DEVICE_TYPE,
    DEVICE_TYPES,
    EVENT_LOG_PATH,
    HARDWARE_FEATURE_COLS,
    SAMPLING_RATE,
)
from model_service import MODEL_SEQUENCE_LENGTH, MODEL_TYPE, MODEL_WINDOW_SIZE


def read_collection_data():
    if not os.path.exists(COLLECTION_DATA_PATH):
        return pd.DataFrame()
    try:
        return pd.read_csv(COLLECTION_DATA_PATH)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()

def get_collection_counts():
    df = read_collection_data()
    counts = {label: 0 for label in CLASS_LABELS}
    if not df.empty and "label" in df.columns:
        stored_counts = df["label"].value_counts().to_dict()
        for label, count in stored_counts.items():
            counts[str(label)] = int(count)
    return counts

def get_session_count(label, session_id):
    df = read_collection_data()
    if df.empty or "label" not in df.columns or "session_id" not in df.columns:
        return 0
    mask = (df["label"] == label) & (df["session_id"] == session_id)
    return int(mask.sum())

def append_collection_row(row):
    df_row = pd.DataFrame([row])
    exists = os.path.exists(COLLECTION_DATA_PATH)
    has_csv_header = False
    if exists:
        try:
            has_csv_header = not pd.read_csv(COLLECTION_DATA_PATH, nrows=0).columns.empty
        except pd.errors.EmptyDataError:
            has_csv_header = False
    if has_csv_header:
        with open(COLLECTION_DATA_PATH, "rb") as csv_file:
            csv_file.seek(-1, os.SEEK_END)
            has_trailing_newline = csv_file.read(1) in (b"\n", b"\r")
        if not has_trailing_newline:
            with open(COLLECTION_DATA_PATH, "a", encoding="utf-8", newline="") as csv_file:
                csv_file.write("\n")
    df_row.to_csv(
        COLLECTION_DATA_PATH,
        index=False,
        encoding="utf-8-sig",
        mode="a" if has_csv_header else "w",
        header=not has_csv_header,
    )

def save_event_log(result):
    alert_event = result.get("alert_event", {})
    sequence_progress = result.get("sequence_progress") or {}
    is_pending = bool(result.get("pending"))
    expert_report = result.get("expert_report", {})
    row = {
        "timestamp": result["timestamp"],
        "record_type": "pending" if is_pending else "prediction",
        "batch_id": sequence_progress.get("batch_id", ""),
        "sequence_index": sequence_progress.get("sequence_index", sequence_progress.get("received", "")),
        "sequence_required": sequence_progress.get("required", MODEL_SEQUENCE_LENGTH),
        "pending": is_pending,
        "device_type": result.get("device_type", DEFAULT_DEVICE_TYPE),
        "device_name": result.get("device_name", DEVICE_TYPES[DEFAULT_DEVICE_TYPE]["name"]),
        "fault": result.get("fault", ""),
        "confidence": result.get("confidence", ""),
        "risk_level": expert_report.get("risk_level", "" if is_pending else "未知风险"),
        "state_text": expert_report.get("state_text", "等待满10条" if is_pending else ""),
        "action_level": expert_report.get("action_level", "等待满10条" if is_pending else ""),
        "window_size": MODEL_WINDOW_SIZE,
        "sampling_rate": SAMPLING_RATE,
        "model_type": MODEL_TYPE,
        "event_type": alert_event.get("event_type", "none"),
        "alert_triggered": alert_event.get("triggered", False),
        "llm_called": alert_event.get("llm_called", False),
        "dingtalk_sent": alert_event.get("dingtalk_sent", False),
        "alert_reason": alert_event.get("reason", ""),
        "trend_analysis": expert_report.get("trend_analysis", ""),
        "report_source": expert_report.get("report_source", ""),
    }

    for key, value in result["features"].items():
        row[key] = value

    df_row = pd.DataFrame([row])
    if os.path.exists(EVENT_LOG_PATH):
        try:
            existing_df = pd.read_csv(EVENT_LOG_PATH, on_bad_lines="skip")
        except pd.errors.EmptyDataError:
            existing_df = pd.DataFrame()
        if existing_df.empty and existing_df.columns.empty:
            df_row.to_csv(EVENT_LOG_PATH, index=False, encoding="utf-8-sig")
            return
        columns = list(dict.fromkeys([*existing_df.columns, *df_row.columns]))
        merged_df = pd.concat(
            [
                existing_df.reindex(columns=columns),
                df_row.reindex(columns=columns),
            ],
            ignore_index=True,
        )
        merged_df.to_csv(EVENT_LOG_PATH, index=False, encoding="utf-8-sig")
        return

    df_row.to_csv(EVENT_LOG_PATH, index=False, encoding="utf-8-sig")

def read_recent_feature_points(limit):
    candidates = [
        ("predict", EVENT_LOG_PATH),
        ("collect", COLLECTION_DATA_PATH),
    ]

    for source, path in candidates:
        if not os.path.exists(path):
            continue

        try:
            df = pd.read_csv(path)
        except Exception:
            continue

        if df.empty:
            continue

        feature_cols = [col for col in HARDWARE_FEATURE_COLS if col in df.columns]
        if not feature_cols:
            continue

        df = df.tail(limit)
        points = []
        for _, row in df.iterrows():
            point = {
                "timestamp": str(row.get("timestamp", "")),
                "label": str(row.get("label", row.get("fault", ""))),
                "device_type": str(row.get("device_type", "")),
                "device_name": str(row.get("device_name", "")),
            }

            for col in feature_cols:
                value = row.get(col)
                if pd.notna(value):
                    try:
                        point[col] = float(value)
                    except (TypeError, ValueError):
                        pass

            if any(col in point for col in HARDWARE_FEATURE_COLS):
                points.append(point)

        return source, points

    return "none", []

