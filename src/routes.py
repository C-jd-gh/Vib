import json

from flask import jsonify, render_template, request

import app_state
from alert_service import (
    apply_alert_event_actions,
    get_alert_events,
    make_system_event,
    record_system_event,
)
from config import (
    CLASS_LABELS,
    COLLECTION_DATA_PATH,
    DEFAULT_DEVICE_TYPE,
    DEVICE_TYPE_ALIASES,
    DEVICE_TYPES,
    HARDWARE_DELAY_SECONDS,
    HARDWARE_FEATURE_COLS,
    HARDWARE_ONLINE_SECONDS,
    MODEL_PATH,
    SAMPLING_RATE,
    SYSTEM_EVENT_LOG_PATH,
    TARGET_SAMPLES_PER_CLASS,
    WINDOW_SIZE,
)
from data_service import (
    append_collection_row,
    get_collection_counts,
    get_session_count,
    read_recent_feature_points,
    save_event_log,
)
from hardware_service import (
    ensure_hardware_monitor_started,
    get_hardware_status,
    get_selected_device_info,
    get_selected_device_type,
    process_device_mode_update,
    set_selected_device_type,
    stop_collection_communication_monitoring,
    update_hardware_upload,
)
from model_service import (
    FEATURE_COLS,
    MODEL_INFERENCE_MODE,
    MODEL_SEQUENCE_LENGTH,
    MODEL_TYPE,
    MODEL_WINDOW_SIZE,
    build_hardware_feedback,
    model,
    predict_fault,
    validate_features,
)
from utils import now_compact, now_text, slugify_label


ZERO_SIGNAL_FEATURE_COLS = ("max", "min", "mean", "sd", "rms")
ZERO_SIGNAL_EPS = 1e-9


def is_zero_feature_upload(features):
    return all(
        abs(float(features.get(col, 0.0))) <= ZERO_SIGNAL_EPS
        for col in ZERO_SIGNAL_FEATURE_COLS
    )


def register_routes(app):
    @app.before_request
    def start_hardware_monitor_on_first_request():
        ensure_hardware_monitor_started()

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify(
            {
                "status": "ok",
                "message": "硬件实测 9 分类振动诊断服务运行正常",
                "model_loaded": model is not None,
                "model_path": MODEL_PATH,
                "features": FEATURE_COLS,
                "collection_features": HARDWARE_FEATURE_COLS,
                "classes": CLASS_LABELS,
                "device_types": {
                    key: value["name"] for key, value in DEVICE_TYPES.items()
                },
                "default_device_type": DEFAULT_DEVICE_TYPE,
                "selected_device_type": get_selected_device_type(),
                "window_size": WINDOW_SIZE,
                "sampling_rate": SAMPLING_RATE,
                "model_type": MODEL_TYPE,
                "model_inference_mode": MODEL_INFERENCE_MODE,
                "sequence_length": MODEL_SEQUENCE_LENGTH,
                "sequence_seconds": round(MODEL_SEQUENCE_LENGTH * WINDOW_SIZE / SAMPLING_RATE, 2),
                "collection_data_path": COLLECTION_DATA_PATH,
                "system_event_log_path": SYSTEM_EVENT_LOG_PATH,
                "communication_thresholds": {
                    "online_seconds": HARDWARE_ONLINE_SECONDS,
                    "offline_seconds": HARDWARE_DELAY_SECONDS,
                },
            }
        )


    @app.route("/latest", methods=["GET"])
    def latest():
        if app_state.LATEST_RESULT is None and app_state.LATEST_CONFIRMED_RESULT is None:
            return jsonify({"success": False, "error": "暂无诊断结果"}), 404
        return jsonify(
            {
                "success": True,
                "result": app_state.LATEST_RESULT or app_state.LATEST_CONFIRMED_RESULT,
                "confirmed_result": app_state.LATEST_CONFIRMED_RESULT,
            }
        )


    @app.route("/hardware/status", methods=["GET"])
    def hardware_status():
        return jsonify(get_hardware_status())


    @app.route("/device/type", methods=["GET", "POST"])
    def device_type_config():
        if request.method == "GET":
            device_type, device_info = get_selected_device_info()
            return jsonify(
                {
                    "success": True,
                    "device_type": device_type,
                    "device_name": device_info["name"],
                    "device_focus": device_info["focus"],
                    "device_types": DEVICE_TYPES,
                }
            )

        data = request.get_json() or {}
        raw_device_type = str(data.get("device_type", "")).strip().lower()
        requested_type = DEVICE_TYPE_ALIASES.get(raw_device_type)
        if requested_type is None:
            return jsonify(
                {
                    "success": False,
                    "error": "设备类型无效",
                    "device_types": DEVICE_TYPES,
                }
            ), 400

        previous_type, selected_type, device_info, changed = set_selected_device_type(requested_type)
        if changed:
            record_system_event(
                make_system_event(
                    "mode",
                    "device_mode_changed",
                    "监测模式切换",
                    f"界面手动将设备类型由{DEVICE_TYPES[previous_type]['name']}切换为{device_info['name']}",
                    selected_type,
                    previous_device_type=previous_type,
                    previous_device_name=DEVICE_TYPES[previous_type]["name"],
                ),
                notify=True,
            )

        return jsonify(
            {
                "success": True,
                "device_type": selected_type,
                "device_name": device_info["name"],
                "device_focus": device_info["focus"],
                "changed": changed,
                "sequence_reset": False,
            }
        )


    @app.route("/alert/events", methods=["GET"])
    def alert_events():
        return jsonify(get_alert_events())


    @app.route("/realtime/features", methods=["GET"])
    def realtime_features():
        try:
            limit = int(request.args.get("limit", 60))
        except (TypeError, ValueError):
            limit = 60
        limit = max(1, min(limit, 300))

        source, points = read_recent_feature_points(limit)
        return jsonify(
            {
                "success": True,
                "source": source,
                "points": points,
                "feature_cols": HARDWARE_FEATURE_COLS,
                "limit": limit,
                "window_size": WINDOW_SIZE,
                "sampling_rate": SAMPLING_RATE,
            }
        )


    @app.route("/collect/status", methods=["GET"])
    def collect_status():
        counts = get_collection_counts()
        total = sum(counts.values())
        return jsonify(
            {
                "success": True,
                "current": app_state.CURRENT_COLLECTION,
                "counts": counts,
                "total": total,
                "target_per_class": TARGET_SAMPLES_PER_CLASS,
                "data_path": COLLECTION_DATA_PATH,
                "required_features": HARDWARE_FEATURE_COLS,
                "window_size": WINDOW_SIZE,
                "sampling_rate": SAMPLING_RATE,
            }
        )


    @app.route("/collect/config", methods=["POST"])
    def collect_config():
        data = request.get_json() or {}
        label = data.get("label")
        if label not in CLASS_LABELS:
            return jsonify({"success": False, "error": "label 不在 9 分类列表中", "classes": CLASS_LABELS}), 400

        session_id = data.get("session_id") or f"{slugify_label(label)}_{now_compact()}"
        batch_note = data.get("batch_note", "")

        with app_state.COLLECTION_LOCK:
            app_state.CURRENT_COLLECTION.update(
                {
                    "enabled": bool(data.get("enabled", True)),
                    "label": label,
                    "session_id": session_id,
                    "batch_note": batch_note,
                    "started_at": now_text(),
                }
            )

        return jsonify({"success": True, "current": app_state.CURRENT_COLLECTION})


    @app.route("/collect/stop", methods=["POST"])
    def collect_stop():
        with app_state.COLLECTION_LOCK:
            app_state.CURRENT_COLLECTION["enabled"] = False
        stop_collection_communication_monitoring()
        return jsonify({"success": True, "current": app_state.CURRENT_COLLECTION})


    @app.route("/collect", methods=["POST"])
    def collect():
        data = request.get_json()
        try:
            features = validate_features(data, HARDWARE_FEATURE_COLS)
        except ValueError as exc:
            return jsonify({"success": False, "error": str(exc), "required_features": HARDWARE_FEATURE_COLS}), 400

        with app_state.COLLECTION_LOCK:
            label = app_state.CURRENT_COLLECTION["label"]
            session_id = app_state.CURRENT_COLLECTION["session_id"]
            enabled = app_state.CURRENT_COLLECTION["enabled"]
            batch_note = app_state.CURRENT_COLLECTION["batch_note"]

        update_hardware_upload("collect", data, monitor_enabled=enabled)

        if not enabled or label is None or session_id is None:
            return jsonify({"success": False, "error": "采集未开始，请先在网页选择当前状态"}), 400

        sample_index = get_session_count(label, session_id) + 1
        row = {
            "timestamp": now_text(),
            "label": label,
            "label_id": CLASS_LABELS.index(label),
            "session_id": session_id,
            "sample_index": sample_index,
            "window_size": WINDOW_SIZE,
            "sampling_rate": SAMPLING_RATE,
            "batch_note": batch_note,
        }
        row.update(features)
        append_collection_row(row)

        counts = get_collection_counts()
        return jsonify(
            {
                "success": True,
                "message": "样本已保存",
                "row": row,
                "counts": counts,
                "target_per_class": TARGET_SAMPLES_PER_CLASS,
                "data_path": COLLECTION_DATA_PATH,
            }
        )


    @app.route("/predict", methods=["POST"])
    def predict():
        try:
            data = request.get_json()
            features = validate_features(data, FEATURE_COLS)
            if is_zero_feature_upload(features):
                print(
                    "[hardware-response]",
                    f"ip={request.remote_addr}",
                    "state=-1",
                    "ignored=zero_features",
                )
                return jsonify({"state": -1})
            process_device_mode_update(data)
            device_type = get_selected_device_type()
            update_hardware_upload("predict", data, monitor_enabled=True)
            result = predict_fault(features, device_type)
            if result.get("pending"):
                save_event_log(result)
                app_state.LATEST_RESULT = result
                progress = result.get("sequence_progress", {})
                print(
                    "[hardware-response]",
                    f"ip={request.remote_addr}",
                    "state=-1",
                    f"progress={progress.get('received')}/{progress.get('required')}",
                )
                return jsonify({"state": -1})
            result = apply_alert_event_actions(result)

            save_event_log(result)
            app_state.LATEST_RESULT = result
            app_state.LATEST_CONFIRMED_RESULT = result

            hardware_feedback = build_hardware_feedback(result)
            print(
                "[hardware-response]",
                f"ip={request.remote_addr}",
                f"state={hardware_feedback['state']}",
                f"fault={result.get('fault')}",
            )
            return jsonify(hardware_feedback)
        except ValueError as exc:
            return jsonify({"success": False, "error": str(exc), "required_features": FEATURE_COLS}), 400
        except RuntimeError as exc:
            return jsonify({"success": False, "error": str(exc), "model_path": MODEL_PATH}), 503
        except Exception as exc:
            return jsonify({"success": False, "error": str(exc)}), 500


    @app.route("/", methods=["GET"])
    def index():
        return render_template(
            "collect_index.html",
            labels_json=json.dumps(CLASS_LABELS, ensure_ascii=False),
            target_samples=TARGET_SAMPLES_PER_CLASS,
            total_target=TARGET_SAMPLES_PER_CLASS * len(CLASS_LABELS),
        )


    @app.route("/diagnosis", methods=["GET"])
    def diagnosis_page():
        return render_template("diagnosis_index.html")
