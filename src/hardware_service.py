import time
from threading import Thread

import app_state
from alert_service import make_system_event, record_system_event
from config import (
    DEFAULT_DEVICE_TYPE,
    DEVICE_TYPES,
    HARDWARE_DELAY_SECONDS,
    HARDWARE_MONITOR_INTERVAL_SECONDS,
    HARDWARE_ONLINE_SECONDS,
    MODE_CONFIRM_REQUIRED,
)
from utils import format_duration, get_explicit_device_type, normalize_device_type, now_text


def get_selected_device_type():
    with app_state.HARDWARE_LOCK:
        return app_state.CURRENT_DEVICE_TYPE

def get_selected_device_info():
    device_type = get_selected_device_type()
    return device_type, DEVICE_TYPES[device_type]

def set_selected_device_type(device_type):
    normalized_type, device_info = normalize_device_type({"device_type": device_type})
    with app_state.HARDWARE_LOCK:
        previous_type = app_state.CURRENT_DEVICE_TYPE
        if previous_type == normalized_type:
            return previous_type, normalized_type, device_info, False
        app_state.CURRENT_DEVICE_TYPE = normalized_type
        app_state.LAST_HARDWARE_UPLOAD["device_type"] = normalized_type
        app_state.LAST_HARDWARE_UPLOAD["device_name"] = device_info["name"]
        app_state.DEVICE_MODE_STATE["confirmed_type"] = normalized_type
        app_state.DEVICE_MODE_STATE["candidate_type"] = None
        app_state.DEVICE_MODE_STATE["candidate_count"] = 0

    return previous_type, normalized_type, device_info, True

def update_hardware_upload(source, data=None, monitor_enabled=False):
    now_ts = time.time()
    first_connected = False
    recovered_from_offline = False
    recovery_duration = 0.0
    display_device_type = None
    with app_state.HARDWARE_LOCK:
        first_connected = app_state.LAST_HARDWARE_UPLOAD["last_seen"] is None
        recovered_from_offline = bool(app_state.LAST_HARDWARE_UPLOAD["offline_notified"])
        if app_state.LAST_HARDWARE_UPLOAD["offline_started_at"] is not None:
            recovery_duration = now_ts - float(app_state.LAST_HARDWARE_UPLOAD["offline_started_at"])
        display_device_type = app_state.CURRENT_DEVICE_TYPE
        app_state.LAST_HARDWARE_UPLOAD.update(
            {
                "timestamp": now_text(),
                "last_seen": now_ts,
                "source": source,
                "device_type": display_device_type,
                "device_name": DEVICE_TYPES.get(display_device_type, {}).get("name"),
            }
        )
        if monitor_enabled:
            app_state.LAST_HARDWARE_UPLOAD["monitor_enabled"] = True
            app_state.LAST_HARDWARE_UPLOAD["monitor_source"] = source
            app_state.LAST_HARDWARE_UPLOAD["monitor_disabled_reason"] = None
        if recovered_from_offline:
            app_state.LAST_HARDWARE_UPLOAD["offline_notified"] = False
            app_state.LAST_HARDWARE_UPLOAD["offline_started_at"] = None

    if first_connected:
        record_system_event(
            make_system_event(
                "communication",
                "hardware_connected",
                "设备首次接入",
                "已收到硬件首次有效上传，通信链路已建立",
                display_device_type,
            )
        )
    if recovered_from_offline:
        record_system_event(
            make_system_event(
                "communication",
                "hardware_recovered",
                "设备通信恢复",
                "离线设备已重新上传有效数据",
                display_device_type,
                offline_duration_text=format_duration(recovery_duration),
            ),
            notify=True,
        )

def stop_collection_communication_monitoring():
    with app_state.HARDWARE_LOCK:
        if app_state.LAST_HARDWARE_UPLOAD["monitor_source"] == "collect":
            app_state.LAST_HARDWARE_UPLOAD["monitor_enabled"] = False
            app_state.LAST_HARDWARE_UPLOAD["monitor_source"] = None
            app_state.LAST_HARDWARE_UPLOAD["monitor_disabled_reason"] = "collection_stopped"
            app_state.LAST_HARDWARE_UPLOAD["offline_notified"] = False
            app_state.LAST_HARDWARE_UPLOAD["offline_started_at"] = None

def check_hardware_offline_event():
    with app_state.HARDWARE_LOCK:
        last_seen = app_state.LAST_HARDWARE_UPLOAD["last_seen"]
        if (
            last_seen is None
            or not app_state.LAST_HARDWARE_UPLOAD["monitor_enabled"]
            or app_state.LAST_HARDWARE_UPLOAD["offline_notified"]
        ):
            return None

        seconds_since = max(0.0, time.time() - float(last_seen))
        if seconds_since <= HARDWARE_DELAY_SECONDS:
            return None

        app_state.LAST_HARDWARE_UPLOAD["offline_notified"] = True
        app_state.LAST_HARDWARE_UPLOAD["offline_started_at"] = float(last_seen)
        device_type = app_state.LAST_HARDWARE_UPLOAD["device_type"]
        last_upload_time = app_state.LAST_HARDWARE_UPLOAD["timestamp"]

    return record_system_event(
        make_system_event(
            "communication",
            "hardware_offline",
            "设备通信告警",
            f"超过{HARDWARE_DELAY_SECONDS}秒未收到有效上传",
            device_type,
            last_upload_time=last_upload_time,
        ),
        notify=True,
    )

def process_device_mode_update(data):
    explicit_device_type = get_explicit_device_type(data)
    if explicit_device_type is None:
        return None

    previous_type = None
    confirmed_type = None
    with app_state.HARDWARE_LOCK:
        current_type = app_state.CURRENT_DEVICE_TYPE
        if app_state.DEVICE_MODE_STATE["confirmed_type"] is None:
            app_state.DEVICE_MODE_STATE["confirmed_type"] = current_type
            app_state.DEVICE_MODE_STATE["candidate_type"] = None
            app_state.DEVICE_MODE_STATE["candidate_count"] = 0

        if current_type == explicit_device_type:
            app_state.DEVICE_MODE_STATE["confirmed_type"] = explicit_device_type
            app_state.DEVICE_MODE_STATE["candidate_type"] = None
            app_state.DEVICE_MODE_STATE["candidate_count"] = 0
            return None

        if app_state.DEVICE_MODE_STATE["candidate_type"] == explicit_device_type:
            app_state.DEVICE_MODE_STATE["candidate_count"] += 1
        else:
            app_state.DEVICE_MODE_STATE["candidate_type"] = explicit_device_type
            app_state.DEVICE_MODE_STATE["candidate_count"] = 1

        if app_state.DEVICE_MODE_STATE["candidate_count"] < MODE_CONFIRM_REQUIRED:
            return None

        previous_type = current_type
        confirmed_type = explicit_device_type
        app_state.CURRENT_DEVICE_TYPE = confirmed_type
        app_state.LAST_HARDWARE_UPLOAD["device_type"] = confirmed_type
        app_state.LAST_HARDWARE_UPLOAD["device_name"] = DEVICE_TYPES[confirmed_type]["name"]
        app_state.DEVICE_MODE_STATE["confirmed_type"] = confirmed_type
        app_state.DEVICE_MODE_STATE["candidate_type"] = None
        app_state.DEVICE_MODE_STATE["candidate_count"] = 0

    return record_system_event(
        make_system_event(
            "mode",
            "device_mode_changed",
            "监测模式切换",
            f"设备类型由{DEVICE_TYPES[previous_type]['name']}切换为{DEVICE_TYPES[confirmed_type]['name']}",
            confirmed_type,
            previous_device_type=previous_type,
            previous_device_name=DEVICE_TYPES[previous_type]["name"],
        ),
        notify=True,
    )

def hardware_monitor_loop():
    while True:
        check_hardware_offline_event()
        time.sleep(HARDWARE_MONITOR_INTERVAL_SECONDS)

def ensure_hardware_monitor_started():
    with app_state.MONITOR_START_LOCK:
        if app_state.HARDWARE_MONITOR_THREAD is not None and app_state.HARDWARE_MONITOR_THREAD.is_alive():
            return
        app_state.HARDWARE_MONITOR_THREAD = Thread(target=hardware_monitor_loop, daemon=True)
        app_state.HARDWARE_MONITOR_THREAD.start()

def get_hardware_status():
    with app_state.HARDWARE_LOCK:
        snapshot = dict(app_state.LAST_HARDWARE_UPLOAD)
        selected_device_type = app_state.CURRENT_DEVICE_TYPE
        selected_device_name = DEVICE_TYPES[selected_device_type]["name"]

    if snapshot["last_seen"] is None:
        return {
            "success": True,
            "online_state": "unknown",
            "online_text": "未连接",
            "last_upload_time": None,
            "seconds_since_last_upload": None,
            "source": None,
            "device_type": selected_device_type,
            "device_name": selected_device_name,
        }

    seconds_since = max(0.0, time.time() - float(snapshot["last_seen"]))
    if seconds_since <= HARDWARE_ONLINE_SECONDS:
        online_state = "online"
        online_text = "在线"
    elif (
        snapshot.get("monitor_disabled_reason") == "collection_stopped"
        and snapshot.get("source") == "collect"
    ):
        online_state = "idle"
        online_text = "采集已停止"
    elif seconds_since <= HARDWARE_DELAY_SECONDS:
        online_state = "delayed"
        online_text = "通信延迟"
    else:
        online_state = "offline"
        online_text = "离线"

    return {
        "success": True,
        "online_state": online_state,
        "online_text": online_text,
        "last_upload_time": snapshot["timestamp"],
        "seconds_since_last_upload": round(seconds_since, 1),
        "source": snapshot["source"],
        "device_type": snapshot["device_type"] or selected_device_type,
        "device_name": snapshot["device_name"] or selected_device_name,
    }

