import re
from datetime import datetime

from config import DEFAULT_DEVICE_TYPE, DEVICE_TYPE_ALIASES, DEVICE_TYPES


def slugify_label(label):
    safe = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "_", label)
    return safe.strip("_") or "session"

def now_text():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def now_compact():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def make_prediction_batch_id(device_type, batch_number):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return f"{device_type}-{timestamp}-{batch_number:03d}"

def normalize_device_type(data):
    raw_device_type = ""
    if isinstance(data, dict):
        raw_device_type = data.get("device_type", "")

    key = str(raw_device_type).strip().lower()
    device_type = DEVICE_TYPE_ALIASES.get(key, DEFAULT_DEVICE_TYPE)
    device_info = DEVICE_TYPES[device_type]
    return device_type, device_info

def get_explicit_device_type(data):
    if not isinstance(data, dict) or "device_type" not in data:
        return None
    key = str(data.get("device_type", "")).strip().lower()
    return DEVICE_TYPE_ALIASES.get(key)

def format_duration(seconds):
    seconds = max(0, int(round(float(seconds))))
    if seconds < 60:
        return f"{seconds}秒"
    if seconds < 3600:
        return f"{seconds // 60}分钟"
    return f"{round(seconds / 3600)}小时"

