from collections import deque
from threading import Lock

from config import ALERT_EVENT_LIMIT, DEFAULT_DEVICE_TYPE


COLLECTION_LOCK = Lock()
ALERT_LOCK = Lock()
HARDWARE_LOCK = Lock()
SYSTEM_EVENT_LOG_LOCK = Lock()
MONITOR_START_LOCK = Lock()
CURRENT_COLLECTION = {
    "enabled": False,
    "label": None,
    "session_id": None,
    "batch_note": "",
    "started_at": None,
}


LATEST_RESULT = None
LATEST_CONFIRMED_RESULT = None
ALERT_STATES = {}
ALERT_EVENT_LOG = deque(maxlen=ALERT_EVENT_LIMIT)
LAST_HARDWARE_UPLOAD = {
    "timestamp": None,
    "last_seen": None,
    "source": None,
    "device_type": None,
    "device_name": None,
    "monitor_enabled": False,
    "monitor_source": None,
    "monitor_disabled_reason": None,
    "offline_notified": False,
    "offline_started_at": None,
}
DEVICE_MODE_STATE = {
    "confirmed_type": None,
    "candidate_type": None,
    "candidate_count": 0,
}
CURRENT_DEVICE_TYPE = DEFAULT_DEVICE_TYPE
HARDWARE_MONITOR_THREAD = None
SEQUENCE_LOCK = Lock()
PREDICTION_SEQUENCES = {}

