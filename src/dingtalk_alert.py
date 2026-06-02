import base64
import hashlib
import hmac
import os
import re
import time
import urllib.parse

import requests


DINGTALK_REQUEST_TIMEOUT = 10
DINGTALK_RETRY_COUNT = 1
DINGTALK_RETRY_DELAY_SECONDS = 1


def _read_config():
    local_config = {}
    try:
        from dingtalk_config import (
            DINGTALK_ENABLE,
            DINGTALK_WEBHOOK,
            DINGTALK_SECRET,
            DINGTALK_MIN_INTERVAL,
        )
        local_config = {
            "enable": DINGTALK_ENABLE,
            "webhook": DINGTALK_WEBHOOK,
            "secret": DINGTALK_SECRET,
            "min_interval": DINGTALK_MIN_INTERVAL,
        }
    except ImportError:
        pass

    return {
        "enable": (
            os.getenv("DINGTALK_ENABLE", "").lower() == "true"
            if "DINGTALK_ENABLE" in os.environ
            else bool(local_config.get("enable", False))
        ),
        "webhook": os.getenv("DINGTALK_WEBHOOK", local_config.get("webhook", "")),
        "secret": os.getenv("DINGTALK_SECRET", local_config.get("secret", "")),
        "min_interval": int(
            os.getenv("DINGTALK_MIN_INTERVAL", local_config.get("min_interval", 60))
        ),
    }


LAST_ALERT_TIME = 0


def _signed_webhook(webhook, secret):
    if not secret:
        return webhook

    timestamp = str(round(time.time() * 1000))
    string_to_sign = f"{timestamp}\n{secret}".encode("utf-8")
    secret_bytes = secret.encode("utf-8")
    hmac_code = hmac.new(secret_bytes, string_to_sign, digestmod=hashlib.sha256).digest()
    sign = urllib.parse.quote_plus(base64.b64encode(hmac_code))
    separator = "&" if "?" in webhook else "?"
    return f"{webhook}{separator}timestamp={timestamp}&sign={sign}"


def _sanitize_failure_reason(reason):
    """Remove signed webhook URLs and tokens from persisted/displayed errors."""
    text = str(reason)
    text = re.sub(
        r"https?://[^\s'\"()]+",
        "https://oapi.dingtalk.com/robot/send?[REDACTED]",
        text,
    )
    text = re.sub(r"(access_token=)[^&\s'\"()]+", r"\1[REDACTED]", text)
    text = re.sub(r"(sign=)[^&\s'\"()]+", r"\1[REDACTED]", text)
    return text


def should_send_dingtalk_alert(result):
    report = result.get("expert_report", {})
    fault = result.get("fault", "")
    state = int(report.get("state", 0))

    if fault == "正常":
        return False

    return state >= 2


def _send_text_message(content, bypass_rate_limit=False):
    """Send one DingTalk text message without allowing failures to break service."""
    global LAST_ALERT_TIME

    config = _read_config()
    if not config["enable"]:
        return {"enabled": False, "sent": False, "reason": "dingtalk disabled"}

    if not config["webhook"]:
        return {"enabled": True, "sent": False, "reason": "missing webhook"}

    now = time.time()
    if not bypass_rate_limit and now - LAST_ALERT_TIME < config["min_interval"]:
        return {"enabled": True, "sent": False, "reason": "rate limited"}

    payload = {
        "msgtype": "text",
        "text": {
            "content": content,
        },
    }

    last_reason = ""
    for attempt in range(DINGTALK_RETRY_COUNT + 1):
        try:
            response = requests.post(
                _signed_webhook(config["webhook"], config["secret"]),
                json=payload,
                timeout=DINGTALK_REQUEST_TIMEOUT,
            )
            response.raise_for_status()
            data = response.json()
            if data.get("errcode") != 0:
                last_reason = _sanitize_failure_reason(str(data))
            else:
                LAST_ALERT_TIME = time.time()
                return {
                    "enabled": True,
                    "sent": True,
                    "reason": "ok" if attempt == 0 else "ok after retry",
                    "attempts": attempt + 1,
                }
        except Exception as exc:
            last_reason = _sanitize_failure_reason(exc)
            print(f"钉钉告警推送失败（第{attempt + 1}次）：", last_reason)

        if attempt < DINGTALK_RETRY_COUNT:
            time.sleep(DINGTALK_RETRY_DELAY_SECONDS)

    return {
        "enabled": True,
        "sent": False,
        "reason": last_reason or "dingtalk request failed",
        "attempts": DINGTALK_RETRY_COUNT + 1,
    }


def send_dingtalk_alert(result):
    """Send a confirmed diagnosis alert."""
    report = result.get("expert_report", {})
    content = "\n".join(
        [
            "设备故障告警",
            f"设备类型：{result.get('device_name', '--')}",
            f"故障类型：{result.get('fault', '--')}",
            f"置信度：{float(result.get('confidence', 0)) * 100:.1f}%",
            f"风险等级：{report.get('risk_level', '--')}",
            f"处理等级：{report.get('action_level', '--')}",
            f"趋势分析：{report.get('trend_analysis', '--')}",
            f"处理建议：{report.get('suggestion', '--')}",
            f"时间：{result.get('timestamp', '--')}",
        ]
    )
    return _send_text_message(content, bypass_rate_limit=True)


def send_dingtalk_system_event(event):
    """Send communication, mode-change, or recovery notifications."""
    event_type = event.get("event_type", "")
    device_name = event.get("device_name") or "--"
    timestamp = event.get("timestamp", "--")

    if event_type == "hardware_offline":
        lines = [
            "设备通信告警",
            f"设备类型：{device_name}",
            "状态：设备离线",
            f"最后上传时间：{event.get('last_upload_time', '--')}",
            "已中断时间：超过15秒",
            "建议处理：检查设备供电、WiFi连接及ESP8266上传状态",
            f"时间：{timestamp}",
        ]
    elif event_type == "hardware_recovered":
        lines = [
            "设备通信恢复",
            f"设备类型：{device_name}",
            "状态：设备已重新上线",
            f"离线持续时间：{event.get('offline_duration_text', '--')}",
            f"恢复时间：{timestamp}",
        ]
    elif event_type == "device_mode_changed":
        lines = [
            "监测模式切换通知",
            f"原设备类型：{event.get('previous_device_name', '--')}",
            f"新设备类型：{device_name}",
            "状态：后续诊断将按新设备场景生成建议",
            f"时间：{timestamp}",
        ]
    elif event_type == "severe_recovered":
        lines = [
            "设备故障恢复通知",
            f"设备类型：{device_name}",
            f"原告警状态：{event.get('previous_fault', '--')}",
            "当前状态：连续3次检测正常",
            "建议：恢复运行前仍建议人工检查关键部件",
            f"时间：{timestamp}",
        ]
    else:
        lines = [
            event.get("title", "系统事件通知"),
            f"设备类型：{device_name}",
            f"事件说明：{event.get('reason', '--')}",
            f"时间：{timestamp}",
        ]

    bypass_rate_limit = event_type in {
        "hardware_offline",
        "hardware_recovered",
        "severe_recovered",
    }
    return _send_text_message(
        "\n".join(lines),
        bypass_rate_limit=bypass_rate_limit,
    )
