import base64
import hashlib
import hmac
import os
import time
import urllib.parse

import requests


def _read_config():
    try:
        from dingtalk_config import (
            DINGTALK_ENABLE,
            DINGTALK_WEBHOOK,
            DINGTALK_SECRET,
            DINGTALK_MIN_INTERVAL,
        )
    except ImportError:
        DINGTALK_ENABLE = os.getenv("DINGTALK_ENABLE", "false").lower() == "true"
        DINGTALK_WEBHOOK = os.getenv("DINGTALK_WEBHOOK", "")
        DINGTALK_SECRET = os.getenv("DINGTALK_SECRET", "")
        DINGTALK_MIN_INTERVAL = int(os.getenv("DINGTALK_MIN_INTERVAL", "60"))

    return {
        "enable": DINGTALK_ENABLE,
        "webhook": DINGTALK_WEBHOOK,
        "secret": DINGTALK_SECRET,
        "min_interval": DINGTALK_MIN_INTERVAL,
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


def should_send_dingtalk_alert(result):
    report = result.get("expert_report", {})
    fault = result.get("fault", "")
    state = int(report.get("state", 0))

    if fault == "正常":
        return False

    return state >= 2


def send_dingtalk_alert(result):
    """Send DingTalk robot alert. Failures are logged and never break prediction."""
    global LAST_ALERT_TIME

    config = _read_config()
    if not config["enable"]:
        return {"enabled": False, "sent": False, "reason": "dingtalk disabled"}

    if not config["webhook"]:
        return {"enabled": True, "sent": False, "reason": "missing webhook"}

    now = time.time()
    if now - LAST_ALERT_TIME < config["min_interval"]:
        return {"enabled": True, "sent": False, "reason": "rate limited"}

    report = result.get("expert_report", {})
    content = "\n".join(
        [
            "设备故障告警",
            f"故障类型：{result.get('fault', '--')}",
            f"置信度：{float(result.get('confidence', 0)) * 100:.1f}%",
            f"风险等级：{report.get('risk_level', '--')}",
            f"处理等级：{report.get('action_level', '--')}",
            f"处理建议：{report.get('suggestion', '--')}",
            f"时间：{result.get('timestamp', '--')}",
        ]
    )

    payload = {
        "msgtype": "text",
        "text": {
            "content": content,
        },
    }

    try:
        response = requests.post(
            _signed_webhook(config["webhook"], config["secret"]),
            json=payload,
            timeout=5,
        )
        response.raise_for_status()
        data = response.json()
        if data.get("errcode") != 0:
            return {"enabled": True, "sent": False, "reason": str(data)}

        LAST_ALERT_TIME = now
        return {"enabled": True, "sent": True, "reason": "ok"}
    except Exception as exc:
        print("钉钉告警推送失败：", exc)
        return {"enabled": True, "sent": False, "reason": str(exc)}
