import os
import time
from collections import Counter, deque

import pandas as pd

import app_state
from config import (
    ALERT_HISTORY_LIMIT,
    ALERT_EVENT_LIMIT,
    CLASS_LABELS,
    DEFAULT_DEVICE_TYPE,
    DEVICE_FAULT_SUGGESTIONS,
    DEVICE_TYPES,
    HARDWARE_FEATURE_COLS,
    MILD_VOTE_REQUIRED,
    MILD_VOTE_WINDOW,
    NORMAL_RESET_REQUIRED,
    SEVERE_CONFIDENCE_THRESHOLD,
    SEVERE_REPEAT_INTERVAL_SECONDS,
    SEVERE_VOTE_REQUIRED,
    SEVERE_VOTE_WINDOW,
    SYSTEM_EVENT_LOG_PATH,
)
from dingtalk_alert import send_dingtalk_alert, send_dingtalk_system_event
from llm_report import generate_llm_report
from utils import normalize_device_type, now_text


def make_system_event(category, event_type, title, reason, device_type=None, **extra):
    device_name = DEVICE_TYPES.get(device_type, {}).get("name", "未指定设备")
    event = {
        "timestamp": now_text(),
        "category": category,
        "event_type": event_type,
        "title": title,
        "device_type": device_type,
        "device_name": device_name,
        "fault": title,
        "confidence": None,
        "reason": reason,
        "dingtalk_sent": False,
        "dingtalk_reason": "not required",
        "llm_called": False,
    }
    event.update(extra)
    return event

def save_system_event_log(event):
    row = {
        "timestamp": event.get("timestamp", ""),
        "category": event.get("category", ""),
        "event_type": event.get("event_type", ""),
        "title": event.get("title", ""),
        "device_type": event.get("device_type", ""),
        "device_name": event.get("device_name", ""),
        "fault": event.get("fault", ""),
        "confidence": event.get("confidence", ""),
        "reason": event.get("reason", ""),
        "dingtalk_sent": event.get("dingtalk_sent", False),
        "dingtalk_reason": event.get("dingtalk_reason", ""),
        "llm_called": event.get("llm_called", False),
        "last_upload_time": event.get("last_upload_time", ""),
        "offline_duration_text": event.get("offline_duration_text", ""),
        "previous_device_type": event.get("previous_device_type", ""),
        "previous_device_name": event.get("previous_device_name", ""),
        "previous_fault": event.get("previous_fault", ""),
    }
    df_row = pd.DataFrame([row])
    with app_state.SYSTEM_EVENT_LOG_LOCK:
        exists = os.path.exists(SYSTEM_EVENT_LOG_PATH)
        df_row.to_csv(
            SYSTEM_EVENT_LOG_PATH,
            index=False,
            encoding="utf-8-sig",
            mode="a" if exists else "w",
            header=not exists,
        )

def record_system_event(event, notify=False):
    if notify:
        status = send_dingtalk_system_event(event)
        event["dingtalk_sent"] = bool(status.get("sent"))
        event["dingtalk_reason"] = status.get("reason", "")
    with app_state.ALERT_LOCK:
        app_state.ALERT_EVENT_LOG.appendleft(event)
    save_system_event_log(event)
    return event

def get_fault_level(fault_name):
    if fault_name == "正常":
        return {
            "risk_level": "低风险",
            "state": 0,
            "state_text": "正常",
            "action_level": "继续监测",
            "time_limit": "无需停机，保持常规监测。",
        }

    if "轻微" in fault_name:
        return {
            "risk_level": "低中风险",
            "state": 1,
            "state_text": "预警",
            "action_level": "加强观察",
            "time_limit": "建议继续采集并在 24-72 小时内复查。",
        }

    if "严重" in fault_name:
        return {
            "risk_level": "高风险",
            "state": 2,
            "state_text": "严重故障",
            "action_level": "建议停机检查",
            "time_limit": "建议立即降载或停机检查。",
        }

    return {
        "risk_level": "未知风险",
        "state": 1,
        "state_text": "待复核",
        "action_level": "继续采样",
        "time_limit": "建议继续采集数据复核。",
    }

def create_alert_state():
    return {
        "recent": deque(maxlen=MILD_VOTE_WINDOW),
        "history": deque(maxlen=ALERT_HISTORY_LIMIT),
        "confirmed_mild_fault": None,
        "confirmed_severe_fault": None,
        "normal_count": 0,
        "last_severe_alert_at": 0.0,
    }

def get_alert_state(device_type):
    if device_type not in app_state.ALERT_STATES:
        app_state.ALERT_STATES[device_type] = create_alert_state()
    return app_state.ALERT_STATES[device_type]

def get_fault_state(fault_name):
    return int(get_fault_level(fault_name).get("state", 1))

def count_same_fault(records, fault_name, state=None):
    return sum(
        1
        for item in records
        if item.get("fault") == fault_name
        and (state is None or int(item.get("state", -1)) == state)
    )

def top_fault_count(records, state):
    counter = Counter(
        item.get("fault")
        for item in records
        if int(item.get("state", -1)) == state and item.get("fault")
    )
    if not counter:
        return None, 0
    return counter.most_common(1)[0]

def make_prediction_record(result):
    return {
        "timestamp": result.get("timestamp", now_text()),
        "device_type": result.get("device_type", DEFAULT_DEVICE_TYPE),
        "device_name": result.get("device_name", ""),
        "fault": result.get("fault", ""),
        "confidence": float(result.get("confidence", 0)),
        "state": int(result.get("expert_report", {}).get("state", 1)),
        "risk_level": result.get("expert_report", {}).get("risk_level", ""),
        "features": dict(result.get("features", {})),
    }

def make_alert_event(
    triggered=False,
    event_type="none",
    reason="未达到告警触发条件",
    mild_vote=None,
    severe_vote=None,
    history_count=0,
    category="diagnosis",
    title="",
    record_event=None,
    llm_requested=None,
    previous_fault=None,
):
    if record_event is None:
        record_event = bool(triggered)
    if llm_requested is None:
        llm_requested = bool(triggered) and category == "diagnosis"
    return {
        "triggered": bool(triggered),
        "record_event": bool(record_event),
        "category": category,
        "event_type": event_type,
        "title": title,
        "reason": reason,
        "previous_fault": previous_fault,
        "llm_requested": bool(llm_requested),
        "llm_called": False,
        "dingtalk_sent": False,
        "dingtalk_reason": "not triggered",
        "mild_vote": mild_vote or {},
        "severe_vote": severe_vote or {},
        "history_count": history_count,
    }

def evaluate_alert_event(result):
    record = make_prediction_record(result)
    fault_name = record["fault"]
    state_value = record["state"]
    confidence = record["confidence"]
    now_ts = time.time()

    with app_state.ALERT_LOCK:
        alert_state = get_alert_state(record["device_type"])
        alert_state["recent"].append(record)
        alert_state["history"].append(record)
        recent = list(alert_state["recent"])
        recent3 = recent[-SEVERE_VOTE_WINDOW:]
        history = list(alert_state["history"])

        mild_fault, mild_count = top_fault_count(recent, 1)
        severe_count = count_same_fault(recent3, fault_name, 2) if state_value == 2 else 0
        mild_vote = {
            "window": MILD_VOTE_WINDOW,
            "required": MILD_VOTE_REQUIRED,
            "fault": mild_fault,
            "count": mild_count,
        }
        severe_vote = {
            "window": SEVERE_VOTE_WINDOW,
            "required": SEVERE_VOTE_REQUIRED,
            "fault": fault_name if state_value == 2 else None,
            "count": severe_count,
            "confidence_threshold": SEVERE_CONFIDENCE_THRESHOLD,
        }

        if state_value == 0:
            alert_state["normal_count"] += 1
            if alert_state["normal_count"] >= NORMAL_RESET_REQUIRED:
                previous_mild_fault = alert_state["confirmed_mild_fault"]
                previous_severe_fault = alert_state["confirmed_severe_fault"]
                alert_state["confirmed_mild_fault"] = None
                alert_state["confirmed_severe_fault"] = None
                alert_state["last_severe_alert_at"] = 0.0
                if previous_severe_fault is not None:
                    return (
                        make_alert_event(
                            triggered=True,
                            event_type="severe_recovered",
                            category="recovery",
                            title="严重故障恢复",
                            reason=f"此前告警为{previous_severe_fault}，连续{NORMAL_RESET_REQUIRED}次检测正常",
                            llm_requested=False,
                            previous_fault=previous_severe_fault,
                            mild_vote=mild_vote,
                            severe_vote=severe_vote,
                            history_count=len(history),
                        ),
                        history,
                    )
                if previous_mild_fault is not None:
                    return (
                        make_alert_event(
                            event_type="mild_recovered",
                            category="recovery",
                            title="轻微故障恢复",
                            reason=f"此前预警为{previous_mild_fault}，连续{NORMAL_RESET_REQUIRED}次检测正常",
                            record_event=True,
                            llm_requested=False,
                            previous_fault=previous_mild_fault,
                            mild_vote=mild_vote,
                            severe_vote=severe_vote,
                            history_count=len(history),
                        ),
                        history,
                    )
                return (
                    make_alert_event(
                        event_type="normal_reset",
                        reason=f"连续{NORMAL_RESET_REQUIRED}次正常，已清除历史告警状态",
                        mild_vote=mild_vote,
                        severe_vote=severe_vote,
                        history_count=len(history),
                    ),
                    history,
                )

            return (
                make_alert_event(
                    event_type="normal",
                    reason="当前为正常状态，不触发告警",
                    mild_vote=mild_vote,
                    severe_vote=severe_vote,
                    history_count=len(history),
                ),
                history,
            )

        alert_state["normal_count"] = 0

        if state_value == 2:
            same_severe = alert_state["confirmed_severe_fault"] == fault_name
            severe_type_changed = (
                alert_state["confirmed_severe_fault"] is not None
                and alert_state["confirmed_severe_fault"] != fault_name
            )
            cooldown_remaining = (
                same_severe
                and now_ts - alert_state["last_severe_alert_at"]
                < SEVERE_REPEAT_INTERVAL_SECONDS
            )

            if cooldown_remaining:
                return (
                    make_alert_event(
                        event_type="severe_sustained_suppressed",
                        reason="同类严重故障已告警，5分钟冷却内不重复推送",
                        mild_vote=mild_vote,
                        severe_vote=severe_vote,
                        history_count=len(history),
                    ),
                    history,
                )

            high_confidence = confidence >= SEVERE_CONFIDENCE_THRESHOLD
            severe_vote_confirmed = severe_count >= SEVERE_VOTE_REQUIRED
            should_trigger = high_confidence or severe_vote_confirmed or severe_type_changed

            if not should_trigger:
                return (
                    make_alert_event(
                        event_type="severe_watching",
                        reason=(
                            f"{fault_name}置信度低于{SEVERE_CONFIDENCE_THRESHOLD:.2f}，"
                            f"最近{SEVERE_VOTE_WINDOW}次中{severe_count}次同类严重，继续快速观察"
                        ),
                        mild_vote=mild_vote,
                        severe_vote=severe_vote,
                        history_count=len(history),
                    ),
                    history,
                )

            if severe_type_changed:
                event_type = "severe_type_changed"
                reason = f"严重故障类型由{alert_state['confirmed_severe_fault']}变为{fault_name}"
            elif alert_state["confirmed_mild_fault"] is not None:
                event_type = "severe_upgraded"
                reason = f"故障由{alert_state['confirmed_mild_fault']}升级为{fault_name}"
            elif same_severe:
                event_type = "severe_persistent"
                reason = "同类严重故障超过5分钟仍持续存在"
            elif high_confidence:
                event_type = "severe_confirmed"
                reason = (
                    f"{fault_name}置信度{confidence:.2f}达到"
                    f"{SEVERE_CONFIDENCE_THRESHOLD:.2f}，立即告警"
                )
            else:
                event_type = "severe_confirmed"
                reason = f"最近{SEVERE_VOTE_WINDOW}次中{severe_count}次为{fault_name}"

            alert_state["confirmed_severe_fault"] = fault_name
            alert_state["confirmed_mild_fault"] = None
            alert_state["last_severe_alert_at"] = now_ts
            return (
                make_alert_event(
                    triggered=True,
                    event_type=event_type,
                    reason=reason,
                    mild_vote=mild_vote,
                    severe_vote=severe_vote,
                    history_count=len(history),
                ),
                history,
            )

        if state_value == 1:
            if alert_state["confirmed_severe_fault"] is not None:
                return (
                    make_alert_event(
                        event_type="mild_after_severe_monitoring",
                        reason="严重告警状态尚未连续正常恢复，轻微状态不重复预警",
                        mild_vote=mild_vote,
                        severe_vote=severe_vote,
                        history_count=len(history),
                    ),
                    history,
                )

            mild_count = count_same_fault(recent, fault_name, 1)
            mild_vote.update({"fault": fault_name, "count": mild_count})
            if mild_count < MILD_VOTE_REQUIRED:
                return (
                    make_alert_event(
                        event_type="mild_watching",
                        reason=(
                            f"最近{MILD_VOTE_WINDOW}次中{mild_count}次为{fault_name}，"
                            "未达到轻微预警确认条件"
                        ),
                        mild_vote=mild_vote,
                        severe_vote=severe_vote,
                        history_count=len(history),
                    ),
                    history,
                )

            if alert_state["confirmed_mild_fault"] == fault_name:
                return (
                    make_alert_event(
                        event_type="mild_sustained_suppressed",
                        reason="同类轻微故障已确认，持续存在时不重复推送",
                        mild_vote=mild_vote,
                        severe_vote=severe_vote,
                        history_count=len(history),
                    ),
                    history,
                )

            event_type = (
                "mild_confirmed"
                if alert_state["confirmed_mild_fault"] is None
                else "mild_type_changed"
            )
            previous = alert_state["confirmed_mild_fault"]
            reason = f"最近{MILD_VOTE_WINDOW}次中{mild_count}次为{fault_name}"
            if previous is not None:
                reason = f"轻微故障类型由{previous}变为{fault_name}，{reason}"

            alert_state["confirmed_mild_fault"] = fault_name
            return (
                make_alert_event(
                    triggered=True,
                    event_type=event_type,
                    reason=reason,
                    mild_vote=mild_vote,
                    severe_vote=severe_vote,
                    history_count=len(history),
                ),
                history,
            )

        return (
            make_alert_event(
                event_type="unknown_watching",
                reason="当前状态未知，继续采样复核",
                mild_vote=mild_vote,
                severe_vote=severe_vote,
                history_count=len(history),
            ),
            history,
        )

def build_fault_text(fault_name):
    if fault_name == "正常":
        return (
            "当前振动特征整体处于稳定范围，未发现明显能量增大、偏态失衡或冲击峰值异常。"
        )

    severity = "严重" if "严重" in fault_name else "轻微"
    if "松动" in fault_name:
        return (
            f"系统判断当前为{severity}松动状态。松动通常会导致振动能量、峰值和波形离散程度上升，"
            "需要重点检查固定螺丝、传感器安装和连接结构。"
        )
    if "偏心" in fault_name:
        return (
            f"系统判断当前为{severity}偏心状态。偏心会使旋转系统受力不均，常表现为均值偏移、"
            "RMS 或标准差变化，并可能伴随周期性振动增强。"
        )
    if "摩擦/卡滞" in fault_name:
        return (
            f"系统判断当前为{severity}摩擦或卡滞状态。该类异常通常会造成能量升高、波形畸变，"
            "严重时可能出现转动不顺或局部阻滞。"
        )
    if "冲击异常" in fault_name:
        return (
            f"系统判断当前为{severity}冲击异常。冲击类异常通常会让峭度、峰值因子或极值变化明显，"
            "说明系统可能受到间歇性碰撞或外部扰动。"
        )

    return "当前故障类型暂不明确，建议结合设备工况和连续采样结果进一步复核。"

def append_device_context(text, device_type):
    device_type, device_info = normalize_device_type({"device_type": device_type})
    return (
        f"{text} 当前设备类型为{device_info['name']}，"
        f"现场重点检查{device_info['focus']}。"
    )

def get_fault_family(fault_name):
    for family in ("松动", "偏心", "摩擦/卡滞", "冲击异常"):
        if family in fault_name:
            return family
    return "未知"

def build_suggestion(fault_name, device_type=DEFAULT_DEVICE_TYPE):
    device_type, device_info = normalize_device_type({"device_type": device_type})
    if fault_name == "正常":
        return append_device_context(
            "保持当前 512 点窗口监测频率，继续积累正常样本作为设备健康基准。",
            device_type,
        )

    family = get_fault_family(fault_name)
    family_advice = DEVICE_FAULT_SUGGESTIONS.get(device_type, {}).get(family)
    if not family_advice:
        family_advice = "建议结合现场结构、运行负载和传感器安装状态进行人工复核。"

    if "轻微" in fault_name:
        action = (
            "建议设备保持运行但提高观察频率，等待事件投票确认后再安排检修；"
            "若同类轻微异常连续出现，应尽快做停机前检查。"
        )
    elif "严重" in fault_name:
        action = "建议立即降载或停机检查，完成处理后重新采集 3-5 组数据确认故障是否消除。"
    else:
        action = "建议继续采样复核，并结合现场工况确认异常来源。"

    return (
        f"{action}{family_advice} 当前设备类型为{device_info['name']}，"
        f"现场重点检查{device_info['focus']}。"
    )

def build_feature_explanation(features):
    values = ", ".join(
        f"{name}={features[name]:.4f}" for name in HARDWARE_FEATURE_COLS if name in features
    )
    return (
        f"当前特征值：{values}。max/min 反映窗口内正负峰值；mean 反映整体偏移；"
        "sd 和 rms 反映振动离散程度与能量；skewness 反映波形偏斜；"
        "kurtosis 和 crest 对冲击尖峰更敏感；form 用于描述波形形状变化。"
    )

def build_rule_trend_analysis(fault_name, confidence):
    if fault_name == "正常":
        return (
            "当前单窗口结果为正常。若后续连续多个 512 点窗口保持正常，可认为设备处于稳定运行趋势；"
            "若 RMS、峭度或峰值因子连续抬升，应重新进入观察。"
        )

    if "轻微" in fault_name:
        return (
            "当前为轻微异常，系统不会因为单次结果立即告警，而是结合最近 5 次窗口做 3 次同类投票确认。"
            "若同类轻微异常持续出现，说明异常趋势已形成；若后续恢复正常，则按早期波动处理。"
        )

    if "严重" in fault_name:
        if confidence >= SEVERE_CONFIDENCE_THRESHOLD:
            return (
                "当前为严重异常且置信度达到快速告警阈值，系统会优先按高风险事件处理。"
                "建议结合最近数次窗口查看 RMS、峭度和峰值因子是否同步升高，以判断是否存在持续恶化。"
            )
        return (
            "当前为严重异常但置信度未达到快速告警阈值，系统会使用最近 3 次窗口的 2 次同类投票进行复核，"
            "避免单次噪声导致误报。"
        )

    return "当前趋势信息不足，建议继续采集多个窗口后结合实时趋势曲线复核。"

def build_feature_trend_sentence(history):
    if len(history) < 2:
        return "近期历史数据不足，暂以当前窗口结果作为判断依据。"

    first_features = history[0].get("features", {})
    last_features = history[-1].get("features", {})
    descriptions = []
    for key, label in (("rms", "RMS"), ("kurtosis", "峭度"), ("crest", "峰值因子")):
        try:
            first_value = float(first_features.get(key))
            last_value = float(last_features.get(key))
        except (TypeError, ValueError):
            continue

        diff = last_value - first_value
        if abs(diff) < 1e-9:
            trend = "基本持平"
        elif diff > 0:
            trend = f"上升 {diff:.4f}"
        else:
            trend = f"下降 {abs(diff):.4f}"
        descriptions.append(f"{label}{trend}")

    if not descriptions:
        return "近期历史特征不完整，建议继续采样观察。"
    return "近期特征趋势：" + "，".join(descriptions) + "。"

def build_event_trend_analysis(result, alert_event, history):
    fault_name = result.get("fault", "")
    report = result.get("expert_report", {})
    state_value = int(report.get("state", get_fault_state(fault_name)))
    recent = history[-5:]
    same_count = count_same_fault(recent, fault_name, state_value) if recent else 0
    feature_trend = build_feature_trend_sentence(recent)

    if state_value == 0:
        return (
            f"最近{len(recent)}次窗口中当前结果为正常，系统暂不触发告警。"
            f"{feature_trend}"
        )

    if alert_event.get("triggered"):
        return (
            f"{alert_event.get('reason', '告警事件已触发')}，系统已将本次结果记录为有效告警事件。"
            f"{feature_trend}"
        )

    if state_value == 1:
        return (
            f"最近{len(recent)}次窗口中有{same_count}次为{fault_name}，尚未形成新的告警事件或已处于抑制状态。"
            f"{feature_trend}"
        )

    if state_value == 2:
        return (
            f"当前识别为严重异常，最近{len(recent)}次窗口中有{same_count}次同类结果；"
            f"系统会结合置信度阈值和 2/3 快速投票决定是否触发告警。{feature_trend}"
        )

    return f"当前状态仍需复核。{feature_trend}"

def generate_expert_report(fault_name, confidence, features, device_type=DEFAULT_DEVICE_TYPE):
    device_type, device_info = normalize_device_type({"device_type": device_type})
    risk_info = get_fault_level(fault_name)

    if confidence >= 0.85:
        confidence_text = "模型置信度较高，诊断结果可信度较好。"
    elif confidence >= 0.65:
        confidence_text = "模型置信度中等，建议结合连续多次采样结果复核。"
    else:
        confidence_text = "模型置信度偏低，建议重新采集数据或检查传感器固定状态。"

    if confidence < 0.65:
        review_advice = (
            "建议连续采集 3-5 组数据进行复核，并检查采样窗口、传感器固定和设备工况是否稳定。"
        )
    else:
        review_advice = "建议观察后续 3-5 次诊断结果，若同类异常连续出现，可判定为稳定趋势。"

    return {
        "diagnosis": build_fault_text(fault_name),
        "feature_explanation": build_feature_explanation(features),
        "trend_analysis": build_rule_trend_analysis(fault_name, confidence),
        "confidence_explanation": confidence_text,
        "risk_level": risk_info["risk_level"],
        "state": risk_info["state"],
        "state_text": risk_info["state_text"],
        "action_level": risk_info["action_level"],
        "time_limit": risk_info["time_limit"],
        "suggestion": build_suggestion(fault_name, device_type),
        "review_advice": review_advice,
        "device_type": device_type,
        "device_name": device_info["name"],
        "device_focus": device_info["focus"],
        "report_source": "规则专家诊断兜底",
    }

def build_diagnosis_system_event(result, alert_event):
    event_titles = {
        "mild_confirmed": "轻微故障确认",
        "mild_type_changed": "轻微故障变化",
        "severe_confirmed": "严重故障告警",
        "severe_upgraded": "故障升级告警",
        "severe_type_changed": "严重故障变化",
        "severe_persistent": "严重故障持续",
        "mild_recovered": "轻微故障恢复",
        "severe_recovered": "严重故障恢复",
    }
    return {
        "timestamp": result.get("timestamp", now_text()),
        "category": alert_event.get("category", "diagnosis"),
        "event_type": alert_event.get("event_type", "none"),
        "title": alert_event.get("title") or event_titles.get(
            alert_event.get("event_type"), "诊断事件"
        ),
        "device_type": result.get("device_type", DEFAULT_DEVICE_TYPE),
        "device_name": result.get("device_name", DEVICE_TYPES[DEFAULT_DEVICE_TYPE]["name"]),
        "fault": result.get("fault", ""),
        "confidence": result.get("confidence", 0),
        "reason": alert_event.get("reason", ""),
        "dingtalk_sent": bool(alert_event.get("dingtalk_sent")),
        "dingtalk_reason": alert_event.get("dingtalk_reason", ""),
        "llm_called": bool(alert_event.get("llm_called")),
        "previous_fault": alert_event.get("previous_fault"),
    }

def apply_alert_event_actions(result):
    alert_event, history = evaluate_alert_event(result)
    dingtalk_status = {"enabled": False, "sent": False, "reason": "not triggered"}
    result["expert_report"]["trend_analysis"] = build_event_trend_analysis(
        result, alert_event, history
    )

    if alert_event["triggered"]:
        if alert_event.get("category") == "diagnosis":
            dingtalk_status = send_dingtalk_alert(result)
        else:
            dingtalk_status = send_dingtalk_system_event(
                build_diagnosis_system_event(result, alert_event)
            )
        alert_event["dingtalk_sent"] = bool(dingtalk_status.get("sent"))
        alert_event["dingtalk_reason"] = dingtalk_status.get("reason", "")

        if alert_event.get("llm_requested"):
            llm_report = generate_llm_report(
                fault_name=result["fault"],
                confidence=float(result["confidence"]),
                features=result["features"],
                rule_report=result["expert_report"],
                device_type=result.get("device_type", DEFAULT_DEVICE_TYPE),
                device_name=result.get("device_name", DEVICE_TYPES[DEFAULT_DEVICE_TYPE]["name"]),
                device_focus=result["expert_report"].get("device_focus", ""),
                history_points=history,
                event_type=alert_event["event_type"],
                alert_reason=alert_event["reason"],
                force=True,
            )
            if llm_report is not None:
                result["expert_report"].update(llm_report)
                alert_event["llm_called"] = True

    result["alert_event"] = alert_event
    result["dingtalk_alert"] = dingtalk_status
    append_alert_event(result)
    return result

def append_alert_event(result):
    alert_event = result.get("alert_event", {})
    if not alert_event.get("record_event"):
        return

    record_system_event(build_diagnosis_system_event(result, alert_event))

def get_alert_events():
    with app_state.ALERT_LOCK:
        events = list(app_state.ALERT_EVENT_LOG)
    return {"success": True, "events": events, "limit": ALERT_EVENT_LIMIT}

