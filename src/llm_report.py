import json
import time

import requests


LAST_LLM_CALL_TIME = 0
LLM_MIN_INTERVAL = 0
LLM_TIMEOUT = 15

try:
    from llm_config import LLM_ENABLE, LLM_API_URL, LLM_API_KEY, LLM_MODEL
except ImportError:
    LLM_ENABLE = False
    LLM_API_URL = ""
    LLM_API_KEY = ""
    LLM_MODEL = ""


def generate_llm_report(
    fault_name,
    confidence,
    features,
    rule_report,
    device_type="motor",
    device_name="电机",
    device_focus="转轴、联轴器、轴承座、紧固件和同心度",
    history_points=None,
    event_type="",
    alert_reason="",
    force=False,
):
    """Generate an optional LLM-enhanced diagnosis report.

    The local ML result and rule report are always usable. If the LLM is disabled,
    rate-limited, timed out, or returns invalid JSON, this function returns None
    and the caller keeps using the rule report.
    """
    global LAST_LLM_CALL_TIME

    if not LLM_ENABLE:
        print("大模型未启用，使用规则报告兜底")
        return None

    if not LLM_API_URL or not LLM_API_KEY or not LLM_MODEL:
        print("大模型配置不完整，使用规则报告兜底")
        return None

    now = time.time()
    if not force and now - LAST_LLM_CALL_TIME < LLM_MIN_INTERVAL:
        print("大模型调用间隔未到，使用规则报告兜底")
        return None
    LAST_LLM_CALL_TIME = now

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {LLM_API_KEY}",
    }

    payload = {
        "model": LLM_MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是一名多设备振动智能运维专家。你只能基于用户提供的设备类型、故障类别、"
                    "置信度、振动特征和规则诊断结果进行分析，不得编造设备型号、"
                    "维修记录或现场信息。输出必须是严格 JSON。"
                ),
            },
            {
                "role": "user",
                "content": build_prompt(
                    fault_name,
                    confidence,
                    features,
                    rule_report,
                    device_type,
                    device_name,
                    device_focus,
                    history_points,
                    event_type,
                    alert_reason,
                ),
            },
        ],
        "temperature": 0.2,
    }

    try:
        print(f"正在调用大模型：{LLM_MODEL}")
        response = requests.post(
            LLM_API_URL,
            headers=headers,
            json=payload,
            timeout=LLM_TIMEOUT,
        )
        response.raise_for_status()

        data = response.json()
        content = data["choices"][0]["message"]["content"].strip()
        if content.startswith("```json"):
            content = content.replace("```json", "").replace("```", "").strip()
        elif content.startswith("```"):
            content = content.replace("```", "").strip()

        llm_result = json.loads(content)

        return {
            "diagnosis": llm_result.get("diagnosis", rule_report.get("diagnosis", "")),
            "feature_explanation": llm_result.get(
                "feature_explanation", rule_report.get("feature_explanation", "")
            ),
            "trend_analysis": llm_result.get(
                "trend_analysis", rule_report.get("trend_analysis", "")
            ),
            "confidence_explanation": llm_result.get(
                "confidence_explanation", rule_report.get("confidence_explanation", "")
            ),
            "suggestion": llm_result.get("suggestion", rule_report.get("suggestion", "")),
            "review_advice": llm_result.get(
                "review_advice", rule_report.get("review_advice", "")
            ),
            "report_source": "大模型增强诊断",
        }
    except Exception as exc:
        print("大模型调用失败，使用规则报告兜底：", exc)
        return None


def build_feature_lines(features):
    return "\n".join(f"{key} = {value}" for key, value in features.items())


def build_history_lines(history_points):
    if not history_points:
        return "无近期历史数据。"

    lines = []
    for item in history_points[-60:]:
        features = item.get("features", {})
        lines.append(
            "时间={timestamp}, 故障={fault}, 置信度={confidence:.4f}, "
            "RMS={rms}, 峭度={kurtosis}, 峰值因子={crest}".format(
                timestamp=item.get("timestamp", ""),
                fault=item.get("fault", ""),
                confidence=float(item.get("confidence", 0)),
                rms=features.get("rms", "--"),
                kurtosis=features.get("kurtosis", "--"),
                crest=features.get("crest", "--"),
            )
        )
    return "\n".join(lines)


def build_prompt(
    fault_name,
    confidence,
    features,
    rule_report,
    device_type,
    device_name,
    device_focus,
    history_points=None,
    event_type="",
    alert_reason="",
):
    feature_lines = build_feature_lines(features)
    history_lines = build_history_lines(history_points)
    return f"""
现在系统采集到一组硬件实测振动特征，并由机器学习模型给出初步分类结果。
请基于以下信息生成专业、简洁、可执行的诊断说明。

重要要求：
1. 不要推翻机器学习模型结果。
2. 如果置信度低于 0.65，要提示需要复检。
3. 不要编造未提供的数据。
4. 语言适合电子设计竞赛答辩展示。
5. 结合设备类型给出差异化检查建议。
6. 必须结合近期诊断历史说明趋势，不要只复述单次结果。
7. 输出必须是 JSON，不能包含 Markdown。

设备场景：
设备类型编码：{device_type}
设备类型名称：{device_name}
重点检查对象：{device_focus}

事件触发信息：
事件类型：{event_type or "未提供"}
触发原因：{alert_reason or "未提供"}

机器学习模型结果：
故障类别：{fault_name}
模型置信度：{confidence:.4f}

振动特征：
{feature_lines}

近期诊断历史：
{history_lines}

规则专家报告：
故障解释：{rule_report.get("diagnosis")}
特征解释：{rule_report.get("feature_explanation")}
趋势分析：{rule_report.get("trend_analysis")}
风险等级：{rule_report.get("risk_level")}
处理建议：{rule_report.get("suggestion")}
复核建议：{rule_report.get("review_advice")}

请严格输出如下 JSON 格式：
{{
  "diagnosis": "故障机理解释，说明为什么可能是该类状态",
  "feature_explanation": "结合 max、min、mean、sd、rms、skewness、kurtosis、crest、form 解释当前状态",
  "trend_analysis": "结合近期诊断历史说明该异常是偶发、持续、升级还是恢复趋势",
  "confidence_explanation": "说明当前置信度代表什么，是否需要复核",
  "suggestion": "给出维护、检修或继续监测建议",
  "review_advice": "给出复检建议"
}}
"""
