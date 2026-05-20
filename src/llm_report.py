import json
import time

import requests


LAST_LLM_CALL_TIME = 0
LLM_MIN_INTERVAL = 30
LLM_TIMEOUT = 8

try:
    from llm_config import LLM_ENABLE, LLM_API_URL, LLM_API_KEY, LLM_MODEL
except ImportError:
    LLM_ENABLE = False
    LLM_API_URL = ""
    LLM_API_KEY = ""
    LLM_MODEL = ""


def generate_llm_report(fault_name, confidence, features, rule_report):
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
    if now - LAST_LLM_CALL_TIME < LLM_MIN_INTERVAL:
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
                    "你是一名旋转机械智能运维专家。你只能基于用户提供的故障类别、"
                    "置信度、振动特征和规则诊断结果进行分析，不得编造设备型号、"
                    "维修记录或现场信息。输出必须是严格 JSON。"
                ),
            },
            {
                "role": "user",
                "content": build_prompt(fault_name, confidence, features, rule_report),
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


def build_prompt(fault_name, confidence, features, rule_report):
    feature_lines = build_feature_lines(features)
    return f"""
现在系统采集到一组硬件实测振动特征，并由机器学习模型给出初步分类结果。
请基于以下信息生成专业、简洁、可执行的诊断说明。

重要要求：
1. 不要推翻机器学习模型结果。
2. 如果置信度低于 0.65，要提示需要复检。
3. 不要编造未提供的数据。
4. 语言适合电子设计竞赛答辩展示。
5. 输出必须是 JSON，不能包含 Markdown。

机器学习模型结果：
故障类别：{fault_name}
模型置信度：{confidence:.4f}

振动特征：
{feature_lines}

规则专家报告：
故障解释：{rule_report.get("diagnosis")}
特征解释：{rule_report.get("feature_explanation")}
风险等级：{rule_report.get("risk_level")}
处理建议：{rule_report.get("suggestion")}
复核建议：{rule_report.get("review_advice")}

请严格输出如下 JSON 格式：
{{
  "diagnosis": "故障机理解释，说明为什么可能是该类状态",
  "feature_explanation": "结合 max、min、mean、sd、rms、skewness、kurtosis、crest、form 解释当前状态",
  "confidence_explanation": "说明当前置信度代表什么，是否需要复核",
  "suggestion": "给出维护、检修或继续监测建议",
  "review_advice": "给出复检建议"
}}
"""
