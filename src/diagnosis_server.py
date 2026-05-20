import json
import os
import re
from datetime import datetime
from threading import Lock

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template_string, request
from flask_cors import CORS

from dingtalk_alert import send_dingtalk_alert, should_send_dingtalk_alert
from llm_report import generate_llm_report


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
LOG_DIR = os.path.join(BASE_DIR, "logs")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

WINDOW_SIZE = 512
SAMPLING_RATE = 100
TARGET_SAMPLES_PER_CLASS = 500

HARDWARE_FEATURE_COLS = [
    "max",
    "min",
    "mean",
    "sd",
    "rms",
    "skewness",
    "kurtosis",
    "crest",
    "form",
]

CLASS_LABELS = [
    "正常",
    "松动轻微",
    "松动严重",
    "偏心轻微",
    "偏心严重",
    "摩擦/卡滞轻微",
    "摩擦/卡滞严重",
    "冲击异常轻微",
    "冲击异常严重",
]

MODEL_PATH = os.getenv(
    "VIB_MODEL_PATH",
    os.path.join(MODEL_DIR, "hardware_9class_512_model.pkl"),
)
COLLECTION_DATA_PATH = os.getenv(
    "VIB_COLLECTION_DATA_PATH",
    os.path.join(DATA_DIR, "hardware_9class_512.csv"),
)
EVENT_LOG_PATH = os.path.join(LOG_DIR, "event_log.csv")

COLLECTION_LOCK = Lock()
CURRENT_COLLECTION = {
    "enabled": False,
    "label": None,
    "session_id": None,
    "batch_note": "",
    "started_at": None,
}

app = Flask(__name__)
CORS(app)

LATEST_RESULT = None


def load_model_package():
    if not os.path.exists(MODEL_PATH):
        print("硬件 9 分类模型尚未训练，当前服务可用于采集数据。")
        print("训练完成后模型应保存到：", MODEL_PATH)
        return None

    package = joblib.load(MODEL_PATH)
    print("模型加载成功")
    print("模型路径：", MODEL_PATH)
    print("模型类型：", package.get("model_type", type(package.get("model")).__name__))
    print("模型窗口长度：", package.get("window_size", WINDOW_SIZE))
    print("模型需要的特征：", package.get("feature_cols", HARDWARE_FEATURE_COLS))
    return package


model_package = load_model_package()
model = model_package["model"] if model_package is not None else None
FEATURE_COLS = (
    model_package.get("feature_cols", HARDWARE_FEATURE_COLS)
    if model_package is not None
    else HARDWARE_FEATURE_COLS
)
MODEL_WINDOW_SIZE = (
    model_package.get("window_size", WINDOW_SIZE)
    if model_package is not None
    else WINDOW_SIZE
)
MODEL_TYPE = (
    model_package.get("model_type", "未训练")
    if model_package is not None
    else "未训练"
)


def slugify_label(label):
    safe = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "_", label)
    return safe.strip("_") or "session"


def now_text():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def now_compact():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def validate_features(data, feature_cols=None):
    if data is None:
        raise ValueError("没有收到 JSON 数据")

    feature_cols = feature_cols or FEATURE_COLS
    normalized = dict(data)
    if "sd" not in normalized and "std" in normalized:
        normalized["sd"] = normalized["std"]

    features = {}
    for col in feature_cols:
        if col not in normalized:
            raise ValueError(f"缺少字段：{col}")
        try:
            features[col] = float(normalized[col])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"字段 {col} 必须是数字") from exc

    return features


def read_collection_data():
    if not os.path.exists(COLLECTION_DATA_PATH):
        return pd.DataFrame()
    return pd.read_csv(COLLECTION_DATA_PATH)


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
    df_row.to_csv(
        COLLECTION_DATA_PATH,
        index=False,
        encoding="utf-8-sig",
        mode="a" if exists else "w",
        header=not exists,
    )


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


def build_suggestion(fault_name):
    if fault_name == "正常":
        return "保持当前监测频率，继续积累正常样本作为设备健康基准。"

    if "轻微" in fault_name:
        return "建议继续运行观察，连续采集 3-5 次确认趋势，并检查对应部位是否有早期异常。"

    if "松动" in fault_name:
        return "建议停机检查紧固件、支架和传感器固定状态，重新紧固后再复测。"
    if "偏心" in fault_name:
        return "建议检查转轴、联轴器或安装位置，确认旋转中心是否偏移。"
    if "摩擦/卡滞" in fault_name:
        return "建议检查运动间隙、润滑状态和是否存在刮擦、阻滞或异物。"
    if "冲击异常" in fault_name:
        return "建议检查是否存在碰撞、间歇性冲击源或外部扰动，并确认传感器安装牢固。"

    return "建议重新采集数据，并结合现场工况进行人工复核。"


def build_feature_explanation(features):
    values = ", ".join(
        f"{name}={features[name]:.4f}" for name in HARDWARE_FEATURE_COLS if name in features
    )
    return (
        f"当前特征值：{values}。max/min 反映窗口内正负峰值；mean 反映整体偏移；"
        "sd 和 rms 反映振动离散程度与能量；skewness 反映波形偏斜；"
        "kurtosis 和 crest 对冲击尖峰更敏感；form 用于描述波形形状变化。"
    )


def generate_expert_report(fault_name, confidence, features):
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
        "confidence_explanation": confidence_text,
        "risk_level": risk_info["risk_level"],
        "state": risk_info["state"],
        "state_text": risk_info["state_text"],
        "action_level": risk_info["action_level"],
        "time_limit": risk_info["time_limit"],
        "suggestion": build_suggestion(fault_name),
        "review_advice": review_advice,
        "report_source": "规则专家诊断兜底",
    }


def predict_fault(features):
    if model is None:
        raise RuntimeError(
            "硬件 9 分类模型尚未训练，请先采集数据并运行 src/train_hardware_9class_model.py"
        )

    X = pd.DataFrame([[features[col] for col in FEATURE_COLS]], columns=FEATURE_COLS)
    pred_label = model.predict(X)[0]

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        classes = model.classes_
        max_idx = proba.argmax()
        confidence = float(proba[max_idx])
        top3 = sorted(
            [{"fault": str(cls), "probability": float(prob)} for cls, prob in zip(classes, proba)],
            key=lambda x: x["probability"],
            reverse=True,
        )[:3]
    else:
        confidence = 0.0
        top3 = []

    expert_report = generate_expert_report(str(pred_label), confidence, features)
    llm_report = generate_llm_report(
        fault_name=str(pred_label),
        confidence=confidence,
        features=features,
        rule_report=expert_report,
    )

    if llm_report is not None:
        expert_report.update(llm_report)

    return {
        "timestamp": now_text(),
        "fault": str(pred_label),
        "confidence": round(confidence, 4),
        "top3": top3,
        "features": features,
        "expert_report": expert_report,
        "model_info": {
            "model_path": MODEL_PATH,
            "model_type": MODEL_TYPE,
            "window_size": MODEL_WINDOW_SIZE,
            "sampling_rate": SAMPLING_RATE,
            "feature_cols": FEATURE_COLS,
        },
    }


def save_event_log(result):
    row = {
        "timestamp": result["timestamp"],
        "fault": result["fault"],
        "confidence": result["confidence"],
        "risk_level": result["expert_report"]["risk_level"],
        "state_text": result["expert_report"]["state_text"],
        "action_level": result["expert_report"]["action_level"],
        "window_size": MODEL_WINDOW_SIZE,
        "sampling_rate": SAMPLING_RATE,
        "model_type": MODEL_TYPE,
    }

    for key, value in result["features"].items():
        row[key] = value

    df_row = pd.DataFrame([row])
    exists = os.path.exists(EVENT_LOG_PATH)
    df_row.to_csv(
        EVENT_LOG_PATH,
        index=False,
        encoding="utf-8-sig",
        mode="a" if exists else "w",
        header=not exists,
    )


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
            "window_size": WINDOW_SIZE,
            "sampling_rate": SAMPLING_RATE,
            "model_type": MODEL_TYPE,
            "collection_data_path": COLLECTION_DATA_PATH,
        }
    )


@app.route("/latest", methods=["GET"])
def latest():
    if LATEST_RESULT is None:
        return jsonify({"success": False, "error": "暂无诊断结果"}), 404
    return jsonify({"success": True, "result": LATEST_RESULT})


@app.route("/collect/status", methods=["GET"])
def collect_status():
    counts = get_collection_counts()
    total = sum(counts.values())
    return jsonify(
        {
            "success": True,
            "current": CURRENT_COLLECTION,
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

    with COLLECTION_LOCK:
        CURRENT_COLLECTION.update(
            {
                "enabled": bool(data.get("enabled", True)),
                "label": label,
                "session_id": session_id,
                "batch_note": batch_note,
                "started_at": now_text(),
            }
        )

    return jsonify({"success": True, "current": CURRENT_COLLECTION})


@app.route("/collect/stop", methods=["POST"])
def collect_stop():
    with COLLECTION_LOCK:
        CURRENT_COLLECTION["enabled"] = False
    return jsonify({"success": True, "current": CURRENT_COLLECTION})


@app.route("/collect", methods=["POST"])
def collect():
    data = request.get_json()
    try:
        features = validate_features(data, HARDWARE_FEATURE_COLS)
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc), "required_features": HARDWARE_FEATURE_COLS}), 400

    with COLLECTION_LOCK:
        label = CURRENT_COLLECTION["label"]
        session_id = CURRENT_COLLECTION["session_id"]
        enabled = CURRENT_COLLECTION["enabled"]
        batch_note = CURRENT_COLLECTION["batch_note"]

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
    global LATEST_RESULT

    try:
        features = validate_features(request.get_json(), FEATURE_COLS)
        result = predict_fault(features)

        dingtalk_status = {"enabled": False, "sent": False, "reason": "not triggered"}
        if should_send_dingtalk_alert(result):
            dingtalk_status = send_dingtalk_alert(result)
        result["dingtalk_alert"] = dingtalk_status

        save_event_log(result)
        LATEST_RESULT = result

        return jsonify({"success": True, "result": result})
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc), "required_features": FEATURE_COLS}), 400
    except RuntimeError as exc:
        return jsonify({"success": False, "error": str(exc), "model_path": MODEL_PATH}), 503
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500


HTML_PAGE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>硬件实测 9 分类振动诊断系统</title>
    <style>
        :root {
            --ink: #102033;
            --muted: #64748b;
            --line: #dbe3ee;
            --panel: #ffffff;
            --bg: #f5f7fb;
            --blue: #2563eb;
            --green: #16a34a;
            --yellow: #ca8a04;
            --red: #dc2626;
        }
        * { box-sizing: border-box; }
        body {
            font-family: "Microsoft YaHei", Arial, sans-serif;
            background: var(--bg);
            color: var(--ink);
            margin: 0;
        }
        .header {
            background: #152238;
            color: white;
            padding: 24px 48px;
        }
        .header h1 { margin: 0; font-size: 30px; letter-spacing: 0; }
        .header p { margin: 8px 0 0; color: #cbd5e1; }
        .container {
            display: grid;
            grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
            gap: 24px;
            padding: 24px 48px;
        }
        .card {
            background: var(--panel);
            border-radius: 8px;
            padding: 24px;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
        }
        .card h2 { margin: 0 0 16px; color: var(--ink); font-size: 24px; }
        .hint { color: var(--muted); line-height: 1.7; margin: 0 0 14px; }
        textarea, input {
            width: 100%;
            font-size: 14px;
            padding: 12px;
            border-radius: 8px;
            border: 1px solid #cbd5e1;
            font-family: Consolas, "Microsoft YaHei", monospace;
        }
        textarea { min-height: 210px; resize: vertical; }
        input { font-family: "Microsoft YaHei", Arial, sans-serif; }
        button {
            background: var(--blue);
            color: white;
            border: none;
            border-radius: 8px;
            padding: 11px 16px;
            font-size: 15px;
            cursor: pointer;
            margin: 8px 8px 0 0;
        }
        button:hover { background: #1d4ed8; }
        button.secondary { background: #475569; }
        button.secondary:hover { background: #334155; }
        .label-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 8px;
            margin-bottom: 12px;
        }
        .label-button {
            min-height: 44px;
            margin: 0;
            background: #e2e8f0;
            color: var(--ink);
            border: 1px solid transparent;
        }
        .label-button.active {
            background: #dbeafe;
            border-color: var(--blue);
            color: #1d4ed8;
            font-weight: 700;
        }
        .status { font-size: 32px; font-weight: bold; margin: 12px 0; }
        .normal { color: var(--green); }
        .warning { color: var(--yellow); }
        .fault { color: var(--red); }
        .tag {
            display: inline-block;
            padding: 6px 12px;
            background: #e2e8f0;
            border-radius: 999px;
            margin-right: 8px;
            margin-bottom: 8px;
        }
        .feature-grid, .count-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 12px;
        }
        .feature, .count-item {
            background: #f1f5f9;
            padding: 12px;
            border-radius: 8px;
            min-height: 72px;
        }
        .name { color: var(--muted); font-size: 13px; }
        .value { color: #0f172a; font-size: 20px; font-weight: bold; margin-top: 4px; }
        .progress {
            width: 100%;
            height: 8px;
            background: #dbe3ee;
            border-radius: 999px;
            overflow: hidden;
            margin-top: 8px;
        }
        .bar { height: 100%; background: var(--blue); width: 0%; }
        .report p { line-height: 1.8; color: #334155; }
        .full { grid-column: 1 / 3; }
        @media (max-width: 980px) {
            .container { grid-template-columns: 1fr; padding: 18px; }
            .full { grid-column: auto; }
            .label-grid, .feature-grid, .count-grid { grid-template-columns: 1fr; }
            .header { padding: 20px; }
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>硬件实测 9 分类振动诊断系统</h1>
        <p>100Hz + 512 点窗口 + 9 个时域特征采集 + 云端机器学习诊断 + 规则兜底 + 大模型增强 + 钉钉告警</p>
    </div>

    <div class="container">
        <div class="card">
            <h2>数据采集控制</h2>
            <p class="hint">先选择当前硬件状态，再让硬件 POST 到 <strong>/collect</strong>。后端会自动给样本打上当前标签并保存到 CSV。</p>
            <div class="label-grid" id="labelGrid"></div>
            <input id="batchNote" placeholder="本批备注，例如：松动轻微第1批、重新上电后采集">
            <button onclick="startCollection()">开始/切换采集</button>
            <button class="secondary" onclick="stopCollection()">暂停采集</button>
            <p>
                <span class="tag" id="currentLabel">当前标签：--</span>
                <span class="tag" id="currentSession">批次：--</span>
            </p>
        </div>

        <div class="card">
            <h2>采集进度</h2>
            <p class="hint">目标：每类 {{ target_samples }} 条，总计 {{ total_target }} 条。</p>
            <div class="count-grid" id="countGrid"></div>
        </div>

        <div class="card">
            <h2>手动诊断测试</h2>
            <p class="hint">模型训练完成后，硬件或页面向 <strong>/predict</strong> 发送同样 9 个特征即可得到诊断结果。</p>
            <textarea id="jsonInput">{
  "max": 0.1200,
  "min": -0.1000,
  "mean": 0.0100,
  "sd": 0.0300,
  "rms": 0.0400,
  "skewness": 0.1500,
  "kurtosis": 3.2000,
  "crest": 2.8000,
  "form": 1.4000
}</textarea>
            <button onclick="sendPredict()">开始诊断</button>
            <button class="secondary" onclick="sendCollectSample()">把上面这条保存为采集样本</button>
        </div>

        <div class="card">
            <h2>智能诊断结果</h2>
            <div id="faultName" class="status">等待诊断</div>
            <p>
                <span class="tag" id="confidence">置信度：--</span>
                <span class="tag" id="risk">风险等级：--</span>
            </p>
            <p>
                <span class="tag" id="state">状态：--</span>
                <span class="tag" id="action">处理等级：--</span>
            </p>
            <p><span class="tag" id="dingtalk">钉钉告警：--</span></p>
        </div>

        <div class="card">
            <h2>实时特征值</h2>
            <div class="feature-grid" id="featureGrid"></div>
        </div>

        <div class="card report">
            <h2>专家诊断报告</h2>
            <p><strong>故障解释：</strong><span id="diagnosis">--</span></p>
            <p><strong>特征解释：</strong><span id="featureExplanation">--</span></p>
            <p><strong>置信度说明：</strong><span id="confidenceExplanation">--</span></p>
            <p><strong>维护建议：</strong><span id="suggestion">--</span></p>
            <p><strong>复核建议：</strong><span id="reviewAdvice">--</span></p>
            <p><strong>报告来源：</strong><span id="reportSource">--</span></p>
        </div>

        <div class="card full">
            <h2>Top3 分类概率</h2>
            <div id="top3">--</div>
        </div>
    </div>

<script>
const labels = {{ labels_json | safe }};
const target = {{ target_samples }};
let selectedLabel = labels[0];

function renderLabelButtons() {
    const grid = document.getElementById("labelGrid");
    grid.innerHTML = "";
    labels.forEach(label => {
        const btn = document.createElement("button");
        btn.className = "label-button" + (label === selectedLabel ? " active" : "");
        btn.innerText = label;
        btn.onclick = () => {
            selectedLabel = label;
            renderLabelButtons();
        };
        grid.appendChild(btn);
    });
}

async function refreshStatus() {
    const response = await fetch("/collect/status");
    const res = await response.json();
    if (!res.success) return;

    const current = res.current || {};
    document.getElementById("currentLabel").innerText = "当前标签：" + (current.enabled ? current.label : "--");
    document.getElementById("currentSession").innerText = "批次：" + (current.enabled ? current.session_id : "--");

    const grid = document.getElementById("countGrid");
    grid.innerHTML = "";
    labels.forEach(label => {
        const count = res.counts[label] || 0;
        const percent = Math.min(100, count / target * 100);
        const div = document.createElement("div");
        div.className = "count-item";
        div.innerHTML = `
            <div class="name">${label}</div>
            <div class="value">${count}/${target}</div>
            <div class="progress"><div class="bar" style="width:${percent}%"></div></div>
        `;
        grid.appendChild(div);
    });
}

async function startCollection() {
    const response = await fetch("/collect/config", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
            label: selectedLabel,
            batch_note: document.getElementById("batchNote").value,
            enabled: true
        })
    });
    const res = await response.json();
    if (!res.success) {
        alert("采集配置失败：" + res.error);
        return;
    }
    await refreshStatus();
}

async function stopCollection() {
    await fetch("/collect/stop", {method: "POST"});
    await refreshStatus();
}

function parseInputJson() {
    try {
        return JSON.parse(document.getElementById("jsonInput").value);
    } catch (e) {
        alert("JSON 格式错误，请检查输入。");
        return null;
    }
}

async function sendCollectSample() {
    const data = parseInputJson();
    if (!data) return;
    const response = await fetch("/collect", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(data)
    });
    const res = await response.json();
    if (!res.success) {
        alert("保存失败：" + res.error);
        return;
    }
    await refreshStatus();
}

async function sendPredict() {
    const data = parseInputJson();
    if (!data) return;

    const response = await fetch("/predict", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(data)
    });
    const res = await response.json();

    if (!res.success) {
        alert("诊断失败：" + res.error);
        return;
    }

    renderResult(res.result);
}

function renderResult(result) {
    const report = result.expert_report;
    const faultName = document.getElementById("faultName");
    faultName.innerText = result.fault;
    faultName.className = "status";
    if (report.state === 0) faultName.classList.add("normal");
    else if (report.state === 1) faultName.classList.add("warning");
    else faultName.classList.add("fault");

    document.getElementById("confidence").innerText = "置信度：" + (result.confidence * 100).toFixed(1) + "%";
    document.getElementById("risk").innerText = "风险等级：" + report.risk_level;
    document.getElementById("state").innerText = "状态：" + report.state_text;
    document.getElementById("action").innerText = "处理等级：" + report.action_level;
    document.getElementById("dingtalk").innerText = "钉钉告警：" + (result.dingtalk_alert?.sent ? "已发送" : result.dingtalk_alert?.reason || "未触发");
    document.getElementById("reportSource").innerText = report.report_source;
    document.getElementById("diagnosis").innerText = report.diagnosis;
    document.getElementById("featureExplanation").innerText = report.feature_explanation;
    document.getElementById("confidenceExplanation").innerText = report.confidence_explanation;
    document.getElementById("suggestion").innerText = report.suggestion;
    document.getElementById("reviewAdvice").innerText = report.review_advice;

    const featureGrid = document.getElementById("featureGrid");
    featureGrid.innerHTML = "";
    Object.entries(result.features).forEach(([key, value]) => {
        const div = document.createElement("div");
        div.className = "feature";
        div.innerHTML = `<div class="name">${key}</div><div class="value">${Number(value).toFixed(4)}</div>`;
        featureGrid.appendChild(div);
    });

    const top3Div = document.getElementById("top3");
    top3Div.innerHTML = "";
    result.top3.forEach(item => {
        const p = document.createElement("p");
        p.innerText = item.fault + "：" + (item.probability * 100).toFixed(1) + "%";
        top3Div.appendChild(p);
    });
}

renderLabelButtons();
refreshStatus();
setInterval(refreshStatus, 3000);
</script>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def index():
    return render_template_string(
        HTML_PAGE,
        labels_json=json.dumps(CLASS_LABELS, ensure_ascii=False),
        target_samples=TARGET_SAMPLES_PER_CLASS,
        total_target=TARGET_SAMPLES_PER_CLASS * len(CLASS_LABELS),
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
