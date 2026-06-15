import os
import time

import joblib
import numpy as np
import pandas as pd

import app_state
from alert_service import generate_expert_report
from config import (
    CLASS_LABELS,
    DEFAULT_DEVICE_TYPE,
    HARDWARE_DELAY_SECONDS,
    HARDWARE_FEATURE_COLS,
    MEAN_PATH,
    MODEL_FEATURE_COLS,
    MODEL_PATH,
    SAMPLING_RATE,
    SCALER_PATH,
    STD_PATH,
    WINDOW_SIZE,
)
from utils import make_prediction_batch_id, normalize_device_type, now_text

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = None
    F = None
    FGTANet = None


if torch is not None:
    class ChannelAttention(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.fc1 = nn.Linear(channels, channels // 2)
            self.fc2 = nn.Linear(channels // 2, channels)

        def forward(self, x):
            avg = x.mean(dim=1)
            attn = F.relu(self.fc1(avg))
            attn = torch.sigmoid(self.fc2(attn))
            return x * attn.unsqueeze(1)


    class FGTANet(nn.Module):
        def __init__(self):
            super().__init__()
            self.group_amp = nn.Sequential(nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, 16))
            self.group_energy = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 16))
            self.group_dist = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 16))
            self.group_impact = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 16))
            self.group_extra = nn.Sequential(nn.Linear(7, 32), nn.ReLU(), nn.Linear(32, 16))

            self.fusion = nn.Sequential(nn.Linear(80, 64), nn.ReLU(), nn.Dropout(0.3))
            self.channel_attention = ChannelAttention(64)

            self.bilstm = nn.LSTM(64, 128, 2, batch_first=True, bidirectional=True, dropout=0.3)
            self.norm = nn.LayerNorm(256)
            self.multihead_attention = nn.MultiheadAttention(256, 8, batch_first=True, dropout=0.2)
            self.residual_fc = nn.Linear(256, 256)

            self.classifier = nn.Sequential(
                nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.4),
                nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(64, 9)
            )

        def forward(self, x):
            amp = x[:, :, 0:3]
            energy = x[:, :, 3:5]
            dist = x[:, :, 5:7]
            impact = x[:, :, 7:9]
            extra = x[:, :, 9:16]

            amp_feat = self.group_amp(amp)
            energy_feat = self.group_energy(energy)
            dist_feat = self.group_dist(dist)
            impact_feat = self.group_impact(impact)
            extra_feat = self.group_extra(extra)

            fused = torch.cat([amp_feat, energy_feat, dist_feat, impact_feat, extra_feat], dim=-1)
            fused = self.fusion(fused)
            fused = self.channel_attention(fused)

            lstm_out, _ = self.bilstm(fused)
            lstm_out = self.norm(lstm_out)
            attn_out, _ = self.multihead_attention(lstm_out, lstm_out, lstm_out)
            out = attn_out + self.residual_fc(lstm_out)
            out = torch.mean(out, dim=1)
            return self.classifier(out)


def load_model_package():
    if not os.path.exists(MODEL_PATH):
        print("FGTA-Net 硬件 9 分类模型尚未训练，当前服务可用于采集数据。")
        print("训练完成后模型应保存到：", MODEL_PATH)
        return None

    if MODEL_PATH.lower().endswith(".pkl"):
        package = joblib.load(MODEL_PATH)
        print("警告：当前加载的是兼容传统模型文件，不是最终 FGTA-Net 模型。")
        package["inference_mode"] = "single_window"
    else:
        if torch is None or FGTANet is None:
            print("已找到 FGTA-Net 模型，但当前 Python 环境没有安装 PyTorch，无法加载诊断模型。")
            print("请在当前环境执行：pip install torch torchvision torchaudio")
            return None
        if not os.path.exists(MEAN_PATH) or not os.path.exists(STD_PATH) or not os.path.exists(SCALER_PATH):
            print("Found FGTA-Net model, but data/scaler.pkl, data/mean.npy, or data/std.npy is missing.")
            return None
        try:
            state_dict = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        except TypeError:
            state_dict = torch.load(MODEL_PATH, map_location="cpu")
        inference_model = FGTANet()
        inference_model.load_state_dict(state_dict)
        inference_model.eval()
        package = {
            "model": inference_model,
            "model_type": "FGTA-Net final",
            "inference_mode": "sequence",
            "sequence_length": 10,
            "window_size": WINDOW_SIZE,
            "feature_cols": HARDWARE_FEATURE_COLS,
            "model_feature_cols": MODEL_FEATURE_COLS,
            "feature_scaler": joblib.load(SCALER_PATH),
            "scaler_mean": np.load(MEAN_PATH),
            "scaler_scale": np.load(STD_PATH),
            "classes": CLASS_LABELS,
        }
    print("模型加载成功")
    print("模型路径：", MODEL_PATH)
    print("模型类型：", package.get("model_type", type(package.get("model")).__name__))
    print("模型窗口长度：", package.get("window_size", WINDOW_SIZE))
    print("模型需要的特征：", package.get("feature_cols", HARDWARE_FEATURE_COLS))
    if package.get("inference_mode") == "sequence":
        print("模型需要连续窗口数：", package.get("sequence_length", 5))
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
MODEL_INFERENCE_MODE = (
    model_package.get("inference_mode", "none") if model_package is not None else "none"
)
MODEL_SEQUENCE_LENGTH = (
    int(model_package.get("sequence_length", 1))
    if model_package is not None
    else 1
)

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


PREDICT_SAMPLE_INDEX = 0
PREDICTION_SEQUENCE_KEY = "__shared_prediction_sequence__"

def build_model_feature_row(features):
    row = [0.0] * len(MODEL_FEATURE_COLS)
    row[0] = float(features["max"])
    row[1] = float(features["min"])
    row[2] = float(features["mean"])
    row[3] = float(features["sd"])
    row[4] = float(features["rms"])
    row[5] = float(features["skewness"])
    row[6] = float(features["kurtosis"])
    row[7] = float(features["crest"])
    row[8] = float(features["form"])
    row[9] = row[0] - row[1]
    row[10] = row[3] ** 2
    row[11] = row[4] ** 2
    row[12] = row[0] / (row[4] + 1e-6)
    row[13] = row[0] / (row[2] + 1e-6)
    row[14] = row[0] / ((row[4] ** 2) + 1e-6)
    row[15] = row[5] * row[6]
    return row

def append_prediction_sequence(features, device_type):
    with app_state.SEQUENCE_LOCK:
        state = app_state.PREDICTION_SEQUENCES.setdefault(
            PREDICTION_SEQUENCE_KEY,
            {
                "windows": [],
                "last_seen": None,
                "batch_number": 1,
                "batch_id": make_prediction_batch_id(device_type, 1),
            },
        )
        current_seen = time.time()
        if (
            state["last_seen"] is not None
            and current_seen - state["last_seen"] > HARDWARE_DELAY_SECONDS
        ):
            state["windows"] = []
            state["batch_number"] += 1
            state["batch_id"] = make_prediction_batch_id(device_type, state["batch_number"])
        if not state["windows"]:
            state["batch_id"] = make_prediction_batch_id(device_type, state["batch_number"])
        state["last_seen"] = current_seen
        state["windows"].append(build_model_feature_row(features))
        windows = list(state["windows"])
        sequence_index = len(windows)
        batch_id = state["batch_id"]

    return windows, {
        "received": len(windows),
        "required": MODEL_SEQUENCE_LENGTH,
        "ready": len(windows) >= MODEL_SEQUENCE_LENGTH,
        "batch_id": batch_id,
        "sequence_index": sequence_index,
        "sequence_seconds": round(MODEL_SEQUENCE_LENGTH * WINDOW_SIZE / SAMPLING_RATE, 2),
    }

def finalize_prediction_batch(device_type, batch_id):
    with app_state.SEQUENCE_LOCK:
        state = app_state.PREDICTION_SEQUENCES.get(PREDICTION_SEQUENCE_KEY)
        if not state or state.get("batch_id") != batch_id:
            return
        state["windows"] = []
        state["batch_number"] += 1
        state["batch_id"] = make_prediction_batch_id(device_type, state["batch_number"])
        state["last_seen"] = None

def predict_fgta_sequence(windows):
    sequence = np.asarray(list(windows), dtype=np.float32)
    feature_scaler = model_package.get("feature_scaler")
    model_feature_cols = model_package.get("model_feature_cols", MODEL_FEATURE_COLS)
    if feature_scaler is not None:
        sequence_df = pd.DataFrame(sequence, columns=model_feature_cols)
        sequence = feature_scaler.transform(sequence_df).astype(np.float32)
    scaler_mean = np.asarray(model_package.get("scaler_mean"), dtype=np.float32)
    scaler_scale = np.asarray(model_package.get("scaler_scale"), dtype=np.float32)
    scaler_scale = np.where(np.isclose(scaler_scale, 0.0), 1.0, scaler_scale)
    scaled_sequence = (sequence - scaler_mean) / scaler_scale
    tensor = torch.tensor(scaled_sequence[np.newaxis, :, :], dtype=torch.float32)
    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)[0].cpu().numpy()
    classes = model_package.get("classes", CLASS_LABELS)
    ranked = sorted(
        [
            {"fault": str(label), "probability": float(probability)}
            for label, probability in zip(classes, probabilities)
        ],
        key=lambda item: item["probability"],
        reverse=True,
    )
    return ranked[0]["fault"], float(ranked[0]["probability"]), ranked[:3]

def predict_fault(features, device_type=DEFAULT_DEVICE_TYPE):
    if model is None:
        raise RuntimeError(
            "FGTA-Net model is not loaded. Check models/fgta_net_best_final.pth, data/mean.npy, and data/std.npy."
        )

    device_type, device_info = normalize_device_type({"device_type": device_type})
    sequence_progress = None
    if MODEL_INFERENCE_MODE == "sequence":
        windows, sequence_progress = append_prediction_sequence(features, device_type)
        if not sequence_progress["ready"]:
            return {
                "pending": True,
                "timestamp": now_text(),
                "device_type": device_type,
                "device_name": device_info["name"],
                "features": features,
                "sequence_progress": sequence_progress,
                "model_info": {
                    "model_path": MODEL_PATH,
                    "model_type": MODEL_TYPE,
                    "window_size": MODEL_WINDOW_SIZE,
                    "sampling_rate": SAMPLING_RATE,
                    "feature_cols": FEATURE_COLS,
                    "sequence_length": MODEL_SEQUENCE_LENGTH,
                },
            }
        pred_label, confidence, top3 = predict_fgta_sequence(windows)
    else:
        X = pd.DataFrame([[features[col] for col in FEATURE_COLS]], columns=FEATURE_COLS)
        pred_label = model.predict(X)[0]
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)[0]
            classes = model.classes_
            max_idx = proba.argmax()
            confidence = float(proba[max_idx])
            top3 = sorted(
                [
                    {"fault": str(cls), "probability": float(prob)}
                    for cls, prob in zip(classes, proba)
                ],
                key=lambda x: x["probability"],
                reverse=True,
            )[:3]
        else:
            confidence = 0.0
            top3 = []

    expert_report = generate_expert_report(str(pred_label), confidence, features, device_type)
    result = {
        "pending": False,
        "timestamp": now_text(),
        "device_type": device_type,
        "device_name": device_info["name"],
        "fault": str(pred_label),
        "confidence": round(confidence, 4),
        "top3": top3,
        "features": features,
        "expert_report": expert_report,
        "sequence_progress": sequence_progress,
        "model_info": {
            "model_path": MODEL_PATH,
            "model_type": MODEL_TYPE,
            "window_size": MODEL_WINDOW_SIZE,
            "sampling_rate": SAMPLING_RATE,
            "feature_cols": FEATURE_COLS,
            "sequence_length": MODEL_SEQUENCE_LENGTH,
        },
    }
    if MODEL_INFERENCE_MODE == "sequence" and sequence_progress:
        finalize_prediction_batch(device_type, sequence_progress.get("batch_id"))
    return result

def build_hardware_feedback(result):
    fault_name = result.get("fault", "")
    state = CLASS_LABELS.index(fault_name) if fault_name in CLASS_LABELS else -1
    return {
        "state": state
    }

