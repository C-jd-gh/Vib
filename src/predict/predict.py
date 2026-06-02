import os
import warnings
import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings('ignore')

# =====================================================
# 1. 路径配置 (请确保这些文件都存在)
# =====================================================
NEW_DATA_PATH = r"C:\Users\28128\Desktop\vibration_project\data\new_test_data.csv"
MEAN_PATH = r"C:\Users\28128\Desktop\vibration_project\data\mean.npy"
STD_PATH = r"C:\Users\28128\Desktop\vibration_project\data\std.npy"
SCALER_PATH = r"C:\Users\28128\Desktop\vibration_project\data\scaler.pkl"
MODEL_PATH = r"C:\Users\28128\Desktop\vibration_project\models\fgta_net_best_final.pth"

SEQ_LEN = 10
WINDOW_SIZE = 512
SAMPLING_RATE = 100
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_FEATURE_COLS = [
    "max", "min", "mean", "sd", "rms", "skewness", "kurtosis", "crest", "form",
    "ptp", "variance", "energy", "crest_margin", "impulse_factor",
    "clearance_factor", "skew_kurt", "feature_entropy", "freq_energy",
    "freq_impact", "freq_ratio", "energy_stability", "mean_diff", "rms_diff",
    "energy_diff", "kurt_diff", "mean_roll3", "rms_roll5", "energy_roll3",
    "kurt_roll5", "rms_std5", "energy_std5", "rms_ewm", "energy_ewm",
    "rms_kurt", "energy_entropy", "crest_sd", "kurt_energy",
    "rms_mean_ratio", "max_rms_ratio", "energy_mean_ratio", "time_gap",
]


# =====================================================
# 2. FGTA-Net 模型结构定义
# =====================================================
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
        # 基础特征组 (前9个特征)
        self.group_amp = nn.Sequential(nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, 16))
        self.group_energy = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 16))
        self.group_dist = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 16))
        self.group_impact = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 16))

        # ⚠️ 修正的额外特征组：自动适应剩下的所有高级特征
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


# =====================================================
# 3. 数据处理流水线 (与训练集严格一致)
# =====================================================
def build_features(df):
    df = df.copy()

    # 时间排序
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values(by='timestamp')

    # 基础统计特征
    df['ptp'] = df['max'] - df['min']
    df['variance'] = df['sd'] ** 2
    df['energy'] = df['rms'] ** 2
    df['crest_margin'] = df['max'] / (df['rms'] + 1e-6)
    df['impulse_factor'] = df['max'] / (df['mean'] + 1e-6)
    df['clearance_factor'] = df['max'] / ((df['rms'] ** 2) + 1e-6)
    df['skew_kurt'] = df['skewness'] * df['kurtosis']

    # 熵特征
    base_cols = ['max', 'min', 'mean', 'sd', 'rms', 'skewness', 'kurtosis', 'crest', 'form']
    entropy_list = []
    for _, row in df.iterrows():
        values = np.abs(row[base_cols].values.astype(float))
        prob = values / (np.sum(values) + 1e-8)
        ent = -np.sum(prob * np.log(prob + 1e-8))
        entropy_list.append(ent)
    df['feature_entropy'] = entropy_list

    # 频域与比值特征
    df['freq_energy'] = df['energy'] * df['kurtosis']
    df['freq_impact'] = df['crest'] * df['skewness']
    df['freq_ratio'] = df['rms'] / (df['sd'] + 1e-6)
    df['energy_stability'] = df['energy'] / (df['variance'] + 1e-6)

    # 差分与滑动窗口特征
    df['mean_diff'] = df['mean'].diff()
    df['rms_diff'] = df['rms'].diff()
    df['energy_diff'] = df['energy'].diff()
    df['kurt_diff'] = df['kurtosis'].diff()

    df['mean_roll3'] = df['mean'].rolling(3).mean()
    df['rms_roll5'] = df['rms'].rolling(5).mean()
    df['energy_roll3'] = df['energy'].rolling(3).mean()
    df['kurt_roll5'] = df['kurtosis'].rolling(5).mean()

    df['rms_std5'] = df['rms'].rolling(5).std()
    df['energy_std5'] = df['energy'].rolling(5).std()

    df['rms_ewm'] = df['rms'].ewm(span=5).mean()
    df['energy_ewm'] = df['energy'].ewm(span=5).mean()

    # 交叉与比值
    df['rms_kurt'] = df['rms'] * df['kurtosis']
    df['energy_entropy'] = df['energy'] * df['feature_entropy']
    df['crest_sd'] = df['crest'] / (df['sd'] + 1e-6)
    df['kurt_energy'] = df['kurtosis'] * df['energy']
    df['rms_mean_ratio'] = df['rms'] / (df['mean'] + 1e-6)
    df['max_rms_ratio'] = df['max'] / (df['rms'] + 1e-6)
    df['energy_mean_ratio'] = df['energy'] / (df['mean'] + 1e-6)

    # 删除因为差分和滚动产生的 NaN
    df = df.dropna().reset_index(drop=True)
    return df


# =====================================================
# 4. 主预测逻辑
# =====================================================
def predict():
    print("=" * 60)
    print("启动 FGTA-Net 工业级故障诊断程序")
    print("=" * 60)

    # 1. 读取并生成特征
    print("1. 读取并构建高级特征...")
    df_raw = pd.read_csv(NEW_DATA_PATH)
    df_features = build_features(df_raw)

    if len(df_features) < SEQ_LEN:
        raise ValueError(f"数据量不足！生成特征后仅剩 {len(df_features)} 行，模型至少需要 {SEQ_LEN} 行。")

    # 2. 提取特征矩阵
    for col in MODEL_FEATURE_COLS:
        if col not in df_features.columns:
            df_features[col] = 0.0
    feature_scaler = joblib.load(SCALER_PATH)
    X_matrix = feature_scaler.transform(df_features[MODEL_FEATURE_COLS])
    total_features = X_matrix.shape[1]
    print(f"2. 特征提取完毕，特征数量: {total_features}，取最后 {SEQ_LEN} 帧数据...")

    # 获取最后 SEQ_LEN 步的数据用于实时预测
    X_seq = X_matrix[-SEQ_LEN:]

    # 3. 历史标准化 (绝对不能重新 fit)
    print("3. 应用历史标准化参数...")
    mean = np.load(MEAN_PATH)
    std = np.load(STD_PATH)

    # 安全校验：检查特征维度是否与均值文件一致
    if total_features != len(mean):
        raise ValueError(
            f"维度不匹配！新数据特征数为 {total_features}，但历史 mean 参数长度为 {len(mean)}。请检查是否少算或多算了某列特征。")

    X_seq_norm = (X_seq - mean) / std

    # 4. 张量化: (batch_size, seq_len, features) -> (1, 10, 44)
    X_tensor = torch.tensor(X_seq_norm, dtype=torch.float32).unsqueeze(0).to(device)

    # 5. 加载模型与预测
    print("4. 加载 FGTA-Net 进行推理...")
    model = FGTANet().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    with torch.no_grad():
        out = model(X_tensor)
        probs = F.softmax(out, dim=1).cpu().numpy()[0]
        pred_class = np.argmax(probs)
        confidence = probs[pred_class]

    print("\n" + "=" * 60)
    print(f"🚀 预测结果: 判定为 故障类别 【{pred_class}】")
    print(f"📊 模型置信度: {confidence * 100:.2f}%")
    print("=" * 60)

    # 打印各类别概率，方便排查
    print("\n各类别概率分布:")
    for i, p in enumerate(probs):
        print(f"类别 {i}: {p * 100:.2f}%")


if __name__ == "__main__":
    predict()
