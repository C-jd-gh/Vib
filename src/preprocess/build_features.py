# preprocess/build_features.py

import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
import joblib

# =========================================================
# 数据路径
# =========================================================
DATA_PATH = r"C:\Users\28128\Desktop\vibration_project\data\hardware_9class_512_clean_drop_flat_severe_candidate.csv"

SAVE_PATH = r"C:\Users\28128\Desktop\vibration_project\data\final_features.csv"

SCALER_PATH = r"C:\Users\28128\Desktop\vibration_project\data\scaler.pkl"

# =========================================================
# 读取数据
# =========================================================
df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("开始构建高级特征...")
print("=" * 60)

print("\n原始数据维度:")
print(df.shape)

# =========================================================
# 删除无用列
# =========================================================
drop_cols = ['batch_note', 'sample_index', 'window_size', 'sampling_rate']

for col in drop_cols:
    if col in df.columns:
        df.drop(columns=[col], inplace=True)

# =========================================================
# 时间排序
# =========================================================
if 'timestamp' in df.columns:

    df['timestamp'] = pd.to_datetime(df['timestamp'])

    df = df.sort_values(by='timestamp')

# =========================================================
# 基础统计特征
# =========================================================

# 峰峰值
df['ptp'] = df['max'] - df['min']

# 方差
df['variance'] = df['sd'] ** 2

# 能量
df['energy'] = df['rms'] ** 2

# 裕度因子
df['crest_margin'] = (
    df['max'] / (df['rms'] + 1e-6)
)

# 脉冲因子
df['impulse_factor'] = (
    df['max'] / (df['mean'] + 1e-6)
)

# 裕度因子
df['clearance_factor'] = (
    df['max'] / ((df['rms'] ** 2) + 1e-6)
)

# 偏峰组合
df['skew_kurt'] = (
    df['skewness'] * df['kurtosis']
)

# =========================================================
# 熵特征
# =========================================================
feature_cols = [
    'max',
    'min',
    'mean',
    'sd',
    'rms',
    'skewness',
    'kurtosis',
    'crest',
    'form'
]

entropy_list = []

for _, row in df.iterrows():

    values = np.abs(row[feature_cols].values.astype(float))

    prob = values / (np.sum(values) + 1e-8)

    ent = -np.sum(prob * np.log(prob + 1e-8))

    entropy_list.append(ent)

df['feature_entropy'] = entropy_list

# =========================================================
# FFT模拟频域特征
# =========================================================

df['freq_energy'] = (
    df['energy'] * df['kurtosis']
)

df['freq_impact'] = (
    df['crest'] * df['skewness']
)

df['freq_ratio'] = (
    df['rms'] / (df['sd'] + 1e-6)
)

df['energy_stability'] = (
    df['energy'] / (df['variance'] + 1e-6)
)

# =========================================================
# 差分特征（重点）
# =========================================================

df['mean_diff'] = df['mean'].diff()

df['rms_diff'] = df['rms'].diff()

df['energy_diff'] = df['energy'].diff()

df['kurt_diff'] = df['kurtosis'].diff()

# =========================================================
# 滑动窗口特征（重点）
# =========================================================

df['mean_roll3'] = (
    df['mean']
    .rolling(3)
    .mean()
)

df['rms_roll5'] = (
    df['rms']
    .rolling(5)
    .mean()
)

df['energy_roll3'] = (
    df['energy']
    .rolling(3)
    .mean()
)

df['kurt_roll5'] = (
    df['kurtosis']
    .rolling(5)
    .mean()
)

# =========================================================
# 滑动标准差
# =========================================================

df['rms_std5'] = (
    df['rms']
    .rolling(5)
    .std()
)

df['energy_std5'] = (
    df['energy']
    .rolling(5)
    .std()
)

# =========================================================
# 指数平滑
# =========================================================

df['rms_ewm'] = (
    df['rms']
    .ewm(span=5)
    .mean()
)

df['energy_ewm'] = (
    df['energy']
    .ewm(span=5)
    .mean()
)

# =========================================================
# 特征交叉（重点）
# =========================================================

df['rms_kurt'] = (
    df['rms']
    * df['kurtosis']
)

df['energy_entropy'] = (
    df['energy']
    * df['feature_entropy']
)

df['crest_sd'] = (
    df['crest']
    / (df['sd'] + 1e-6)
)

df['kurt_energy'] = (
    df['kurtosis']
    * df['energy']
)

# =========================================================
# 比值特征
# =========================================================

df['rms_mean_ratio'] = (
    df['rms']
    / (df['mean'] + 1e-6)
)

df['max_rms_ratio'] = (
    df['max']
    / (df['rms'] + 1e-6)
)

df['energy_mean_ratio'] = (
    df['energy']
    / (df['mean'] + 1e-6)
)

# =========================================================
# 时间间隔特征
# =========================================================

if 'timestamp' in df.columns:

    df['time_gap'] = (
        df['timestamp']
        .diff()
        .dt.total_seconds()
    )

# =========================================================
# 删除NaN
# =========================================================

df = df.dropna()

print("\n特征增强后维度:")
print(df.shape)

# =========================================================
# 归一化
# =========================================================

exclude_cols = [
    'timestamp',
    'label',
    'label_id',
    'session_id'
]

feature_columns = [
    col for col in df.columns
    if col not in exclude_cols
]

scaler = StandardScaler()

df[feature_columns] = scaler.fit_transform(
    df[feature_columns]
)

# =========================================================
# 保存Scaler
# =========================================================

joblib.dump(
    scaler,
    SCALER_PATH
)

# =========================================================
# 保存最终数据
# =========================================================

df.to_csv(
    SAVE_PATH,
    index=False
)

print("\n高级特征构建完成")

print("\n最终数据维度:")
print(df.shape)

print("\n数据保存路径:")
print(SAVE_PATH)

print("\nScaler保存路径:")
print(SCALER_PATH)
