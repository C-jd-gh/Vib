import pandas as pd
import numpy as np

# =========================
# 路径
# =========================
DATA_PATH = r"C:\Users\28128\Desktop\vibration_project\data\final_features.csv"

SAVE_X = r"C:\Users\28128\Desktop\vibration_project\data\sequence_X.npy"
SAVE_Y = r"C:\Users\28128\Desktop\vibration_project\data\sequence_y.npy"

SEQ_LEN = 10

# =========================
# 读取数据
# =========================
df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("开始构建时序样本")
print("=" * 60)

# =========================
# 排序（防止乱序）
# =========================
if "session_id" in df.columns:
    df = df.sort_values(["session_id"])
elif "timestamp" in df.columns:
    df = df.sort_values(["timestamp"])

df = df.reset_index(drop=True)

# =========================
# 特征列
# =========================
exclude = [
    "label",
    "label_id",
    "timestamp",
    "session_id",
    "sample_index",
    "window_size",
    "sampling_rate",
]
feature_cols = [c for c in df.columns if c not in exclude]

X_list = []
y_list = []

# =========================
# 按 session 切序列（最关键）
# =========================
group_col = "session_id" if "session_id" in df.columns else None

if group_col:
    groups = df.groupby(group_col)
else:
    groups = [("", df)]

for _, g in groups:

    g = g.reset_index(drop=True)

    for i in range(len(g) - SEQ_LEN + 1):

        seq = g.iloc[i:i+SEQ_LEN]

        X_list.append(seq[feature_cols].values)
        y_list.append(seq["label_id"].values[-1])

X = np.array(X_list)
y = np.array(y_list)

print("\n时序数据构建完成")
print("X shape:", X.shape)
print("y shape:", y.shape)

# =========================
# 保存
# =========================
np.save(SAVE_X, X)
np.save(SAVE_Y, y)

print("\n保存完成")
print(SAVE_X)
print(SAVE_Y)
