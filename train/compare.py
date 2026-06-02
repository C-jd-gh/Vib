import os
import warnings
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

# =====================================================
# 固定随机种子，确保结果可重复
# =====================================================
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
set_seed(42)

# =====================================================
# 解决依赖冲突
# =====================================================
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
try:
    import dask
    dask.config.set(scheduler='threading')
except:
    pass
warnings.filterwarnings('ignore')

print("所有库导入成功")

# =====================================================
# 路径配置
# =====================================================
X_PATH = r"C:\Users\28128\Desktop\vibration_project\data\sequence_X.npy"
Y_PATH = r"C:\Users\28128\Desktop\vibration_project\data\sequence_y.npy"
MODEL_PTH_PATH = r"C:\Users\28128\Desktop\vibration_project\models\fgta_net_best_final.pth"
COMPARE_RESULT_PATH = r"C:\Users\28128\Desktop\vibration_project\models\model_comparison.txt"
COMPARE_FIGURE_PATH = r"C:\Users\28128\Desktop\vibration_project\models\model_comparison.png"

MEAN_PATH = r"C:\Users\28128\Desktop\vibration_project\data\mean.npy"
STD_PATH = r"C:\Users\28128\Desktop\vibration_project\data\std.npy"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")

# =====================================================
# 加载数据
# =====================================================
X = np.load(X_PATH)
y = np.load(Y_PATH)
print("=" * 70)
print("可靠模型对比 (FGTA-Net vs 其他深度模型 vs 传统模型)")
print("=" * 70)
print(f"原始数据: {X.shape}, {y.shape}")

# =====================================================
# 数据划分
# =====================================================
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.1, random_state=42, stratify=y_temp
)
print(f"训练: {X_train.shape}, 验证: {X_val.shape}, 测试: {X_test.shape}")

# =====================================================
# 标准化 (使用训练时保存的参数，如果存在)
# =====================================================
try:
    mean = np.load(MEAN_PATH)
    std = np.load(STD_PATH)
    print("加载标准化参数成功")
    X_train_norm = (X_train - mean) / std
    X_val_norm = (X_val - mean) / std
    X_test_norm = (X_test - mean) / std
except FileNotFoundError:
    print("未找到标准化参数文件，基于训练集重新计算...")
    flat = X_train.reshape(-1, X_train.shape[-1])
    mean = flat.mean(axis=0)
    std = flat.std(axis=0) + 1e-8
    X_train_norm = (X_train - mean) / std
    X_val_norm = (X_val - mean) / std
    X_test_norm = (X_test - mean) / std
    np.save(MEAN_PATH, mean)
    np.save(STD_PATH, std)
    print(f"标准化参数已保存")
print(f"标准化后数据范围: [{X_train_norm.min():.3f}, {X_train_norm.max():.3f}]")


def plot_label(name):
    if "FGTA-Net" in name:
        return "FGTA-Net"
    if "Simple LSTM" in name:
        return "Simple LSTM"
    if "Simple BiLSTM" in name:
        return "Simple BiLSTM"
    if "Simple GRU" in name:
        return "Simple GRU"
    if "XGBoost" in name:
        return "XGBoost"
    if "KNN" in name:
        return "KNN"
    if "SVM" in name:
        return "SVM"
    if "随机森林" in name:
        return "Random Forest"
    return str(name)


def save_model_comparison_plot(results, save_path):
    labels = [plot_label(name) for name, _ in results]
    scores = [acc * 100 for _, acc in results]
    colors = ["#1d4ed8" if "FGTA-Net" in label else "#64748b" for label in labels]

    fig_height = max(5.2, 0.48 * len(labels) + 1.4)
    fig, ax = plt.subplots(figsize=(10, fig_height))
    bars = ax.barh(labels, scores, color=colors, edgecolor="#263445", linewidth=0.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Test Accuracy (%)")
    ax.set_title("Model Comparison on Test Set")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    for bar, score in zip(bars, scores):
        ax.text(
            min(score + 1.0, 98.5),
            bar.get_y() + bar.get_height() / 2,
            f"{score:.2f}%",
            va="center",
            ha="left",
            fontsize=10,
            color="#0f172a",
        )

    fig.tight_layout()
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

# =====================================================
# Dataset 类
# =====================================================
class FaultDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_dataset = FaultDataset(X_train_norm, y_train)
val_dataset = FaultDataset(X_val_norm, y_val)
test_dataset = FaultDataset(X_test_norm, y_test)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, pin_memory=True)

# =====================================================
# 1. FGTA-Net (您的最佳模型)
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
        out = self.classifier(out)
        return out

fgta_model = FGTANet().to(device)
fgta_model.load_state_dict(torch.load(MODEL_PTH_PATH, map_location=device))
fgta_model.eval()
print("\nFGTA-Net 加载成功")

def evaluate_fgta():
    fgta_model.eval()
    preds = []
    with torch.no_grad():
        for x, _ in test_loader:
            x = x.to(device)
            out = fgta_model(x)
            preds.extend(torch.argmax(out, dim=1).cpu().numpy())
    return accuracy_score(y_test, preds)

fgta_test_acc = evaluate_fgta()
print(f"🏆 FGTA-Net 测试准确率: {fgta_test_acc:.4f} ({fgta_test_acc*100:.2f}%)")

# =====================================================
# 2. 基准深度模型 (无 CNN，避免可疑结果)
# =====================================================
class SimpleLSTM(nn.Module):
    def __init__(self, input_dim=41, hidden_dim=128, num_layers=2, num_classes=9):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=0.3)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(hidden_dim, 64)
        self.fc2 = nn.Linear(64, num_classes)
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = lstm_out[:, -1, :]
        out = F.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.fc2(out)
        return out

class SimpleBiLSTM(nn.Module):
    def __init__(self, input_dim=41, hidden_dim=128, num_layers=2, num_classes=9):
        super().__init__()
        self.bilstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True,
                              bidirectional=True, dropout=0.3)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(hidden_dim * 2, 64)
        self.fc2 = nn.Linear(64, num_classes)
    def forward(self, x):
        lstm_out, _ = self.bilstm(x)
        out = lstm_out[:, -1, :]
        out = F.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.fc2(out)
        return out

class SimpleGRU(nn.Module):
    def __init__(self, input_dim=41, hidden_dim=128, num_layers=2, num_classes=9):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True, dropout=0.3)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(hidden_dim, 64)
        self.fc2 = nn.Linear(64, num_classes)
    def forward(self, x):
        gru_out, _ = self.gru(x)
        out = gru_out[:, -1, :]
        out = F.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.fc2(out)
        return out

def train_model(model, model_name, epochs=50):
    print(f"\n训练 {model_name}...")
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5)
    best_val_acc = 0
    start_time = time.time()
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            train_loss += loss.item()
        # 验证
        model.eval()
        val_preds, val_trues = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                val_preds.extend(torch.argmax(out, dim=1).cpu().numpy())
                val_trues.extend(y.cpu().numpy())
        val_acc = accuracy_score(val_trues, val_preds)
        scheduler.step(val_acc)
        if (epoch + 1) % 10 == 0:
            elapsed = time.time() - start_time
            print(f"  Epoch {epoch+1}/{epochs}, Val Acc: {val_acc:.4f}, Time: {elapsed:.1f}s")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
    # 测试
    model.eval()
    test_preds = []
    with torch.no_grad():
        for x, _ in test_loader:
            x = x.to(device)
            out = model(x)
            test_preds.extend(torch.argmax(out, dim=1).cpu().numpy())
    test_acc = accuracy_score(y_test, test_preds)
    print(f"  ✓ {model_name} - 最佳验证: {best_val_acc:.4f}, 测试: {test_acc:.4f}")
    return test_acc, best_val_acc

baseline_results = {}
lstm_test_acc, _ = train_model(SimpleLSTM(), "Simple LSTM", epochs=30)
baseline_results['Simple LSTM'] = lstm_test_acc
bilstm_test_acc, _ = train_model(SimpleBiLSTM(), "Simple BiLSTM", epochs=30)
baseline_results['Simple BiLSTM'] = bilstm_test_acc
gru_test_acc, _ = train_model(SimpleGRU(), "Simple GRU", epochs=30)
baseline_results['Simple GRU'] = gru_test_acc

# =====================================================
# 3. 传统模型 (展平数据)
# =====================================================
print("\n" + "="*50)
print("训练传统机器学习模型...")
print("="*50)

X_train_flat = X_train_norm.reshape(X_train_norm.shape[0], -1)
X_test_flat = X_test_norm.reshape(X_test_norm.shape[0], -1)

traditional_results = {}

print("\n训练 随机森林...")
rf = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1)
rf.fit(X_train_flat, y_train)
rf_test_acc = accuracy_score(y_test, rf.predict(X_test_flat))
traditional_results['随机森林'] = rf_test_acc
print(f"  随机森林: {rf_test_acc*100:.2f}%")

print("\n训练 XGBoost...")
if XGBClassifier is None:
    print("  跳过 XGBoost：当前环境未安装 xgboost")
else:
    xgb = XGBClassifier(n_estimators=100, max_depth=8, learning_rate=0.1,
                        random_state=42, eval_metric='mlogloss',
                        verbosity=0, n_jobs=-1)
    xgb.fit(X_train_flat, y_train)
    xgb_test_acc = accuracy_score(y_test, xgb.predict(X_test_flat))
    traditional_results['XGBoost'] = xgb_test_acc
    print(f"  XGBoost: {xgb_test_acc*100:.2f}%")

print("\n训练 KNN...")
knn = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
knn.fit(X_train_flat, y_train)
knn_test_acc = accuracy_score(y_test, knn.predict(X_test_flat))
traditional_results['KNN'] = knn_test_acc
print(f"  KNN: {knn_test_acc*100:.2f}%")

print("\n训练 SVM...")
svm = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
svm.fit(X_train_flat, y_train)
svm_test_acc = accuracy_score(y_test, svm.predict(X_test_flat))
traditional_results['SVM'] = svm_test_acc
print(f"  SVM: {svm_test_acc*100:.2f}%")

# =====================================================
# 最终对比结果
# =====================================================
print("\n" + "="*70)
print("可靠模型对比 (测试集准确率)")
print("="*70)
print(f"{'模型':<30} {'测试准确率':<15}")
print("-"*70)

all_results = [('🏆 FGTA-Net (您的模型)', fgta_test_acc)]
for name, acc in baseline_results.items():
    all_results.append((f'深度基准: {name}', acc))
for name, acc in traditional_results.items():
    all_results.append((f'传统: {name}', acc))

all_results.sort(key=lambda x: x[1], reverse=True)
for name, acc in all_results:
    print(f"{name:<30} {acc*100:>14.2f}%")
print("="*70)

with open(COMPARE_RESULT_PATH, 'w', encoding='utf-8') as f:
    f.write("可靠模型对比报告 (无CNN)\n")
    f.write("="*70 + "\n")
    f.write(f"数据形状: {X.shape}\n")
    f.write(f"训练/验证/测试: {X_train.shape}/{X_val.shape}/{X_test.shape}\n\n")
    f.write(f"{'模型':<30} {'测试准确率':<15}\n")
    f.write("-"*70 + "\n")
    for name, acc in all_results:
        f.write(f"{name:<30} {acc*100:>14.2f}%\n")
    f.write("="*70 + "\n")
    f.write(f"\n对比图: {COMPARE_FIGURE_PATH}\n")

save_model_comparison_plot(all_results, COMPARE_FIGURE_PATH)

print(f"\n✅ 对比结果已保存至: {COMPARE_RESULT_PATH}")
print(f"✅ 对比图已保存至: {COMPARE_FIGURE_PATH}")
