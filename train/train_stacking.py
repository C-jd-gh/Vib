import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import warnings

warnings.filterwarnings('ignore')

# =====================================================
# 路径配置
# =====================================================
X_PATH = r"C:\Users\28128\Desktop\vibration_project\data\sequence_X.npy"
Y_PATH = r"C:\Users\28128\Desktop\vibration_project\data\sequence_y.npy"
MODEL_SAVE_PATH = r"C:\Users\28128\Desktop\vibration_project\models\fgta_net_best_final.pth"
RESULT_SAVE_PATH = r"C:\Users\28128\Desktop\vibration_project\models\fgta_net_best_final_result.txt"
CONFUSION_MATRIX_PATH = r"C:\Users\28128\Desktop\vibration_project\models\fgta_net_best_final_confusion_matrix.png"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")

# =====================================================
# 加载数据
# =====================================================
X = np.load(X_PATH)
y = np.load(Y_PATH)
print("=" * 70)
print("FGTA-Net 终极版 (目标 92% + 强泛化)")
print("=" * 70)
print(f"原始数据: {X.shape}, {y.shape}")

# =====================================================
# 划分数据集
# =====================================================
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.1, random_state=42, stratify=y_temp
)
print(f"训练: {X_train.shape}, 验证: {X_val.shape}, 测试: {X_test.shape}")

# =====================================================
# 标准化
# =====================================================
def normalize(train, val, test):
    flat = train.reshape(-1, train.shape[-1])
    mean, std = flat.mean(0), flat.std(0) + 1e-8
    return (train - mean) / std, (val - mean) / std, (test - mean) / std, mean, std

# 修改这一行，接收返回的 mean 和 std
X_train, X_val, X_test, mean, std = normalize(X_train, X_val, X_test)
np.save(r"C:\Users\28128\Desktop\vibration_project\data\mean.npy", mean)
np.save(r"C:\Users\28128\Desktop\vibration_project\data\std.npy", std)
print(f"标准化参数已保存")

# =====================================================
# 保存标准化参数（添加这3行）
# =====================================================
np.save(r"C:\Users\28128\Desktop\vibration_project\data\mean.npy", mean)
np.save(r"C:\Users\28128\Desktop\vibration_project\data\std.npy", std)
print(f"标准化参数已保存，mean范围: [{mean.min():.3f}, {mean.max():.3f}]")


# =====================================================
# 数据增强 (极温和，避免破坏模式)
# =====================================================
class MinimalAugmenter:
    def __init__(self, noise_std=0.01):
        self.noise_std = noise_std

    def __call__(self, x):
        # 仅 30% 概率添加极微小噪声
        if np.random.rand() < 0.3:
            x = x + np.random.normal(0, self.noise_std, x.shape)
        return x


augmenter = MinimalAugmenter()


# =====================================================
# Dataset
# =====================================================
class FaultDataset(Dataset):
    def __init__(self, X, y, augment=False):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].numpy()
        if self.augment:
            x = augmenter(x)
        return torch.tensor(x, dtype=torch.float32), self.y[idx]


# 类别权重 (轻微调整，保持92%版本的类间关系)
classes = np.unique(y_train)
class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
# 仅微调最差的类别
class_weights[5] *= 1.3  # 类别5稍加强
class_weights[6] *= 1.2  # 类别6稍加强
class_weight_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
print(f"类别权重: {dict(zip(classes, np.round(class_weights, 3)))}")

# Weighted Sampler
sample_weights = class_weights[y_train]
sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

train_dataset = FaultDataset(X_train, y_train, augment=True)
val_dataset = FaultDataset(X_val, y_val, augment=False)
test_dataset = FaultDataset(X_test, y_test, augment=False)

train_loader = DataLoader(train_dataset, batch_size=64, sampler=sampler, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, pin_memory=True)


# =====================================================
# 标签平滑损失 (92%版本使用的，比Focal Loss更稳定)
# =====================================================
class LabelSmoothingLoss(nn.Module):
    def __init__(self, classes=9, smoothing=0.1, weight=None):
        super().__init__()
        self.smoothing = smoothing
        self.weight = weight
        self.cls = classes

    def forward(self, pred, target):
        log_probs = F.log_softmax(pred, dim=-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.cls - 1))
            true_dist.scatter_(1, target.unsqueeze(1), 1 - self.smoothing)
        loss = torch.sum(-true_dist * log_probs, dim=-1)
        if self.weight is not None:
            loss = loss * self.weight[target]
        return loss.mean()


criterion = LabelSmoothingLoss(classes=9, smoothing=0.1, weight=class_weight_tensor)


# =====================================================
# FGTA-Net 92%版本架构 (260k参数)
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


model = FGTANet().to(device)
total_params = sum(p.numel() for p in model.parameters())
print(f"模型参数量: {total_params:,}")

# =====================================================
# 优化器 (更保守的学习率调度)
# =====================================================
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=3e-4)  # 中等正则化
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=12)


# =====================================================
# 训练评估函数
# =====================================================
def evaluate(loader):
    model.eval()
    preds, trues, loss_sum = [], [], 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            loss_sum += loss.item()
            preds.extend(torch.argmax(out, dim=1).cpu().numpy())
            trues.extend(y.cpu().numpy())
    return loss_sum / len(loader), accuracy_score(trues, preds)


best_val_acc = 0
patience = 25
counter = 0
EPOCHS = 120

print("\n开始训练终极版...")
for epoch in range(1, EPOCHS + 1):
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
    train_loss /= len(train_loader)

    val_loss, val_acc = evaluate(val_loader)
    scheduler.step(val_acc)
    lr = optimizer.param_groups[0]['lr']

    print(
        f"Epoch {epoch:3d}/{EPOCHS} | LR {lr:.5f} | Train Loss {train_loss:.4f} | Val Loss {val_loss:.4f} | Val Acc {val_acc:.4f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        counter = 0
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"  ✓ 保存最佳模型 (Val Acc={val_acc:.4f})")
    else:
        counter += 1
        if counter >= patience:
            print(f"\n早停于 epoch {epoch}, 最佳 Val Acc = {best_val_acc:.4f}")
            break

# =====================================================
# 测试评估
# =====================================================
print("\n加载最佳模型并评估测试集...")
model.load_state_dict(torch.load(MODEL_SAVE_PATH))
test_loss, test_acc = evaluate(test_loader)
print(f"\n{'=' * 50}")
print(f"最终测试准确率: {test_acc:.4f} ({test_acc * 100:.2f}%)")
print(f"{'=' * 50}")

model.eval()
all_preds, all_trues = [], []
with torch.no_grad():
    for x, y in test_loader:
        x = x.to(device)
        out = model(x)
        preds = torch.argmax(out, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_trues.extend(y.numpy())

report = classification_report(all_trues, all_preds, digits=4)
print("\n分类报告:\n", report)

cm = confusion_matrix(all_trues, all_preds, labels=list(range(9)))
fig, ax = plt.subplots(figsize=(8.5, 7.2))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(range(9)))
disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
ax.set_title("FGTA-Net Confusion Matrix")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
fig.tight_layout()
fig.savefig(CONFUSION_MATRIX_PATH, dpi=220, bbox_inches="tight")
plt.close(fig)

with open(RESULT_SAVE_PATH, 'w', encoding='utf-8') as f:
    f.write("FGTA-Net 终极版 (目标92% + 强泛化)\n")
    f.write(f"数据形状: {X.shape}\n")
    f.write(f"训练/验证/测试: {X_train.shape}/{X_val.shape}/{X_test.shape}\n")
    f.write(f"模型参数量: {total_params:,}\n")
    f.write(f"最佳验证准确率: {best_val_acc:.4f}\n")
    f.write(f"测试准确率: {test_acc:.4f} ({test_acc * 100:.2f}%)\n\n")
    f.write(f"混淆矩阵图: {CONFUSION_MATRIX_PATH}\n\n")
    f.write(report)

print(f"\n模型保存: {MODEL_SAVE_PATH}")
print(f"结果保存: {RESULT_SAVE_PATH}")
print(f"混淆矩阵图保存: {CONFUSION_MATRIX_PATH}")
