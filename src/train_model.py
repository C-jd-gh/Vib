import json
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WINDOW_SIZE = 1024
DATA_PATH = os.path.join(BASE_DIR, "cwru2", f"raw_time_features_{WINDOW_SIZE}.csv")

MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "rf_model_10class.pkl")
LABEL_MAP_PATH = os.path.join(MODEL_DIR, "label_map.json")
CONFUSION_MATRIX_PATH = os.path.join(MODEL_DIR, "confusion_matrix.png")

FEATURE_COLS = ["rms", "skewness", "kurtosis"]
LABEL_COL = "fault"

FAULT_NAME_MAP = {
    "Normal_1": "正常",
    "Ball_007_1": "滚动体轻微故障",
    "Ball_014_1": "滚动体中等故障",
    "Ball_021_1": "滚动体严重故障",
    "IR_007_1": "内圈轻微故障",
    "IR_014_1": "内圈中等故障",
    "IR_021_1": "内圈严重故障",
    "OR_007_6_1": "外圈轻微故障",
    "OR_014_6_1": "外圈中等故障",
    "OR_021_6_1": "外圈严重故障",
}


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"没有找到数据文件：{DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    print("数据读取成功")
    print("数据路径：", DATA_PATH)
    print("窗口长度：", WINDOW_SIZE)
    print("模型特征：", FEATURE_COLS)
    print("数据规模：", df.shape)
    print("数据列名：")
    print(df.columns.tolist())

    required_cols = FEATURE_COLS + [LABEL_COL]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"缺少必要字段：{col}")

    X = df[FEATURE_COLS].copy()
    y_raw = df[LABEL_COL].copy()
    y = y_raw.map(FAULT_NAME_MAP)

    if y.isna().any():
        unknown_labels = y_raw[y.isna()].unique()
        raise ValueError(f"存在未映射的标签：{unknown_labels}")

    print("\n类别分布：")
    print(y.value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=1,
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("\n==============================")
    print("测试集准确率：", round(acc, 4))
    print("==============================")

    print("\n分类报告：")
    print(classification_report(y_test, y_pred))

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    cv_scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="accuracy",
        n_jobs=1,
    )

    print("\n5 折交叉验证准确率：")
    print(cv_scores)
    print("平均准确率：", round(cv_scores.mean(), 4))
    print("标准差：", round(cv_scores.std(), 4))

    labels = list(model.classes_)
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)

    fig, ax = plt.subplots(figsize=(14, 10))
    disp.plot(ax=ax, xticks_rotation=45, cmap=None)
    plt.title("1024点三特征随机森林 10类轴承故障分类混淆矩阵")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=300)
    plt.close()

    print("\n混淆矩阵已保存：")
    print(CONFUSION_MATRIX_PATH)

    model_package = {
        "model": model,
        "feature_cols": FEATURE_COLS,
        "classes": labels,
        "raw_label_to_cn": FAULT_NAME_MAP,
        "model_type": "RandomForestClassifier",
        "window_size": WINDOW_SIZE,
        "data_path": DATA_PATH,
    }

    joblib.dump(model_package, MODEL_PATH)

    print("\n模型已保存：")
    print(MODEL_PATH)

    label_info = {
        "features": FEATURE_COLS,
        "classes": labels,
        "raw_label_to_cn": FAULT_NAME_MAP,
        "model_type": "RandomForestClassifier",
        "window_size": WINDOW_SIZE,
        "data_path": DATA_PATH,
    }

    with open(LABEL_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(label_info, f, ensure_ascii=False, indent=4)

    print("\n标签说明已保存：")
    print(LABEL_MAP_PATH)

    importance = pd.DataFrame(
        {
            "feature": FEATURE_COLS,
            "importance": model.feature_importances_,
        }
    ).sort_values(by="importance", ascending=False)

    print("\n特征重要性：")
    print(importance)


if __name__ == "__main__":
    main()
