import json
import os
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.getenv(
    "HARDWARE_DATA_PATH",
    os.path.join(BASE_DIR, "data", "hardware_9class_512.csv"),
)
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "hardware_9class_512_model.pkl")
LABEL_MAP_PATH = os.path.join(MODEL_DIR, "hardware_9class_512_label_map.json")
CONFUSION_MATRIX_PATH = os.path.join(MODEL_DIR, "hardware_9class_512_confusion_matrix.png")
MODEL_COMPARE_PATH = os.path.join(MODEL_DIR, "hardware_9class_512_model_compare.csv")

WINDOW_SIZE = 512
SAMPLING_RATE = 100
FEATURE_COLS = [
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
LABEL_COL = "label"
SESSION_COL = "session_id"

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


def load_dataset():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"没有找到硬件采集数据：{DATA_PATH}\n"
            "请先运行 diagnosis_server.py，在网页选择标签，让硬件 POST 到 /collect 采集数据。"
        )

    df = pd.read_csv(DATA_PATH)
    required_cols = FEATURE_COLS + [LABEL_COL]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"数据集缺少必要字段：{missing}")

    unknown_labels = sorted(set(df[LABEL_COL].dropna()) - set(CLASS_LABELS))
    if unknown_labels:
        raise ValueError(f"发现不在 9 分类列表内的标签：{unknown_labels}")

    df = df[df[LABEL_COL].isin(CLASS_LABELS)].copy()
    for col in FEATURE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    before = len(df)
    df = df.dropna(subset=FEATURE_COLS + [LABEL_COL]).copy()
    dropped = before - len(df)
    if dropped:
        print(f"已删除 {dropped} 条特征为空或非数字的样本")

    counts = df[LABEL_COL].value_counts().reindex(CLASS_LABELS, fill_value=0)
    print("数据路径：", DATA_PATH)
    print("数据规模：", df.shape)
    print("窗口长度：", WINDOW_SIZE)
    print("采样频率：", SAMPLING_RATE)
    print("模型特征：", FEATURE_COLS)
    print("\n类别数量：")
    print(counts)

    if (counts < 2).any():
        too_few = counts[counts < 2].to_dict()
        raise ValueError(f"以下类别样本少于 2 条，无法训练：{too_few}")

    return df


def split_dataset(df):
    if SESSION_COL in df.columns:
        session_counts = df.groupby(LABEL_COL)[SESSION_COL].nunique()
        if (session_counts >= 2).all():
            test_sessions = set()
            for label in CLASS_LABELS:
                label_df = df[df[LABEL_COL] == label]
                if "timestamp" in label_df.columns:
                    order_df = (
                        label_df.groupby(SESSION_COL)["timestamp"]
                        .min()
                        .sort_values()
                        .reset_index()
                    )
                    sessions = order_df[SESSION_COL].tolist()
                else:
                    sessions = sorted(label_df[SESSION_COL].dropna().unique().tolist())

                test_count = max(1, round(len(sessions) * 0.3))
                test_sessions.update(sessions[-test_count:])

            test_mask = df[SESSION_COL].isin(test_sessions)
            train_df = df[~test_mask].copy()
            test_df = df[test_mask].copy()

            print("\n使用按采集批次划分的测试集，能更接近真实泛化效果。")
            print("训练集规模：", train_df.shape)
            print("测试集规模：", test_df.shape)
            return train_df, test_df, "session_holdout"

    train_df, test_df = train_test_split(
        df,
        test_size=0.3,
        random_state=42,
        stratify=df[LABEL_COL],
    )
    print("\n采集批次数不足，使用分层随机划分。")
    print("训练集规模：", train_df.shape)
    print("测试集规模：", test_df.shape)
    return train_df.copy(), test_df.copy(), "stratified_random"


def build_candidates():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=1,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "SVM_RBF": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "svm",
                    SVC(
                        C=10,
                        gamma="scale",
                        kernel="rbf",
                        class_weight="balanced",
                        probability=True,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def evaluate_candidates(candidates, train_df, test_df):
    X_train = train_df[FEATURE_COLS]
    y_train = train_df[LABEL_COL]
    X_test = test_df[FEATURE_COLS]
    y_test = test_df[LABEL_COL]

    results = []
    fitted_models = {}

    for name, candidate in candidates.items():
        print("\n==============================")
        print("训练模型：", name)
        print("==============================")
        candidate.fit(X_train, y_train)
        y_pred = candidate.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        all_X = pd.concat([X_train, X_test])
        all_y = pd.concat([y_train, y_test])
        cv_splits = min(5, int(all_y.value_counts().min()))
        cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
        cv_scores = cross_val_score(
            candidate,
            all_X,
            all_y,
            cv=cv,
            scoring="f1_macro",
            n_jobs=1,
        )

        print("测试集准确率：", round(acc, 4))
        print("测试集 Macro-F1：", round(macro_f1, 4))
        print("测试集 Weighted-F1：", round(weighted_f1, 4))
        print(f"{cv_splits} 折 Macro-F1：", [round(score, 4) for score in cv_scores])
        print(f"{cv_splits} 折平均 Macro-F1：", round(cv_scores.mean(), 4))
        print("\n分类报告：")
        print(classification_report(y_test, y_pred, labels=CLASS_LABELS, zero_division=0))

        results.append(
            {
                "model_name": name,
                "accuracy": acc,
                "macro_f1": macro_f1,
                "weighted_f1": weighted_f1,
                "cv_macro_f1_mean": float(cv_scores.mean()),
                "cv_macro_f1_std": float(cv_scores.std()),
            }
        )
        fitted_models[name] = candidate

    compare_df = pd.DataFrame(results).sort_values(
        by=["macro_f1", "accuracy", "cv_macro_f1_mean"],
        ascending=False,
    )
    compare_df.to_csv(MODEL_COMPARE_PATH, index=False, encoding="utf-8-sig")
    print("\n模型对比已保存：", MODEL_COMPARE_PATH)
    print(compare_df)

    best_name = compare_df.iloc[0]["model_name"]
    return best_name, fitted_models[best_name], compare_df


def save_confusion_matrix(model, test_df, model_name):
    X_test = test_df[FEATURE_COLS]
    y_test = test_df[LABEL_COL]
    y_pred = model.predict(X_test)
    labels = CLASS_LABELS
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)

    fig, ax = plt.subplots(figsize=(14, 10))
    disp.plot(ax=ax, xticks_rotation=45, cmap=None, values_format="d")
    plt.title(f"硬件实测 512 点 9 分类混淆矩阵 - {model_name}")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=300)
    plt.close(fig)
    print("\n混淆矩阵已保存：", CONFUSION_MATRIX_PATH)


def save_model(model, model_name, split_method, compare_df, df):
    model_package = {
        "model": model,
        "feature_cols": FEATURE_COLS,
        "classes": CLASS_LABELS,
        "model_type": model_name,
        "window_size": WINDOW_SIZE,
        "sampling_rate": SAMPLING_RATE,
        "data_path": DATA_PATH,
        "label_col": LABEL_COL,
        "split_method": split_method,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "class_counts": df[LABEL_COL].value_counts().reindex(CLASS_LABELS, fill_value=0).to_dict(),
        "metrics": compare_df.to_dict(orient="records"),
    }
    joblib.dump(model_package, MODEL_PATH)
    print("\n最佳模型已保存：", MODEL_PATH)

    label_info = {
        "features": FEATURE_COLS,
        "classes": CLASS_LABELS,
        "model_type": model_name,
        "window_size": WINDOW_SIZE,
        "sampling_rate": SAMPLING_RATE,
        "data_path": DATA_PATH,
        "label_col": LABEL_COL,
        "split_method": split_method,
        "trained_at": model_package["trained_at"],
        "class_counts": model_package["class_counts"],
        "metrics": model_package["metrics"],
    }
    with open(LABEL_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(label_info, f, ensure_ascii=False, indent=4)
    print("标签与模型说明已保存：", LABEL_MAP_PATH)


def print_feature_importance(model, model_name):
    estimator = model
    if isinstance(model, Pipeline):
        estimator = model.named_steps.get("svm")

    if not hasattr(estimator, "feature_importances_"):
        print(f"\n{model_name} 不提供树模型特征重要性。")
        return

    importance = pd.DataFrame(
        {"feature": FEATURE_COLS, "importance": estimator.feature_importances_}
    ).sort_values(by="importance", ascending=False)
    print("\n特征重要性：")
    print(importance)


def main():
    df = load_dataset()
    train_df, test_df, split_method = split_dataset(df)
    candidates = build_candidates()
    best_name, best_model, compare_df = evaluate_candidates(candidates, train_df, test_df)

    print("\n==============================")
    print("最终选择模型：", best_name)
    print("==============================")

    save_confusion_matrix(best_model, test_df, best_name)
    save_model(best_model, best_name, split_method, compare_df, df)
    print_feature_importance(best_model, best_name)


if __name__ == "__main__":
    main()
