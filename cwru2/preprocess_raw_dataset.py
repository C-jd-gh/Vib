import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.io as sio


RAW_DIR = os.path.join(os.path.dirname(__file__), "raw")
WINDOW_SIZE = 1024
STEP_SIZE = 1024


@dataclass
class FileMeta:
    filename: str
    category: str
    fault_family: str
    fault_size: str
    load_id: str
    source_mat_id: str


def parse_filename(filename: str) -> FileMeta:
    stem = os.path.splitext(filename)[0]

    if stem.startswith("Time_Normal_"):
        match = re.fullmatch(r"Time_Normal_(\d+)_(\d+)", stem)
        if not match:
            raise ValueError(f"无法解析文件名: {filename}")
        load_id, source_mat_id = match.groups()
        return FileMeta(
            filename=filename,
            category=f"Normal_{load_id}",
            fault_family="Normal",
            fault_size="000",
            load_id=load_id,
            source_mat_id=source_mat_id,
        )

    match = re.fullmatch(r"(B|IR|OR)(\d{3})(?:_(\d+))?_(\d+)_(\d+)", stem)
    if not match:
        raise ValueError(f"无法解析文件名: {filename}")

    family_code, fault_size, or_pos, load_id, source_mat_id = match.groups()
    family_map = {"B": "Ball", "IR": "IR", "OR": "OR"}
    fault_family = family_map[family_code]

    category = f"{fault_family}_{fault_size}_{load_id}"
    if fault_family == "OR" and or_pos:
        category = f"{fault_family}_{fault_size}_{or_pos}_{load_id}"

    return FileMeta(
        filename=filename,
        category=category,
        fault_family=fault_family,
        fault_size=fault_size,
        load_id=load_id,
        source_mat_id=source_mat_id,
    )


def find_drive_end_key(mat_dict: dict, source_mat_id: str) -> str:
    preferred = f"X{source_mat_id}_DE_time"
    if preferred in mat_dict:
        return preferred

    de_keys = sorted(k for k in mat_dict.keys() if "DE_time" in k and not k.startswith("__"))
    if not de_keys:
        raise KeyError(f"没找到 DE_time 字段，可用键: {list(mat_dict.keys())}")
    return de_keys[0]


def extract_windows(signal: np.ndarray, window_size: int = WINDOW_SIZE, step_size: int = STEP_SIZE):
    for start in range(0, len(signal) - window_size + 1, step_size):
        yield start, signal[start:start + window_size]


def compute_time_features(window: np.ndarray) -> dict:
    mean = float(np.mean(window))
    sd = float(np.std(window))
    rms = float(np.sqrt(np.mean(window ** 2)))

    centered = window - mean
    if sd == 0:
        skewness = 0.0
        kurtosis = 0.0
    else:
        skewness = float(np.mean((centered / sd) ** 3))
        kurtosis = float(np.mean((centered / sd) ** 4) - 3.0)

    peak = float(np.max(np.abs(window)))
    form = float(rms / np.mean(np.abs(window))) if np.mean(np.abs(window)) != 0 else 0.0
    crest = float(peak / rms) if rms != 0 else 0.0

    return {
        "max": float(np.max(window)),
        "min": float(np.min(window)),
        "mean": mean,
        "sd": sd,
        "rms": rms,
        "skewness": skewness,
        "kurtosis": kurtosis,
        "crest": crest,
        "form": form,
    }


def load_signal(path: str, meta: FileMeta):
    mat = sio.loadmat(path)
    de_key = find_drive_end_key(mat, meta.source_mat_id)
    signal = np.asarray(mat[de_key]).reshape(-1).astype(np.float64)
    rpm_key = f"X{meta.source_mat_id}RPM"
    rpm = None
    if rpm_key in mat:
        rpm = int(np.asarray(mat[rpm_key]).reshape(-1)[0])
    return signal, de_key, rpm


def build_feature_table():
    rows = []

    for filename in sorted(f for f in os.listdir(RAW_DIR) if f.endswith(".mat")):
        meta = parse_filename(filename)
        path = os.path.join(RAW_DIR, filename)
        signal, de_key, rpm = load_signal(path, meta)

        for window_index, (start, window) in enumerate(extract_windows(signal), start=1):
            row = compute_time_features(window)
            row.update(
                {
                    "fault": meta.category,
                    "fault_family": meta.fault_family,
                    "fault_size": meta.fault_size,
                    "load_id": meta.load_id,
                    "source_file": filename,
                    "source_mat_id": meta.source_mat_id,
                    "de_key": de_key,
                    "rpm": rpm,
                    "window_index": window_index,
                    "start": start,
                }
            )
            rows.append(row)

    return pd.DataFrame(rows)


def print_file_summary():
    print("=== raw 文件分类规则 ===")
    for filename in sorted(f for f in os.listdir(RAW_DIR) if f.endswith(".mat")):
        meta = parse_filename(filename)
        print(
            f"{filename:<24} -> category={meta.category:<12} "
            f"family={meta.fault_family:<6} size={meta.fault_size} load={meta.load_id} "
            f"mat_id={meta.source_mat_id}"
        )


def main():
    print_file_summary()

    df = build_feature_table()
    print("\n=== 切窗后的样本统计 ===")
    print(df["fault"].value_counts().sort_index().to_string())

    output_csv = os.path.join(os.path.dirname(__file__), f"raw_time_features_{WINDOW_SIZE}.csv")
    df.to_csv(output_csv, index=False)

    print(f"\n已输出特征表: {output_csv}")
    print(f"总样本数: {len(df)}")
    print("\n前 5 行:")
    print(df.head().to_string(index=False))


if __name__ == "__main__":
    main()
