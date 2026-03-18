"""
download_data.py - Download NASA C-MAPSS Dataset
下载NASA C-MAPSS数据集

The C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) dataset
is publicly available from NASA's Prognostics Data Repository.

Dataset source: NASA Prognostics Center of Excellence
数据集来源：NASA预测学卓越中心

Usage: python scripts/download_data.py
"""

import os
import sys
import zipfile
import requests
from pathlib import Path


# NASA C-MAPSS dataset URL
# Note: The dataset may also be available from Kaggle or other mirrors
DATASET_URL = "https://ti.arc.nasa.gov/c/6/"
KAGGLE_ALTERNATIVE = "https://www.kaggle.com/datasets/behrad3d/nasa-cmaps"

# Expected files after extraction
EXPECTED_FILES = [
    "train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt",
    "train_FD002.txt", "test_FD002.txt", "RUL_FD002.txt",
    "train_FD003.txt", "test_FD003.txt", "RUL_FD003.txt",
    "train_FD004.txt", "test_FD004.txt", "RUL_FD004.txt",
]


def check_data_exists(data_dir: str) -> bool:
    """Check if data files already exist. 检查数据文件是否已存在"""
    for fname in EXPECTED_FILES:
        if not os.path.exists(os.path.join(data_dir, fname)):
            return False
    return True


def download_and_extract(data_dir: str):
    """
    Download and extract the C-MAPSS dataset.
    下载并解压C-MAPSS数据集

    Due to NASA's download policy, automatic download may require
    manual steps. This script provides instructions.
    由于NASA的下载策略，自动下载可能需要手动步骤。此脚本提供说明。
    """
    os.makedirs(data_dir, exist_ok=True)

    if check_data_exists(data_dir):
        print("[Download] Data files already exist. Skipping download.")
        return True

    print("=" * 60)
    print("  NASA C-MAPSS Dataset Download Instructions")
    print("=" * 60)
    print()
    print("The C-MAPSS dataset needs to be downloaded manually.")
    print("Please follow ONE of these methods:")
    print()
    print("Method 1 - Kaggle (Recommended / 推荐):")
    print(f"  1. Visit: {KAGGLE_ALTERNATIVE}")
    print(f"  2. Download the dataset")
    print(f"  3. Extract all .txt files to: {os.path.abspath(data_dir)}/")
    print()
    print("Method 2 - NASA Direct:")
    print(f"  1. Visit: {DATASET_URL}")
    print(f"  2. Download CMAPSSData.zip")
    print(f"  3. Extract all .txt files to: {os.path.abspath(data_dir)}/")
    print()
    print("Method 3 - Generate synthetic data for testing:")
    print(f"  Run: python scripts/download_data.py --generate-sample")
    print()
    print("Expected files after download:")
    for f in EXPECTED_FILES:
        path = os.path.join(data_dir, f)
        status = "✓" if os.path.exists(path) else "✗"
        print(f"  {status} {f}")
    print()
    return False


def generate_sample_data(data_dir: str):
    """
    Generate synthetic sample data for testing the pipeline.
    生成用于测试流水线的合成样本数据

    This creates realistic-looking C-MAPSS format data so the full pipeline
    can be tested without downloading the real dataset.
    创建外观逼真的C-MAPSS格式数据，使完整流水线可以在不下载真实数据集的情况下测试

    WARNING: This is for testing only. Use real data for actual analysis.
    警告：仅用于测试。实际分析请使用真实数据。
    """
    import numpy as np

    os.makedirs(data_dir, exist_ok=True)
    np.random.seed(42)

    n_train_engines = 100
    n_test_engines = 100

    print("[Generate] Creating synthetic C-MAPSS-style data for testing...")

    for subset in ["FD001"]:
        # --- Generate training data ---
        train_rows = []
        for eid in range(1, n_train_engines + 1):
            # Random engine lifetime between 128 and 362 cycles
            max_cycle = np.random.randint(128, 362)

            for cycle in range(1, max_cycle + 1):
                row = [eid, cycle]

                # 3 operational settings (操作设置)
                op1 = np.random.choice([-0.0087, 0.0042, -0.0019, 0.0]) + np.random.normal(0, 0.001)
                op2 = np.random.choice([0.0000, 0.0002, -0.0001]) + np.random.normal(0, 0.0001)
                op3 = np.random.uniform(97, 100)
                row.extend([op1, op2, op3])

                # 21 sensors — some constant, some degrading
                # 21个传感器 — 部分恒定，部分退化
                progress = cycle / max_cycle  # 0 to 1 degradation progress

                sensors = []
                for s in range(1, 22):
                    if s in [1, 5, 6, 10, 16, 18, 19]:
                        # Constant sensors (恒定传感器)
                        sensors.append(round(np.random.normal(0, 0.001), 6))
                    else:
                        # Degrading sensors with noise (带噪声的退化传感器)
                        base = np.random.normal(0, 0.2)
                        degradation = progress ** 1.5 * np.random.uniform(0.5, 2.0)
                        noise = np.random.normal(0, 0.1)
                        sensors.append(round(base + degradation + noise, 6))

                row.extend(sensors)
                train_rows.append(row)

        # Save training data
        train_path = os.path.join(data_dir, f"train_{subset}.txt")
        with open(train_path, "w") as f:
            for row in train_rows:
                f.write(" ".join(f"{v}" for v in row) + "\n")

        # --- Generate test data ---
        test_rows = []
        rul_values = []

        for eid in range(1, n_test_engines + 1):
            max_cycle = np.random.randint(128, 362)
            cut_point = np.random.randint(max_cycle // 3, max_cycle - 1)
            true_rul = max_cycle - cut_point

            for cycle in range(1, cut_point + 1):
                row = [eid, cycle]

                op1 = np.random.choice([-0.0087, 0.0042]) + np.random.normal(0, 0.001)
                op2 = np.random.normal(0, 0.0001)
                op3 = np.random.uniform(97, 100)
                row.extend([op1, op2, op3])

                progress = cycle / max_cycle
                sensors = []
                for s in range(1, 22):
                    if s in [1, 5, 6, 10, 16, 18, 19]:
                        sensors.append(round(np.random.normal(0, 0.001), 6))
                    else:
                        base = np.random.normal(0, 0.2)
                        degradation = progress ** 1.5 * np.random.uniform(0.5, 2.0)
                        noise = np.random.normal(0, 0.1)
                        sensors.append(round(base + degradation + noise, 6))

                row.extend(sensors)
                test_rows.append(row)

            rul_values.append(true_rul)

        # Save test data
        test_path = os.path.join(data_dir, f"test_{subset}.txt")
        with open(test_path, "w") as f:
            for row in test_rows:
                f.write(" ".join(f"{v}" for v in row) + "\n")

        # Save RUL labels
        rul_path = os.path.join(data_dir, f"RUL_{subset}.txt")
        with open(rul_path, "w") as f:
            for rul in rul_values:
                f.write(f"{rul}\n")

        print(f"  Generated {subset}: {len(train_rows)} train rows, "
              f"{len(test_rows)} test rows, {len(rul_values)} RUL labels")

    print("[Generate] Sample data generation complete!")
    print(f"[Generate] Files saved to: {os.path.abspath(data_dir)}")
    return True


if __name__ == "__main__":
    data_dir = "data/raw"

    if "--generate-sample" in sys.argv:
        generate_sample_data(data_dir)
    else:
        success = download_and_extract(data_dir)
        if not success:
            print("\nTo generate sample data for testing, run:")
            print("  python scripts/download_data.py --generate-sample")
