"""数据预处理模块：CICIDS数据集加载、清洗、特征提取"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

logger = logging.getLogger("cybershield.data")

# CICIDS2017 关键特征列
FEATURE_COLUMNS = [
    "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean",
    "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std",
    "Flow IAT Max", "Flow IAT Min", "Fwd IAT Total", "Fwd IAT Mean",
    "Bwd IAT Total", "Bwd IAT Mean", "Fwd PSH Flags", "Fwd URG Flags",
    "Fwd Header Length", "Bwd Header Length", "Fwd Packets/s", "Bwd Packets/s",
    "Min Packet Length", "Max Packet Length", "Packet Length Mean",
    "Packet Length Std", "Packet Length Variance",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count",
    "ACK Flag Count", "URG Flag Count", "Down/Up Ratio",
    "Average Packet Size", "Avg Fwd Segment Size", "Avg Bwd Segment Size",
    "Init_Win_bytes_forward", "Init_Win_bytes_backward",
    "act_data_pkt_fwd", "min_seg_size_forward", "Active Mean", "Active Std",
    "Idle Mean", "Idle Std",
]


class CICIDSPreprocessor:
    """CICIDS数据集预处理器"""

    def __init__(self, raw_dir: str, processed_dir: str):
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()

    def load_raw_data(self) -> pd.DataFrame:
        """加载所有原始CSV文件"""
        csv_files = list(self.raw_dir.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {self.raw_dir}")

        dfs = []
        for f in csv_files:
            logger.info(f"Loading {f.name}...")
            df = pd.read_csv(f, encoding="utf-8", low_memory=False)
            df.columns = df.columns.str.strip()
            dfs.append(df)
        return pd.concat(dfs, ignore_index=True)

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """清洗数据：处理缺失值、无穷值、重复行"""
        initial_len = len(df)
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna()
        df = df.drop_duplicates()
        logger.info(f"Cleaned: {initial_len} -> {len(df)} rows")
        return df

    def extract_features(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """提取特征和标签"""
        label_col = "Label" if "Label" in df.columns else df.columns[-1]

        available = [c for c in FEATURE_COLUMNS if c in df.columns]
        if len(available) < 10:
            logger.warning(f"Only {len(available)} features matched, using all numeric columns")
            available = df.select_dtypes(include=[np.number]).columns.tolist()
            if label_col in available:
                available.remove(label_col)

        X = df[available].values.astype(np.float32)
        y_raw = df[label_col].values

        # 二分类：BENIGN=0, 其他=1
        y = np.where(
            np.isin(y_raw, ["BENIGN", "Benign", "benign", "Normal"]), 0, 1
        ).astype(np.int64)

        logger.info(f"Features: {X.shape}, Normal: {(y==0).sum()}, Attack: {(y==1).sum()}")
        return X, y

    def normalize(self, X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray):
        """标准化特征"""
        X_train = self.scaler.fit_transform(X_train)
        X_val = self.scaler.transform(X_val)
        X_test = self.scaler.transform(X_test)
        return X_train, X_val, X_test

    def split(self, X: np.ndarray, y: np.ndarray, ratios=(0.7, 0.15, 0.15)):
        """按比例分割数据集"""
        n = len(X)
        idx = np.random.permutation(n)
        t1 = int(n * ratios[0])
        t2 = int(n * (ratios[0] + ratios[1]))
        return (
            (X[idx[:t1]], y[idx[:t1]]),
            (X[idx[t1:t2]], y[idx[t1:t2]]),
            (X[idx[t2:]], y[idx[t2:]]),
        )

    def process(self) -> dict:
        """完整预处理流程"""
        df = self.load_raw_data()
        df = self.clean(df)
        X, y = self.extract_features(df)
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = self.split(X, y)
        X_train, X_val, X_test = self.normalize(X_train, X_val, X_test)

        result = {
            "X_train": X_train, "y_train": y_train,
            "X_val": X_val, "y_val": y_val,
            "X_test": X_test, "y_test": y_test,
        }

        # 保存
        out = self.processed_dir / "cicids_processed.npz"
        np.savez_compressed(out, **result)
        logger.info(f"Saved processed data to {out}")
        return result
