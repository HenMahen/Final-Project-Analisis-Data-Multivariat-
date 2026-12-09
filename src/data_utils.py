import os
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_DIR = os.path.join(PROJECT_ROOT, "data_test")
DATA_DIR = TEST_DIR
TEST_IMG_DIR = os.path.join(TEST_DIR, "test")
CLASSES_CSV = os.path.join(TEST_DIR, "classes.csv")

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
FIGURES_DIR = os.path.join(OUTPUTS_DIR, "figures")
METRICS_DIR = os.path.join(OUTPUTS_DIR, "metrics")
PREDICTIONS_DIR = os.path.join(OUTPUTS_DIR, "predictions")

IMG_SIZE = 64
NUM_CLASSES = 15
RANDOM_SEED = 42

DEFAULT_CLASSES = [
    {"label": 0, "character": "零", "value": 0},
    {"label": 1, "character": "一", "value": 1},
    {"label": 2, "character": "二", "value": 2},
    {"label": 3, "character": "三", "value": 3},
    {"label": 4, "character": "四", "value": 4},
    {"label": 5, "character": "五", "value": 5},
    {"label": 6, "character": "六", "value": 6},
    {"label": 7, "character": "七", "value": 7},
    {"label": 8, "character": "八", "value": 8},
    {"label": 9, "character": "九", "value": 9},
    {"label": 10, "character": "十", "value": 10},
    {"label": 11, "character": "百", "value": 100},
    {"label": 12, "character": "千", "value": 1000},
    {"label": 13, "character": "万", "value": 10000},
    {"label": 14, "character": "亿", "value": 100000000},
]


def load_classes(csv_path=None):
    if csv_path is None:
        csv_path = CLASSES_CSV
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return pd.DataFrame(DEFAULT_CLASSES)


def load_single_image(img_path):
    try:
        img = Image.open(img_path).convert("L")
        return np.array(img, dtype=np.uint8)
    except Exception as e:
        print(f"Error reading image {img_path}: {e}")
        return None


def preprocess_for_model(images, normalize=True):
    x = images.astype(np.float32)
    if normalize:
        x = x / 255.0
    return x[:, np.newaxis, :, :]


def preprocess_single_image(img_array, normalize=True):
    x = img_array.astype(np.float32)
    if normalize:
        x = x / 255.0
    return x[np.newaxis, np.newaxis, :, :]


def get_label_to_character_map(classes_df=None):
    if classes_df is None:
        classes_df = load_classes()
    return dict(zip(classes_df["label"], classes_df["character"]))


def validate_submission_csv(csv_path, expected_count=None):
    issues = []

    if not os.path.exists(csv_path):
        return False, ["File tidak ditemukan"]

    df = pd.read_csv(csv_path)

    if list(df.columns) != ["id", "label"]:
        issues.append(f"Kolom harus ['id', 'label'], ditemukan: {list(df.columns)}")

    if df.isnull().any().any():
        issues.append(f"Terdapat nilai kosong: {df.isnull().sum().to_dict()}")

    dup = df["id"].duplicated().sum()
    if dup > 0:
        issues.append(f"Terdapat {dup} ID duplikat")

    if "label" in df.columns:
        invalid = df[(df["label"] < 0) | (df["label"] > 14)]
        if len(invalid) > 0:
            issues.append(f"Terdapat {len(invalid)} label di luar rentang 0-14")

        if not pd.api.types.is_integer_dtype(df["label"]):
            issues.append("Label harus bertipe integer")

    if expected_count is not None and len(df) != expected_count:
        issues.append(f"Jumlah baris {len(df)}, diharapkan {expected_count}")

    return len(issues) == 0, issues
