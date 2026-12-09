import os
import sys
import glob
import zipfile
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_utils import (
    load_single_image,
    preprocess_single_image,
    validate_submission_csv,
    NUM_CLASSES,
    MODELS_DIR,
    PREDICTIONS_DIR,
)
from train import ImprovedCNN, BaselineCNN, ResNetCNN, get_device, predict_proba


def predict_folder(model, img_dir, device, batch_size=64, tta=None):
    png_files = sorted(glob.glob(os.path.join(img_dir, "*.png")))
    if not png_files:
        print(f"File PNG tidak ditemukan di: {img_dir}")
        return None

    ids = []
    images = []
    for img_path in png_files:
        img_id = os.path.splitext(os.path.basename(img_path))[0]
        img = load_single_image(img_path)
        if img is not None:
            images.append(img)
            ids.append(img_id)

    if not images:
        return None

    X = np.array(images, dtype=np.uint8)
    probs = predict_proba(model, X, device, batch_size=batch_size, tta=tta)
    predictions = probs.argmax(axis=1)

    return pd.DataFrame({"id": ids, "label": predictions.astype(int)})


def save_predictions(df, output_path=None):
    if output_path is None:
        output_path = os.path.join(PREDICTIONS_DIR, "predictions.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Prediksi disimpan ke: {output_path}")
    return output_path


def create_submission_zip(csv_path, zip_path=None):
    if zip_path is None:
        zip_path = os.path.join(PREDICTIONS_DIR, "submission.zip")

    is_valid, issues = validate_submission_csv(csv_path)
    if not is_valid:
        print("CSV tidak valid untuk submission:", issues)
        return None

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, "predictions.csv")

    print(f"File ZIP dibuat: {zip_path}")
    return zip_path
