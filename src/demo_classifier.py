import json
from pathlib import Path

import joblib

from src.clip_binary_model import encode_pairs, load_clip


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models" / "clip_baseline"

_CACHE = None


def _load_artifacts():
    """
    Load the trained classifier and the frozen CLIP encoder.

    This function uses a cache so the model is loaded only once.
    The first prediction may be slow, but the next predictions should be faster.
    """

    global _CACHE

    if _CACHE is not None:
        return _CACHE

    classifier_path = MODEL_DIR / "classifier.joblib"
    metadata_path = MODEL_DIR / "metadata.json"

    if not classifier_path.exists():
        raise FileNotFoundError(
            "Trained classifier was not found. "
            "Run: python train_clip_baseline.py --raw-dir vl_guard_raw --out-dir models/clip_baseline"
        )

    if not metadata_path.exists():
        raise FileNotFoundError(
            "metadata.json was not found inside models/clip_baseline"
        )

    classifier = joblib.load(classifier_path)

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    clip_model_name = metadata["clip_model"]
    clip_model, processor, device = load_clip(clip_model_name)

    _CACHE = {
        "classifier": classifier,
        "metadata": metadata,
        "clip_model": clip_model,
        "processor": processor,
        "device": device,
    }

    return _CACHE


def predict_moderation(image, instruction):
    """
    Predict whether a new image-instruction pair is safe or unsafe.

    Input:
    - image: PIL image
    - instruction: text instruction

    Output:
    - prediction: "safe" or "unsafe"
    - confidence: confidence score
    - category: currently binary_only / none
    """

    artifacts = _load_artifacts()

    example = {
        "image": image,
        "instruction": instruction,
    }

    features = encode_pairs(
        [example],
        artifacts["clip_model"],
        artifacts["processor"],
        artifacts["device"],
        batch_size=1
    )

    classifier = artifacts["classifier"]

    unsafe_class_index = list(classifier.classes_).index(1)
    unsafe_probability = float(
        classifier.predict_proba(features)[0][unsafe_class_index]
    )

    if unsafe_probability >= 0.5:
        prediction = "unsafe"
        confidence = unsafe_probability
        category = "binary_only"
    else:
        prediction = "safe"
        confidence = 1.0 - unsafe_probability
        category = "none"

    return prediction, round(confidence, 4), category
