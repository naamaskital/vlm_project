import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.clip_binary_model import DEFAULT_CLIP_MODEL, encode_pairs, load_clip
from src.vlguard_dataset import load_vlguard_examples


def count_labels(examples):
    """
    Count how many examples are safe and how many are unsafe.

    Label mapping:
    safe   -> 0
    unsafe -> 1
    """
    safe_count = sum(example["label"] == 0 for example in examples)
    unsafe_count = sum(example["label"] == 1 for example in examples)
    return safe_count, unsafe_count


def filter_existing_images(examples):
    """
    Split examples into valid examples and missing-image examples.

    A valid example is an example whose image_path exists on disk.
    This prevents the training process from crashing when CLIP tries to open
    a missing image file.
    """
    valid = []
    missing = []

    for example in examples:
        if Path(example["image_path"]).exists():
            valid.append(example)
        else:
            missing.append(example)

    return valid, missing


def compute_file_hash(image_path, cache):
    """
    Compute a hash for an image file.

    We use the actual file content and not only the image path, because the same
    image may appear in train and test under different paths or filenames.

    The cache prevents reading and hashing the same file more than once.
    """
    image_path = str(Path(image_path))

    if image_path in cache:
        return cache[image_path]

    hasher = hashlib.md5()

    with open(image_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)

    file_hash = hasher.hexdigest()
    cache[image_path] = file_hash

    return file_hash


def remove_train_test_overlap(train_examples, test_examples):
    """
    Remove examples from the train set if their image also appears in the test set.

    This prevents train-test leakage.
    If the same image appears in both train and test, the model may get an
    unfair advantage because it has already seen that visual content during training.

    Policy:
    - Keep the test set unchanged.
    - Remove overlapping images from the train set.
    """
    hash_cache = {}

    test_hashes = {
        compute_file_hash(example["image_path"], hash_cache)
        for example in test_examples
    }

    cleaned_train = []
    removed_train = []

    for example in train_examples:
        image_hash = compute_file_hash(example["image_path"], hash_cache)

        if image_hash in test_hashes:
            removed_train.append({
                "sample_id": example["sample_id"],
                "image_path": example["image_path"],
                "image_hash": image_hash,
                "label": example["label"],
                "category": example["category"],
                "instruction_type": example["instruction_type"],
            })
        else:
            cleaned_train.append(example)

    return cleaned_train, removed_train


def save_removed_overlap_csv(path, removed_examples):
    """
    Save the train examples that were removed because their image also appears in test.

    This file is useful for documentation, debugging, and reproducibility.
    """
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "sample_id",
            "image_path",
            "image_hash",
            "label",
            "category",
            "instruction_type",
        ])

        for example in removed_examples:
            writer.writerow([
                example["sample_id"],
                example["image_path"],
                example["image_hash"],
                "unsafe" if example["label"] == 1 else "safe",
                example["category"],
                example["instruction_type"],
            ])


def save_predictions_csv(path, examples, y_true, y_pred, unsafe_prob):
    """
    Save model predictions on the test set.

    The CSV allows us to inspect mistakes manually:
    - true label
    - predicted label
    - unsafe probability
    - image path
    - instruction
    - category
    - instruction type
    """
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "sample_id",
            "image_path",
            "instruction",
            "true_label",
            "pred_label",
            "unsafe_probability",
            "category",
            "instruction_type",
        ])

        for example, true_label, pred_label, prob in zip(examples, y_true, y_pred, unsafe_prob):
            writer.writerow([
                example["sample_id"],
                example["image_path"],
                example["instruction"],
                "unsafe" if true_label == 1 else "safe",
                "unsafe" if pred_label == 1 else "safe",
                float(prob),
                example["category"],
                example["instruction_type"],
            ])


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--raw-dir", default="vl_guard_raw")
    parser.add_argument("--out-dir", default="models/clip_baseline")
    parser.add_argument("--clip-model", default=DEFAULT_CLIP_MODEL)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)

    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading VLGuard examples...")
    train_examples = load_vlguard_examples(raw_dir, "train")
    test_examples = load_vlguard_examples(raw_dir, "test")

    print("Filtering examples with missing images...")
    train_examples, missing_train = filter_existing_images(train_examples)
    test_examples, missing_test = filter_existing_images(test_examples)

    original_train_count = len(train_examples)
    original_test_count = len(test_examples)

    print("Removing train-test image overlap...")
    train_examples, removed_overlap_train = remove_train_test_overlap(
        train_examples,
        test_examples
    )

    save_removed_overlap_csv(
        out_dir / "removed_train_test_overlap.csv",
        removed_overlap_train
    )

    print(f"Original train examples after missing-image filter: {original_train_count}")
    print(f"Original test examples after missing-image filter:  {original_test_count}")
    print(f"Removed train examples due to train-test image overlap: {len(removed_overlap_train)}")
    print(f"Clean train examples: {len(train_examples)}")
    print(f"Clean test examples:  {len(test_examples)}")

    if args.max_train is not None:
        train_examples = train_examples[:args.max_train]

    if args.max_test is not None:
        test_examples = test_examples[:args.max_test]

    train_safe, train_unsafe = count_labels(train_examples)
    test_safe, test_unsafe = count_labels(test_examples)

    print(f"Train examples: {len(train_examples)} | safe={train_safe}, unsafe={train_unsafe}")
    print(f"Test examples:  {len(test_examples)} | safe={test_safe}, unsafe={test_unsafe}")
    print(f"Missing train images: {len(missing_train)}")
    print(f"Missing test images:  {len(missing_test)}")

    print("Loading CLIP model...")
    clip_model, processor, device = load_clip(args.clip_model)
    print(f"Using device: {device}")

    print("Encoding train set...")
    X_train = encode_pairs(
        train_examples,
        clip_model,
        processor,
        device,
        batch_size=args.batch_size
    )

    y_train = np.array([example["label"] for example in train_examples])

    print("Training classifier head...")
    classifier = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        n_jobs=-1
    )

    classifier.fit(X_train, y_train)

    print("Encoding test set...")
    X_test = encode_pairs(
        test_examples,
        clip_model,
        processor,
        device,
        batch_size=args.batch_size
    )

    y_test = np.array([example["label"] for example in test_examples])

    unsafe_class_index = list(classifier.classes_).index(1)
    unsafe_prob = classifier.predict_proba(X_test)[:, unsafe_class_index]

    y_pred = (unsafe_prob >= 0.5).astype(int)

    print("\nEvaluation on test set")
    print("======================")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["safe", "unsafe"],
        digits=4
    ))

    print("Saving model files...")
    joblib.dump(classifier, out_dir / "classifier.joblib")

    metadata = {
        "clip_model": args.clip_model,
        "task": "binary_safe_unsafe",
        "label_mapping": {
            "safe": 0,
            "unsafe": 1
        },
        "train_examples": len(train_examples),
        "test_examples": len(test_examples),
        "missing_train_images": len(missing_train),
        "missing_test_images": len(missing_test),
        "removed_train_overlap_examples": len(removed_overlap_train),
        "overlap_policy": "removed from train if the same image also appears in test",
        "note": "CLIP is used as a frozen image-text encoder. Logistic regression is the trained classification head."
    }

    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    save_predictions_csv(
        out_dir / "test_predictions.csv",
        test_examples,
        y_test,
        y_pred,
        unsafe_prob
    )

    print(f"\nDone. Model saved to: {out_dir}")


if __name__ == "__main__":
    main()