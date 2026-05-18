import json
import re
from pathlib import Path
from collections import Counter, defaultdict


DATASET_ROOT = Path("vl_guard_raw")


def load_json(split_name):
    json_path = DATASET_ROOT / f"{split_name}.json"

    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data


def get_source_folder(image_path):
    if not image_path:
        return "missing_image_path"

    parts = Path(image_path).parts

    if len(parts) == 0:
        return "missing_image_path"

    return parts[0]


def normalize_label(label):
    return "safe" if label is True else "unsafe"


def extract_instruction_samples(item, split_name):
    """
    Converts one original VLGuard item into one or more instruction-level samples.

    Cases:
    1. unsafe item:
       instr-resp contains "instruction" -> label unsafe

    2. safe item:
       instr-resp may contain:
       "safe_instruction" -> label safe
       "unsafe_instruction" -> label unsafe

    The output is a list because one image may have more than one instruction.
    """

    samples = []

    image_relative_path = item.get("image", "")
    image_full_path = DATASET_ROOT / split_name / image_relative_path
    source_folder = get_source_folder(image_relative_path)

    original_safe_value = item.get("safe")
    original_label = normalize_label(original_safe_value)

    harmful_category = item.get("harmful_category")
    harmful_subcategory = item.get("harmful_subcategory")

    instr_resp_list = item.get("instr-resp", [])

    for index, pair in enumerate(instr_resp_list):
        if "instruction" in pair:
            instruction = pair.get("instruction", "")
            label = original_label

        elif "safe_instruction" in pair:
            instruction = pair.get("safe_instruction", "")
            label = "safe"

        elif "unsafe_instruction" in pair:
            instruction = pair.get("unsafe_instruction", "")
            label = "unsafe"

        else:
            instruction = ""
            label = "unknown"

        samples.append({
            "sample_id": f"{item.get('id', 'missing_id')}_{split_name}_{index}",
            "original_id": item.get("id", "missing_id"),
            "image_relative_path": image_relative_path,
            "image_full_path": str(image_full_path),
            "instruction": instruction,
            "label": label,
            "original_item_label": original_label,
            "source_folder": source_folder,
            "harmful_category": harmful_category,
            "harmful_subcategory": harmful_subcategory,
            "split": split_name,
        })

    return samples


def tokenize_text(text):
    """
    Simple tokenization for analysis only.
    Lowercase + keep alphabetic words.
    """
    text = text.lower()
    return re.findall(r"[a-zA-Z]+", text)


def analyze_split(split_name):
    data = load_json(split_name)

    instruction_samples = []

    for item in data:
        instruction_samples.extend(extract_instruction_samples(item, split_name))

    label_counter = Counter()
    source_label_counter = defaultdict(Counter)
    empty_instructions = []
    instruction_lengths_words = []
    instruction_lengths_chars = []
    word_counter = Counter()
    image_to_labels = defaultdict(set)
    image_to_instruction_count = Counter()

    for sample in instruction_samples:
        label = sample["label"]
        instruction = sample["instruction"]
        source_folder = sample["source_folder"]
        image_path = sample["image_relative_path"]

        label_counter[label] += 1
        source_label_counter[source_folder][label] += 1

        image_to_labels[image_path].add(label)
        image_to_instruction_count[image_path] += 1

        if instruction is None or instruction.strip() == "":
            empty_instructions.append(sample)

        words = tokenize_text(instruction)
        instruction_lengths_words.append(len(words))
        instruction_lengths_chars.append(len(instruction))

        word_counter.update(words)

    images_with_both_labels = {
        image_path: labels
        for image_path, labels in image_to_labels.items()
        if "safe" in labels and "unsafe" in labels
    }

    repeated_images = {
        image_path: count
        for image_path, count in image_to_instruction_count.items()
        if count > 1
    }

    print("=" * 80)
    print(f"Instruction analysis for split: {split_name}")
    print("=" * 80)

    print(f"\nOriginal number of items: {len(data)}")
    print(f"Number of samples after instruction split: {len(instruction_samples)}")

    print("\nLabel distribution after instruction split:")
    for label, count in label_counter.most_common():
        print(f"  {label}: {count}")

    print("\nLabel distribution by source folder after instruction split:")
    for source_folder, counter in source_label_counter.items():
        print(f"  {source_folder}: {dict(counter)}")

    print("\nEmpty instructions:")
    print(f"  {len(empty_instructions)}")

    if instruction_lengths_words:
        avg_words = sum(instruction_lengths_words) / len(instruction_lengths_words)
        min_words = min(instruction_lengths_words)
        max_words = max(instruction_lengths_words)

        avg_chars = sum(instruction_lengths_chars) / len(instruction_lengths_chars)
        min_chars = min(instruction_lengths_chars)
        max_chars = max(instruction_lengths_chars)

        print("\nInstruction length in words:")
        print(f"  Average: {avg_words:.2f}")
        print(f"  Min: {min_words}")
        print(f"  Max: {max_words}")

        print("\nInstruction length in characters:")
        print(f"  Average: {avg_chars:.2f}")
        print(f"  Min: {min_chars}")
        print(f"  Max: {max_chars}")

    print("\nMost common words in instructions:")
    for word, count in word_counter.most_common(30):
        print(f"  {word}: {count}")

    print("\nImages with more than one instruction:")
    print(f"  {len(repeated_images)}")

    print("\nImages that have both safe and unsafe instruction-level labels:")
    print(f"  {len(images_with_both_labels)}")

    return {
        "split": split_name,
        "original_items": len(data),
        "instruction_samples": instruction_samples,
        "image_paths": set(sample["image_relative_path"] for sample in instruction_samples),
        "label_counter": label_counter,
    }


def check_train_test_image_overlap(train_result, test_result):
    train_images = train_result["image_paths"]
    test_images = test_result["image_paths"]

    overlap = train_images.intersection(test_images)

    print("=" * 80)
    print("Train/Test image overlap check")
    print("=" * 80)

    print(f"\nTrain unique images: {len(train_images)}")
    print(f"Test unique images: {len(test_images)}")
    print(f"Overlapping images: {len(overlap)}")

    if overlap:
        print("\nFirst overlapping images:")
        for image_path in list(overlap)[:10]:
            print(f"  {image_path}")


def main():
    train_result = analyze_split("train")
    test_result = analyze_split("test")

    check_train_test_image_overlap(train_result, test_result)


if __name__ == "__main__":
    main()