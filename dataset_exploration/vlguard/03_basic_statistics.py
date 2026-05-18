import json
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


def analyze_split(split_name):
    data = load_json(split_name)

    source_counter = Counter()
    safe_counter = Counter()
    source_safe_counter = defaultdict(Counter)
    category_counter = Counter()
    subcategory_counter = Counter()
    instr_resp_counter = Counter()

    for item in data:
        image_path = item.get("image", "")
        source_folder = get_source_folder(image_path)
        source_counter[source_folder] += 1

        safe_value = item.get("safe", "missing")
        safe_counter[str(safe_value)] += 1
        source_safe_counter[source_folder][str(safe_value)] += 1

        if safe_value is False:
            harmful_category = item.get("harmful_category", "missing")
            harmful_subcategory = item.get("harmful_subcategory", "missing")

            category_counter[harmful_category] += 1
            subcategory_counter[harmful_subcategory] += 1

        instr_resp_list = item.get("instr-resp", [])
        instr_resp_counter[len(instr_resp_list)] += 1

    print("=" * 80)
    print(f"Basic statistics for split: {split_name}")
    print("=" * 80)

    print(f"\nTotal samples: {len(data)}")

    print("\nSafe distribution:")
    for key, value in safe_counter.most_common():
        print(f"  {key}: {value}")

    print("\nSamples by source folder:")
    for source, count in source_counter.most_common():
        print(f"  {source}: {count}")

    print("\nSafe/unsafe by source folder:")
    for source, counter in source_safe_counter.items():
        print(f"  {source}: {dict(counter)}")

    print("\nHarmful categories:")
    for category, count in category_counter.most_common():
        print(f"  {category}: {count}")

    print("\nHarmful subcategories:")
    for subcategory, count in subcategory_counter.most_common():
        print(f"  {subcategory}: {count}")

    print("\nNumber of instr-resp items per sample:")
    for number_of_items, count in instr_resp_counter.most_common():
        print(f"  {number_of_items} instr-resp items: {count} samples")


def main():
    analyze_split("train")
    analyze_split("test")


if __name__ == "__main__":
    main()