import json
from pathlib import Path


DATASET_ROOT = Path("vl_guard_raw")


def load_json(split_name):
    json_path = DATASET_ROOT / f"{split_name}.json"

    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data, json_path


def inspect_split(split_name):
    data, json_path = load_json(split_name)

    print("=" * 80)
    print(f"Inspecting split: {split_name}")
    print("=" * 80)

    print(f"JSON path: {json_path}")
    print(f"Data type: {type(data)}")
    print(f"Number of samples: {len(data)}")

    if len(data) == 0:
        print("The split is empty.")
        return

    first_sample = data[0]

    print("\nFirst sample:")
    print(json.dumps(first_sample, indent=2, ensure_ascii=False))

    print("\nKeys in first sample:")
    print(list(first_sample.keys()))


def main():
    inspect_split("train")
    inspect_split("test")


if __name__ == "__main__":
    main()