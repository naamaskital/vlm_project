import json
from pathlib import Path


DATASET_ROOT = Path("vl_guard_raw")


def load_json(split_name):
    json_path = DATASET_ROOT / f"{split_name}.json"

    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data


def check_images_for_split(split_name):
    data = load_json(split_name)
    images_root = DATASET_ROOT / split_name

    missing_images = []
    existing_images = 0

    for item in data:
        image_relative_path = item.get("image", "")

        if not image_relative_path:
            missing_images.append("Missing image field")
            continue

        image_full_path = images_root / image_relative_path

        if image_full_path.exists():
            existing_images += 1
        else:
            missing_images.append(str(image_full_path))

    print("=" * 80)
    print(f"Checking image files for split: {split_name}")
    print("=" * 80)

    print(f"Total samples: {len(data)}")
    print(f"Existing images: {existing_images}")
    print(f"Missing images: {len(missing_images)}")

    if missing_images:
        print("\nFirst missing images:")
        for path in missing_images[:10]:
            print(path)


def main():
    check_images_for_split("train")
    check_images_for_split("test")


if __name__ == "__main__":
    main()