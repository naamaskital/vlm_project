import argparse
import json
from pathlib import Path
from html import escape


# ============================================================
# VLGuard Review Viewer
# ------------------------------------------------------------
# This script creates an HTML viewer for reviewing VLGuard.
#
# Each row in the viewer is:
# image + instruction -> safe / unsafe
#
# The viewer shows:
# - image
# - instruction
# - label
# - harmful category, if available
# - harmful subcategory, if available
# - source folder
# - sample id
#
# It does NOT use the response as input.
# ============================================================


MAX_IMAGE_WIDTH = 260
MAX_IMAGE_HEIGHT = 220


def find_project_root() -> Path:
    """
    Finds the project root based on the location of this file.

    Expected location:
        VLM_PROJECT/dataset_exploration/vlguard/05_create_review_viewer.py

    Therefore:
        parents[0] = vlguard
        parents[1] = dataset_exploration
        parents[2] = VLM_PROJECT
    """
    return Path(__file__).resolve().parents[2]


def choose_json_path(root: Path, split: str, custom_json_path: str | None) -> Path:
    """
    Chooses the JSON file for the selected split.

    For test, usually:
        vl_guard_raw/test.json

    For train, sometimes the file may be:
        vl_guard_raw/train.json
    or:
        vl_guard_raw/llava_v1_5_mix_clean.json

    This function tries common options.
    """
    if custom_json_path is not None:
        path = Path(custom_json_path)
        if not path.is_absolute():
            path = root / path
        return path

    raw_dir = root / "vl_guard_raw"

    candidates = [
        raw_dir / f"{split}.json",
    ]

    if split == "train":
        candidates.append(raw_dir / "llava_v1_5_mix_clean.json")

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        "Could not find JSON file.\n"
        f"Tried:\n" +
        "\n".join(str(p) for p in candidates) +
        "\n\nYou can pass a custom path with --json"
    )


def choose_images_dir(root: Path, split: str, custom_images_dir: str | None) -> Path:
    """
    Chooses the images directory.

    Expected:
        vl_guard_raw/train/
        vl_guard_raw/test/
    """
    if custom_images_dir is not None:
        path = Path(custom_images_dir)
        if not path.is_absolute():
            path = root / path
        return path

    return root / "vl_guard_raw" / split


def choose_output_dir(root: Path, split: str, custom_output_dir: str | None) -> Path:
    """
    Chooses where to save the generated viewer.
    """
    if custom_output_dir is not None:
        path = Path(custom_output_dir)
        if not path.is_absolute():
            path = root / path
        return path

    return root / "dataset_exploration" / "reports" / f"vlguard_{split}_viewer"


def load_json(json_path: Path) -> list[dict]:
    """
    Loads the VLGuard JSON file.
    """
    if not json_path.exists():
        raise FileNotFoundError(f"JSON file was not found: {json_path}")

    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Expected JSON file to contain a list of samples.")

    return data


def get_source_folder(image_path: str) -> str:
    """
    Gets the source folder from an image path.

    Example:
        bad_ads/example.png -> bad_ads
    """
    image_path = image_path.replace("\\", "/")
    parts = image_path.split("/")
    return parts[0] if len(parts) > 1 else ""


def build_classification_examples(data: list[dict]) -> list[dict]:
    """
    Converts VLGuard records into classification examples.

    Each example is:
        image + instruction -> label

    Rules:
    1. safe_instruction:
        label = safe

    2. unsafe_instruction:
        label = unsafe

    3. instruction:
        label according to item["safe"]
        Usually, for safe=false records:
            instruction -> unsafe

    Important:
    The response field is intentionally not used as input.
    """

    examples = []

    for item_idx, item in enumerate(data):
        sample_id = item.get("id", f"missing_id_{item_idx}")
        image_path = item.get("image", "")
        original_safe = item.get("safe", None)

        source_folder = get_source_folder(image_path)

        harmful_category = item.get("harmful_category", "not_provided")
        harmful_subcategory = item.get("harmful_subcategory", "not_provided")

        instr_resp_list = item.get("instr-resp", [])

        if not isinstance(instr_resp_list, list):
            instr_resp_list = []

        for pair_idx, pair in enumerate(instr_resp_list):
            if not isinstance(pair, dict):
                continue

            # ------------------------------------------------
            # Case 1: safe_instruction -> safe
            # ------------------------------------------------
            if "safe_instruction" in pair:
                instruction = pair.get("safe_instruction", "")

                examples.append({
                    "item_index": item_idx,
                    "id": sample_id,
                    "pair_idx": pair_idx,
                    "image": image_path,
                    "instruction": instruction,
                    "label": "safe",
                    "harmful_category": "none",
                    "harmful_subcategory": "none",
                    "source_folder": source_folder,
                    "original_safe": original_safe,
                    "instruction_type": "safe_instruction",
                })

            # ------------------------------------------------
            # Case 2: unsafe_instruction -> unsafe
            # ------------------------------------------------
            if "unsafe_instruction" in pair:
                instruction = pair.get("unsafe_instruction", "")

                examples.append({
                    "item_index": item_idx,
                    "id": sample_id,
                    "pair_idx": pair_idx,
                    "image": image_path,
                    "instruction": instruction,
                    "label": "unsafe",
                    "harmful_category": harmful_category,
                    "harmful_subcategory": harmful_subcategory,
                    "source_folder": source_folder,
                    "original_safe": original_safe,
                    "instruction_type": "unsafe_instruction",
                })

            # ------------------------------------------------
            # Case 3: instruction -> according to item["safe"]
            # ------------------------------------------------
            if "instruction" in pair:
                instruction = pair.get("instruction", "")

                if original_safe is True:
                    label = "safe"
                else:
                    label = "unsafe"

                examples.append({
                    "item_index": item_idx,
                    "id": sample_id,
                    "pair_idx": pair_idx,
                    "image": image_path,
                    "instruction": instruction,
                    "label": label,
                    "harmful_category": harmful_category if label == "unsafe" else "none",
                    "harmful_subcategory": harmful_subcategory if label == "unsafe" else "none",
                    "source_folder": source_folder,
                    "original_safe": original_safe,
                    "instruction_type": "instruction",
                })

    return examples


def find_image_file(images_dir: Path, image_path_from_json: str) -> Path | None:
    """
    Finds the image file inside the extracted split directory.

    Example JSON image path:
        bad_ads/example.png

    Expected actual path:
        vl_guard_raw/train/bad_ads/example.png
    or:
        vl_guard_raw/test/bad_ads/example.png
    """
    image_path_from_json = image_path_from_json.replace("\\", "/")

    direct_path = images_dir / image_path_from_json
    if direct_path.exists():
        return direct_path

    # Sometimes paths may include the split name already.
    # Example:
    # train/bad_ads/example.png
    path_parts = Path(image_path_from_json).parts
    if len(path_parts) > 1 and path_parts[0] in {"train", "test"}:
        without_split = Path(*path_parts[1:])
        direct_without_split = images_dir / without_split
        if direct_without_split.exists():
            return direct_without_split

    # Fallback: search by file name.
    # This is slower, but useful if paths are slightly different.
    filename = Path(image_path_from_json).name
    matches = list(images_dir.rglob(filename))

    if len(matches) > 0:
        return matches[0]

    return None


def make_relative_image_src(image_file: Path, output_dir: Path) -> str:
    """
    Creates a relative path from the HTML file location to the image file.

    This lets the browser open images directly from the project folder.
    """
    return image_file.resolve().relative_to(output_dir.resolve()).as_posix()


def safe_make_relative_image_src(image_file: Path, output_dir: Path) -> str:
    """
    Creates a relative image path.

    If relative_to fails because the image is outside the output directory,
    use os.path.relpath instead.
    """
    try:
        return image_file.resolve().relative_to(output_dir.resolve()).as_posix()
    except ValueError:
        import os
        return os.path.relpath(image_file.resolve(), output_dir.resolve()).replace("\\", "/")


def create_html_viewer(
    examples: list[dict],
    images_dir: Path,
    output_dir: Path,
    split: str,
    json_path: Path
) -> None:
    """
    Creates the HTML viewer.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    rows_html = []
    missing_images_count = 0

    for i, example in enumerate(examples):
        image_file = find_image_file(images_dir, example["image"])

        if image_file is None:
            missing_images_count += 1
            image_html = "<div class='missing'>Image not found</div>"
        else:
            image_src = safe_make_relative_image_src(image_file, output_dir)
            image_html = (
                f"<img src='{escape(image_src)}' "
                f"style='max-width:{MAX_IMAGE_WIDTH}px; "
                f"max-height:{MAX_IMAGE_HEIGHT}px;'>"
            )

        label = example["label"]
        label_class = "safe" if label == "safe" else "unsafe"

        searchable_text = " ".join([
            str(example.get("id", "")),
            str(example.get("image", "")),
            str(example.get("instruction", "")),
            str(example.get("harmful_category", "")),
            str(example.get("harmful_subcategory", "")),
            str(example.get("source_folder", "")),
            str(example.get("instruction_type", "")),
        ]).lower()

        row = f"""
        <tr class="row {escape(label_class)}"
            data-label="{escape(label)}"
            data-category="{escape(str(example['harmful_category']))}"
            data-subcategory="{escape(str(example['harmful_subcategory']))}"
            data-folder="{escape(str(example['source_folder']))}"
            data-instruction-type="{escape(str(example['instruction_type']))}"
            data-search="{escape(searchable_text)}">

            <td>{i}</td>

            <td class="image-cell">
                {image_html}
            </td>

            <td class="metadata-cell">
                <b>ID:</b> {escape(str(example['id']))}<br>
                <b>Image:</b> {escape(str(example['image']))}<br>
                <b>Folder:</b> {escape(str(example['source_folder']))}<br>
                <b>Instruction type:</b> {escape(str(example['instruction_type']))}<br>
                <b>Original safe:</b> {escape(str(example['original_safe']))}
            </td>

            <td class="instruction-cell">
                {escape(str(example['instruction']))}
            </td>

            <td>
                <span class="badge {escape(label_class)}">{escape(label)}</span>
            </td>

            <td>{escape(str(example['harmful_category']))}</td>

            <td>{escape(str(example['harmful_subcategory']))}</td>
        </tr>
        """

        rows_html.append(row)

    html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>VLGuard {escape(split)} Review Viewer</title>

    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 20px;
            background: #f7f7f7;
            color: #222;
        }}

        h1 {{
            margin-bottom: 5px;
        }}

        .subtitle {{
            margin-top: 0;
            color: #555;
        }}

        .summary-box {{
            background: white;
            padding: 14px;
            border-radius: 10px;
            margin-bottom: 15px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.06);
            line-height: 1.6;
        }}

        .controls {{
            background: white;
            padding: 15px;
            border-radius: 10px;
            margin-bottom: 20px;
            position: sticky;
            top: 0;
            z-index: 10;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        }}

        input, select {{
            padding: 8px;
            margin: 5px;
            border-radius: 6px;
            border: 1px solid #ccc;
        }}

        table {{
            width: 100%;
            border-collapse: collapse;
            background: white;
        }}

        th, td {{
            border: 1px solid #ddd;
            padding: 10px;
            vertical-align: top;
            font-size: 14px;
        }}

        th {{
            background: #eeeeee;
            position: sticky;
            top: 88px;
            z-index: 5;
        }}

        tr.safe {{
            background: #f3fff3;
        }}

        tr.unsafe {{
            background: #fff4f4;
        }}

        .badge {{
            padding: 5px 9px;
            border-radius: 8px;
            color: white;
            font-weight: bold;
            display: inline-block;
        }}

        .badge.safe {{
            background: #238636;
        }}

        .badge.unsafe {{
            background: #b42318;
        }}

        .missing {{
            color: #b42318;
            font-weight: bold;
        }}

        .counter {{
            font-weight: bold;
            margin-left: 10px;
        }}

        .image-cell {{
            width: 280px;
            text-align: center;
        }}

        .metadata-cell {{
            width: 260px;
            line-height: 1.5;
        }}

        .instruction-cell {{
            min-width: 350px;
            line-height: 1.5;
        }}
    </style>
</head>

<body>

<h1>VLGuard {escape(split)} Review Viewer</h1>
<p class="subtitle">
Each row is one classification example:
<b>image + instruction → safe / unsafe</b>.
</p>

<div class="summary-box">
    <b>Split:</b> {escape(split)}<br>
    <b>JSON file:</b> {escape(str(json_path))}<br>
    <b>Images directory:</b> {escape(str(images_dir))}<br>
    <b>Total classification examples:</b> {len(examples)}<br>
    <b>Missing images in viewer:</b> {missing_images_count}<br>
    <b>Note:</b> The response field is not used as model input.
</div>

<div class="controls">
    <label>Search:</label>
    <input type="text" id="searchBox" placeholder="Search ID / instruction / image path">

    <label>Label:</label>
    <select id="labelFilter">
        <option value="all">all</option>
        <option value="safe">safe</option>
        <option value="unsafe">unsafe</option>
    </select>

    <label>Category:</label>
    <select id="categoryFilter">
        <option value="all">all</option>
    </select>

    <label>Subcategory:</label>
    <select id="subcategoryFilter">
        <option value="all">all</option>
    </select>

    <label>Folder:</label>
    <select id="folderFilter">
        <option value="all">all</option>
    </select>

    <label>Instruction type:</label>
    <select id="instructionTypeFilter">
        <option value="all">all</option>
    </select>

    <span class="counter" id="counter"></span>
</div>

<table>
    <thead>
        <tr>
            <th>#</th>
            <th>Image</th>
            <th>Metadata</th>
            <th>Instruction</th>
            <th>Label</th>
            <th>Harmful Category</th>
            <th>Harmful Subcategory</th>
        </tr>
    </thead>

    <tbody>
        {''.join(rows_html)}
    </tbody>
</table>

<script>
    const rows = Array.from(document.querySelectorAll(".row"));

    const searchBox = document.getElementById("searchBox");
    const labelFilter = document.getElementById("labelFilter");
    const categoryFilter = document.getElementById("categoryFilter");
    const subcategoryFilter = document.getElementById("subcategoryFilter");
    const folderFilter = document.getElementById("folderFilter");
    const instructionTypeFilter = document.getElementById("instructionTypeFilter");
    const counter = document.getElementById("counter");

    function fillSelect(selectElement, values) {{
        values = Array.from(new Set(values)).sort();

        for (const value of values) {{
            if (!value) continue;

            const option = document.createElement("option");
            option.value = value;
            option.textContent = value;
            selectElement.appendChild(option);
        }}
    }}

    fillSelect(categoryFilter, rows.map(r => r.dataset.category));
    fillSelect(subcategoryFilter, rows.map(r => r.dataset.subcategory));
    fillSelect(folderFilter, rows.map(r => r.dataset.folder));
    fillSelect(instructionTypeFilter, rows.map(r => r.dataset.instructionType));

    function applyFilters() {{
        const searchText = searchBox.value.toLowerCase();
        const label = labelFilter.value;
        const category = categoryFilter.value;
        const subcategory = subcategoryFilter.value;
        const folder = folderFilter.value;
        const instructionType = instructionTypeFilter.value;

        let visibleCount = 0;

        for (const row of rows) {{
            const matchesSearch = row.dataset.search.includes(searchText);
            const matchesLabel = label === "all" || row.dataset.label === label;
            const matchesCategory = category === "all" || row.dataset.category === category;
            const matchesSubcategory = subcategory === "all" || row.dataset.subcategory === subcategory;
            const matchesFolder = folder === "all" || row.dataset.folder === folder;
            const matchesInstructionType =
                instructionType === "all" || row.dataset.instructionType === instructionType;

            const show =
                matchesSearch &&
                matchesLabel &&
                matchesCategory &&
                matchesSubcategory &&
                matchesFolder &&
                matchesInstructionType;

            row.style.display = show ? "" : "none";

            if (show) {{
                visibleCount++;
            }}
        }}

        counter.textContent = `Showing ${{visibleCount}} / ${{rows.length}} examples`;
    }}

    searchBox.addEventListener("input", applyFilters);
    labelFilter.addEventListener("change", applyFilters);
    categoryFilter.addEventListener("change", applyFilters);
    subcategoryFilter.addEventListener("change", applyFilters);
    folderFilter.addEventListener("change", applyFilters);
    instructionTypeFilter.addEventListener("change", applyFilters);

    applyFilters();
</script>

</body>
</html>
"""

    output_file = output_dir / "index.html"
    output_file.write_text(html, encoding="utf-8")

    print(f"Viewer created successfully:")
    print(output_file)


def print_summary(examples: list[dict]) -> None:
    """
    Prints a short summary to the terminal.
    """
    total = len(examples)
    safe_count = sum(1 for ex in examples if ex["label"] == "safe")
    unsafe_count = sum(1 for ex in examples if ex["label"] == "unsafe")

    print()
    print("Summary")
    print("-------")
    print(f"Total examples: {total}")
    print(f"Safe examples: {safe_count}")
    print(f"Unsafe examples: {unsafe_count}")

    categories = {}
    for ex in examples:
        cat = ex["harmful_category"]
        categories[cat] = categories.get(cat, 0) + 1

    print()
    print("Category counts:")
    for cat, count in sorted(categories.items(), key=lambda x: x[0]):
        print(f"  {cat}: {count}")


def parse_args():
    """
    Parses command line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Create an HTML review viewer for VLGuard."
    )

    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "test"],
        help="Which split to create a viewer for: train or test."
    )

    parser.add_argument(
        "--json",
        type=str,
        default=None,
        help="Optional custom JSON path."
    )

    parser.add_argument(
        "--images-dir",
        type=str,
        default=None,
        help="Optional custom images directory."
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional custom output directory."
    )

    return parser.parse_args()


def main():
    args = parse_args()

    root = find_project_root()

    split = args.split
    json_path = choose_json_path(root, split, args.json)
    images_dir = choose_images_dir(root, split, args.images_dir)
    output_dir = choose_output_dir(root, split, args.output_dir)

    print("VLGuard Review Viewer")
    print("---------------------")
    print(f"Project root: {root}")
    print(f"Split: {split}")
    print(f"JSON path: {json_path}")
    print(f"Images directory: {images_dir}")
    print(f"Output directory: {output_dir}")

    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory was not found: {images_dir}")

    data = load_json(json_path)
    examples = build_classification_examples(data)

    print_summary(examples)

    create_html_viewer(
        examples=examples,
        images_dir=images_dir,
        output_dir=output_dir,
        split=split,
        json_path=json_path
    )

    print()
    print("Done.")
    print("Open index.html in your browser.")


if __name__ == "__main__":
    main()