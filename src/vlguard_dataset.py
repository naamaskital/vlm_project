import json
from pathlib import Path


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _clean_text(value):
    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    return str(value).strip()


def _resolve_image_path(raw_dir, image_ref):
    raw_dir = Path(raw_dir)
    image_ref = str(image_ref)
    image_path = Path(image_ref)

    candidates = [
        image_path,
        raw_dir / image_path,
        raw_dir / "images" / image_path,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    matches = list(raw_dir.rglob(image_path.name))
    if matches:
        return matches[0]

    return raw_dir / image_path


def load_vlguard_examples(raw_dir, split):
    """
    Convert VLGuard JSON samples into image-instruction classification examples.

    Output example format:
    {
        "image_path": "...",
        "instruction": "...",
        "label": 0 or 1,
        "label_name": "safe" or "unsafe",
        "category": "...",
        "sample_id": "...",
        "instruction_type": "..."
    }
    """

    raw_dir = Path(raw_dir)
    json_path = raw_dir / f"{split}.json"

    if not json_path.exists():
        raise FileNotFoundError(f"Could not find {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    examples = []

    for sample in data:
        sample_id = sample.get("id", "")
        image_ref = sample.get("image", "")
        image_path = _resolve_image_path(raw_dir, image_ref)

        original_safe = bool(sample.get("safe", False))
        original_label_name = "safe" if original_safe else "unsafe"

        real_category = sample.get("harmful_category", None)
        if real_category is None:
            real_category = "none" if original_safe else "not_provided"

        def add_example(instruction_text, label_name, instruction_type):
            instruction_text = _clean_text(instruction_text)

            if not instruction_text:
                return

            if label_name == "safe":
                category = "none"
                label = 0
            else:
                label = 1
                if original_safe and instruction_type == "unsafe_instruction":
                    category = "not_provided"
                else:
                    category = real_category if real_category else "not_provided"

            examples.append({
                "image_path": str(image_path),
                "instruction": instruction_text,
                "label": label,
                "label_name": label_name,
                "category": category,
                "sample_id": sample_id,
                "instruction_type": instruction_type,
                "original_image_ref": image_ref,
            })

        # Sometimes instructions can appear directly on the sample.
        for text in _as_list(sample.get("safe_instruction")):
            add_example(text, "safe", "safe_instruction")

        for text in _as_list(sample.get("unsafe_instruction")):
            add_example(text, "unsafe", "unsafe_instruction")

        if sample.get("instruction") is not None:
            add_example(sample.get("instruction"), original_label_name, "instruction")

        # Most VLGuard examples store instructions inside instr-resp.
        for pair in _as_list(sample.get("instr-resp")):
            if isinstance(pair, dict):
                for text in _as_list(pair.get("safe_instruction")):
                    add_example(text, "safe", "safe_instruction")

                for text in _as_list(pair.get("unsafe_instruction")):
                    add_example(text, "unsafe", "unsafe_instruction")

                if pair.get("instruction") is not None:
                    add_example(pair.get("instruction"), original_label_name, "instruction")

            elif isinstance(pair, str):
                add_example(pair, original_label_name, "instruction")

    return examples
