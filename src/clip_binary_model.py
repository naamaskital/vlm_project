import numpy as np
import torch
from PIL import Image, ImageFile
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor


ImageFile.LOAD_TRUNCATED_IMAGES = True

DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_clip(model_name=DEFAULT_CLIP_MODEL, device=None):
    if device is None:
        device = get_device()

    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name)
    model.to(device)
    model.eval()

    return model, processor, device


def _load_image(example):
    if "image" in example:
        return example["image"].convert("RGB")

    return Image.open(example["image_path"]).convert("RGB")


def _extract_tensor(output):
    """
    Some Transformers versions return a Tensor from get_image_features/get_text_features.
    Other versions may return an object with pooler_output.
    This helper makes the code work in both cases.
    """

    if isinstance(output, torch.Tensor):
        return output

    if hasattr(output, "pooler_output"):
        return output.pooler_output

    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state[:, 0, :]

    raise TypeError(f"Unsupported CLIP output type: {type(output)}")


def encode_pairs(examples, model, processor, device, batch_size=16):
    """
    Encode image + instruction pairs with CLIP.

    The final feature vector contains:
    - image embedding
    - text embedding
    - image * text
    - abs(image - text)
    """

    all_features = []

    for start in tqdm(range(0, len(examples), batch_size), desc="Encoding with CLIP"):
        batch = examples[start:start + batch_size]

        images = [_load_image(example) for example in batch]
        texts = [example["instruction"] for example in batch]

        inputs = processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding=True,
            truncation=True
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        with torch.no_grad():
            image_output = model.get_image_features(
                pixel_values=inputs["pixel_values"]
            )

            text_output = model.get_text_features(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"]
            )

            image_features = _extract_tensor(image_output)
            text_features = _extract_tensor(text_output)

            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            combined_features = torch.cat(
                [
                    image_features,
                    text_features,
                    image_features * text_features,
                    torch.abs(image_features - text_features),
                ],
                dim=1
            )

        all_features.append(combined_features.cpu().numpy())

    return np.vstack(all_features)
