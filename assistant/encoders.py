"""Shared inference backends. Both return L2-normalized float32 rows."""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoModel, AutoTokenizer, SiglipImageProcessor, SiglipModel

IMAGE_MODEL = "google/siglip2-base-patch16-224"
TEXT_MODEL = "intfloat/multilingual-e5-small"
REVISIONS = {
    IMAGE_MODEL: "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
    TEXT_MODEL: "614241f622f53c4eeff9890bdc4f31cfecc418b3",
}
DEVICE = os.getenv("MM_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")


def load(cls, name):
    if os.getenv("MM_MODELS"):
        return cls.from_pretrained(Path(os.environ["MM_MODELS"]) / name, local_files_only=True)
    return cls.from_pretrained(name, revision=REVISIONS[name])


def batches(items, size=32):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def normalized(tensor):
    return torch.nn.functional.normalize(tensor.float(), dim=-1).cpu().numpy()


def read_rgb(source):
    with Image.open(source) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


class Vision:
    def __init__(self):
        self.processor = load(SiglipImageProcessor, IMAGE_MODEL)
        self.tokenizer = load(AutoTokenizer, IMAGE_MODEL)
        self.model = load(SiglipModel, IMAGE_MODEL).eval().to(DEVICE)

    @torch.inference_mode()
    def images(self, images):
        pixels = self.processor(images=images, return_tensors="pt").pixel_values
        return normalized(self.model.get_image_features(pixel_values=pixels.to(DEVICE)))

    @torch.inference_mode()
    def texts(self, texts):
        result = []
        for batch in batches(texts):
            ids = self.tokenizer([t.lower().strip() for t in batch], padding="max_length",
                                 max_length=64, truncation=True, return_tensors="pt").input_ids
            result.append(normalized(self.model.get_text_features(input_ids=ids.to(DEVICE))))
        return np.concatenate(result)


class Language:
    def __init__(self):
        self.tokenizer = load(AutoTokenizer, TEXT_MODEL)
        self.model = load(AutoModel, TEXT_MODEL).eval().to(DEVICE)

    @torch.inference_mode()
    def texts(self, texts, *, query=False):
        result = []
        prefix = "query: " if query else "passage: "
        for batch in batches(texts):
            inputs = self.tokenizer([prefix + t for t in batch], padding=True,
                                    max_length=512, truncation=True, return_tensors="pt").to(DEVICE)
            hidden = self.model(**inputs).last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1)
            result.append(normalized((hidden * mask).sum(1) / mask.sum(1)))
        return np.concatenate(result)


@lru_cache(maxsize=2)
def encoder(kind):
    return {"paper": Language, "image": Vision}[kind]()
