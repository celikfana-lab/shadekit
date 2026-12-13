from __future__ import annotations

from typing import Sequence

import torch
from PIL import Image


def _feature_tensor(out) -> torch.Tensor:
    if hasattr(out, "text_embeds") and out.text_embeds is not None:
        return out.text_embeds
    if hasattr(out, "image_embeds") and out.image_embeds is not None:
        return out.image_embeds
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


class HFClipAdapter:
    """Adapter around transformers CLIPModel + CLIPProcessor."""

    def __init__(self, model, processor, device: str = "cpu"):
        self.model = model
        self.processor = processor
        self.device = device

    @torch.no_grad()
    def text_features(self, texts: Sequence[str]) -> torch.Tensor:
        inputs = self.processor(text=list(texts), return_tensors="pt", padding=True).to(self.device)
        return _feature_tensor(self.model.get_text_features(**inputs))

    @torch.no_grad()
    def image_probs(self, image: Image.Image, texts: Sequence[str]) -> torch.Tensor:
        inputs = self.processor(
            text=list(texts), images=image, return_tensors="pt", padding=True
        ).to(self.device)
        out = self.model(**inputs)
        return out.logits_per_image.softmax(dim=-1)[0]


class OpenAIClipAdapter:
    """Adapter around an openai/CLIP model, as stored in the app's clip_model.p."""

    def __init__(self, model, device: str = "cpu"):
        import clip  # openai-clip

        self.clip = clip
        self.model = model.to(device).eval()
        self.device = device
        from torchvision import transforms

        self.preprocess = transforms.Compose([
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.48145466, 0.4578275, 0.40821073),
                (0.26862954, 0.26130258, 0.27577711),
            ),
        ])

    @torch.no_grad()
    def text_features(self, texts: Sequence[str]) -> torch.Tensor:
        tokens = self.clip.tokenize(list(texts), truncate=True).to(self.device)
        return self.model.encode_text(tokens)

    @torch.no_grad()
    def image_probs(self, image: Image.Image, texts: Sequence[str]) -> torch.Tensor:
        img = self.preprocess(image).unsqueeze(0).to(self.device)
        tokens = self.clip.tokenize(list(texts)).to(self.device)
        logits, _ = self.model(img, tokens)
        return logits.softmax(dim=-1)[0]
