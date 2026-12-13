from __future__ import annotations

import random
from typing import Callable, Sequence

import torch

FILTER_NOUNS = {
    "image",
    "photo",
    "white",
    "new",
    "black",
    "design",
    "painting",
}


def nouns_from_caption(caption: str, tagger: Callable | None = None) -> list[str]:
    """Mirror the app's tag extraction: skip the 3-word prompt prefix, keep NN."""
    if tagger is None:
        from nltk import pos_tag

        tagger = pos_tag
    tokens = caption.split()[3:]
    tagged = tagger(tokens)
    nouns = [word for word, tag in tagged if tag.startswith("NN")]
    return [n for n in nouns if n not in FILTER_NOUNS]


def select_target_from_embeddings(
    concept_emb: torch.Tensor,
    candidate_embs: torch.Tensor,
    candidates: Sequence[str],
    seed: int = 678121,
    rank_slice: tuple[int, int] = (4, 10),
) -> str:
    """CLIP nearest-neighbour choice from ranks 5..10 (the app's heuristic)."""
    candidate_embs = torch.as_tensor(candidate_embs, dtype=concept_emb.dtype, device=concept_emb.device)
    c = concept_emb / concept_emb.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    e = candidate_embs / candidate_embs.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    sims = (c @ e.T).reshape(-1)
    order = sims.argsort(descending=True)
    lo, hi = rank_slice
    ranked = order[lo:hi]
    if ranked.numel() == 0:
        ranked = order[:1]
    pool = [candidates[int(i)] for i in ranked]
    random.seed(seed)
    return random.choice(pool)


@torch.no_grad()
def choose_target(
    concept: str,
    candidates: Sequence[str],
    clip_adapter,
    seed: int = 678121,
    table=None,
    candidate_embs=None,
) -> str:
    if table is not None:
        mapped = table.lookup(concept)
        if mapped:
            return mapped
    if candidate_embs is None:
        texts = [concept, *candidates]
        embs = clip_adapter.text_features(texts)
        return select_target_from_embeddings(embs[0:1], embs[1:], candidates, seed=seed)
    concept_emb = clip_adapter.text_features([concept])
    return select_target_from_embeddings(concept_emb, torch.as_tensor(candidate_embs), candidates, seed=seed)


@torch.no_grad()
def rank_concepts(image, concepts: Sequence[str], clip_adapter) -> list[str]:
    prompts = [f"a photo of {c}" for c in concepts]
    probs = clip_adapter.image_probs(image, prompts)
    order = probs.argsort(descending=True)
    return [concepts[int(i)] for i in order]


@torch.no_grad()
def caption_image(image, blip_model, blip_processor, device: str = "cpu", prefix: str = "a photography of") -> str:
    inputs = blip_processor(images=image, text=prefix, return_tensors="pt").to(device)
    out = blip_model.generate(**inputs)
    return blip_processor.decode(out[0], skip_special_tokens=True)


def detect_source_concept(
    image,
    blip_model,
    blip_processor,
    clip_adapter,
    device: str = "cpu",
) -> str:
    caption = caption_image(image, blip_model, blip_processor, device)
    nouns = nouns_from_caption(caption)
    if not nouns:
        return "painting"
    if len(nouns) == 1:
        return nouns[0]
    return rank_concepts(image, nouns, clip_adapter)[0]
