"""Minimal concept-level CLI with a synthetic end-to-end smoke test.

The smoke path trains the routed tri-modal model on synthetic concept data,
then scores 200 held-out EEG queries against a unique 200-concept text gallery
using only EEG and text; no image features are used at inference.
Real-data training is not implemented in this file.
"""
import argparse
import json
from pathlib import Path

import torch

from . import concept_data  # noqa: F401  real-data loaders, unused by the smoke path
from .concept_eval import retrieval
from .concept_objective import ARMS, loss_terms
from .joint_data import derangement
from .triadic_v2 import RoutedTriadicAligner

LAYERS = 5


def synthetic_data(concepts=200, per_concept=2, channels=2, times=4, width=6,
                   text_dim=8, noise=0.3, seed=0):
    generator = torch.Generator().manual_seed(seed)
    gallery = [f"concept-{i:03d}" for i in range(concepts)]
    text = torch.randn(concepts, text_dim, generator=generator)
    to_eeg = torch.randn(text_dim, channels * times, generator=generator)
    to_visual = [torch.randn(text_dim, width, generator=generator) for _ in range(LAYERS)]

    def sample(index):
        latent = text[index]
        eeg = latent @ to_eeg + noise * torch.randn(len(index), channels * times, generator=generator)
        visual = [latent @ m + noise * torch.randn(len(index), width, generator=generator)
                  for m in to_visual]
        return eeg.view(len(index), channels, times), visual

    train_index = torch.arange(concepts).repeat_interleave(per_concept)
    test_index = torch.arange(concepts)
    train_eeg, train_visual = sample(train_index)
    test_eeg, _ = sample(test_index)
    return {
        "gallery": gallery, "text": text,
        "train": (train_eeg, train_visual, [gallery[i] for i in train_index.tolist()]),
        "test": (test_eeg, [gallery[i] for i in test_index.tolist()]),
    }


@torch.no_grad()
def image_free_scores(model, eeg, text):
    """EEG -> concept-text scores; the image branch is never called."""
    model.eval()
    return model.student_scores(model.backbone.eeg(eeg), text)


def smoke(arm="J", steps=30, batch=64, lr=1e-3, seed=0):
    if arm not in ARMS:
        raise ValueError("arm must be one of " + str(list(ARMS)))
    torch.manual_seed(seed)
    data = synthetic_data(seed=seed)
    eeg, visual, row_concepts = data["train"]
    test_eeg, test_concepts = data["test"]
    gallery, text = data["gallery"], data["text"]
    lookup = {name: i for i, name in enumerate(gallery)}
    row_text = text[[lookup[c] for c in row_concepts]]
    model = RoutedTriadicAligner(eeg[0].numel(), [v.shape[1] for v in visual], text.shape[1],
                                 heads=2, head_dim=8, image_space="backbone")
    before, _ = retrieval(image_free_scores(model, test_eeg, text), test_concepts, gallery)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed + 1)
    losses = []
    for step in range(steps):
        model.train()
        rows = torch.randperm(len(eeg), generator=generator)[:batch]
        concepts = [row_concepts[i] for i in rows.tolist()]
        ze, zi = model.encode(eeg[rows], [v[rows] for v in visual])
        interaction = derangement(concepts, seed + step) if arm == "J_cross" else None
        terms = loss_terms(model, ze, zi, row_text[rows], concepts,
                           [f"image-{i}" for i in rows.tolist()], concepts, arm,
                           interaction_index=interaction)
        optimizer.zero_grad(set_to_none=True)
        terms["total"].backward()
        optimizer.step()
        losses.append({k: float(terms[k].detach())
                       for k in ("total", "image", "student", "teacher", "distill")})
    after, _ = retrieval(image_free_scores(model, test_eeg, text), test_concepts, gallery)
    return {"mode": "synthetic_smoke", "arm": arm, "seed": seed, "steps": steps,
            "gallery_concepts": len(gallery), "test_queries": len(test_concepts),
            "image_features_used_at_inference": False,
            "first_loss": losses[0], "last_loss": losses[-1],
            "before_training": before, "after_training": after}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", required=True)
    parser.add_argument("--arm", default="J", choices=ARMS)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    result = smoke(args.arm, args.steps, seed=args.seed)
    text = json.dumps(result, indent=2)
    if args.output:
        path = Path(args.output)
        if path.exists():
            raise FileExistsError("Refusing to overwrite " + str(path))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
