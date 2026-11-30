"""CPU-only, untrained EEG-conditioned patch/phrase alignment.

No data loading; DO NOT RUN ON HISTORICAL CACHE until provenance gate passes.
Frozen historical 06b image retrieval remains untouched. Patch/phrase vectors
are pre-extracted TRAIN-only inputs; no features are inferred from row counts.
"""
from __future__ import annotations
import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .models import EMB


def _check_matrix(name: str, value: Tensor, width: int | None = None) -> None:
    if not isinstance(value, Tensor) or value.ndim != 2 or value.shape[0] < 1:
        raise ValueError(f"{name}: expected nonempty 2D tensor")
    if width is not None and value.shape[-1] != width:
        raise ValueError(f"{name}: wrong embedding width")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name}: nonfinite values")


def _check_tokens(name: str, tokens: Tensor, width: int, mask: Tensor | None) -> Tensor:
    if (not isinstance(tokens, Tensor) or tokens.ndim != 3 or
            tokens.shape[0] < 1 or tokens.shape[1] < 1 or tokens.shape[2] != width):
        raise ValueError(f"{name}: expected [candidates,tokens,width]")
    if not bool(torch.isfinite(tokens).all()):
        raise ValueError(f"{name}: nonfinite tokens")
    if mask is None:
        mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
    if (not isinstance(mask, Tensor) or mask.dtype != torch.bool or
            tuple(mask.shape) != tuple(tokens.shape[:2]) or mask.device != tokens.device or
            not bool(mask.any(dim=-1).all())):
        raise ValueError(f"{name}: each candidate must contain a valid token")
    return mask


def positive_mass_loss(scores: Tensor, query_ids: list[str], gallery_ids: list[str]) -> Tensor:
    """One-way exact-text contrastive loss: repeated captions are all positives."""
    _check_matrix("scores", scores)
    if scores.shape != (len(query_ids), len(gallery_ids)):
        raise ValueError("score and identity dimensions disagree")
    if any(not isinstance(s, str) or not s for s in [*query_ids, *gallery_ids]):
        raise ValueError("caption identities must be nonempty strings")
    positives = torch.tensor([[q == g for g in gallery_ids] for q in query_ids],
                             device=scores.device, dtype=torch.bool)
    if not bool(positives.any(dim=1).all()):
        raise ValueError("every query needs a caption positive")
    return (torch.logsumexp(scores, dim=-1) -
            torch.logsumexp(scores.masked_fill(~positives, -torch.inf), dim=-1)).mean()


class GuardedPatchPhrase(nn.Module):
    """Frozen 06b + train-only EEG-conditioned spatial patch/phrase objective."""

    def __init__(self, frozen_06b: nn.Module, *, patch_dim: int, text_dim: int,
                 rank: int = 64, interaction_alpha: float = 1.0):
        super().__init__()
        if min(patch_dim, text_dim, rank) < 1 or not math.isfinite(interaction_alpha) or interaction_alpha <= 0:
            raise ValueError("invalid dimensions or interaction_alpha")
        self.base = frozen_06b
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.base.eval()
        self.text_dim, self.patch_dim, self.rank = text_dim, patch_dim, rank
        self.interaction_alpha = interaction_alpha
        self.eeg_adapter = nn.Linear(EMB, EMB, bias=False)
        nn.init.zeros_(self.eeg_adapter.weight)
        self.query = nn.Linear(EMB, rank)
        self.patch = nn.Linear(patch_dim, rank)
        self.phrase = nn.Linear(text_dim, rank)
        self.caption_eeg = nn.Linear(EMB, rank)
        self.caption_text = nn.Linear(text_dim, rank)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / .07)))

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        return self

    def _eeg(self, eeg: Tensor) -> tuple[Tensor, Tensor]:
        if not isinstance(eeg, Tensor) or eeg.ndim < 2 or eeg.shape[0] < 1:
            raise ValueError("invalid EEG")
        with torch.no_grad():
            original = self.base.eeg(eeg)
        _check_matrix("frozen EEG", original, EMB)
        return original, original + self.eeg_adapter(original)

    def image_scores(self, eeg: Tensor, visual_layers: list[Tensor]) -> Tensor:
        """Original frozen 06b image score; adapter/text never touch this path."""
        with torch.no_grad():
            ze = self.base.eeg(eeg)
            zi = self.base.img(visual_layers)
            return self.base.scale() * (F.normalize(ze.float(), dim=-1) @
                                        F.normalize(zi.float(), dim=-1).T)

    def text_scores(self, eeg: Tensor, captions: Tensor) -> Tensor:
        """EEG->caption inference: EEG and candidate texts ONLY, no images."""
        _check_matrix("caption vectors", captions, self.text_dim)
        _, adapted = self._eeg(eeg)
        q = F.normalize(self.caption_eeg(adapted), dim=-1)
        t = F.normalize(self.caption_text(captions.detach()), dim=-1)
        return self.logit_scale.exp().clamp(max=100) * q @ t.T

    def grounding_scores(self, eeg: Tensor, image_patches: Tensor,
                         caption_phrases: Tensor, *, patch_mask: Tensor | None = None,
                         phrase_mask: Tensor | None = None, triadic: bool = True) -> Tensor:
        """Joint (eeg,patch,phrase) score; two arms use SAME parameters."""
        pm = _check_tokens("image patches", image_patches, self.patch_dim, patch_mask)
        tm = _check_tokens("caption phrases", caption_phrases, self.text_dim, phrase_mask)
        if image_patches.shape[0] != caption_phrases.shape[0]:
            raise ValueError("image/phrase candidate count mismatch")
        _, adapted = self._eeg(eeg)
        e = F.normalize(self.query(adapted), dim=-1)
        p = F.normalize(self.patch(image_patches.detach()), dim=-1)
        t = F.normalize(self.phrase(caption_phrases.detach()), dim=-1)
        pa = torch.einsum('br,kpr->bkp', e, p).masked_fill(~pm[None], -torch.inf)
        ta = torch.einsum('br,kqr->bkq', e, t).masked_fill(~tm[None], -torch.inf)
        pc = torch.einsum('bkp,kpr->bkr', pa.softmax(-1), p)
        tc = torch.einsum('bkq,kqr->bkr', ta.softmax(-1), t)
        scores = torch.einsum('br,bkr->bk', e, pc) + torch.einsum('br,bkr->bk', e, tc)
        if triadic:
            scores = scores + self.interaction_alpha * (e[:, None] * pc * tc).sum(dim=-1)
        return self.logit_scale.exp().clamp(max=100) * scores

    def loss_terms(self, eeg: Tensor, image_patches: Tensor, caption_phrases: Tensor,
                   caption_vectors: Tensor, *, image_ids: list[str], caption_ids: list[str],
                   triadic: bool, grounding_weight: float = 0.1,
                   patch_mask: Tensor | None = None,
                   phrase_mask: Tensor | None = None) -> dict[str, Tensor]:
        """Training: image identity grounding + direct duplicate-aware text loss."""
        if not math.isfinite(grounding_weight) or grounding_weight < 0:
            raise ValueError("grounding_weight must be nonnegative")
        b, n = eeg.shape[0], image_patches.shape[0]
        if b != n or n != caption_vectors.shape[0] or len(image_ids) != n or len(caption_ids) != n:
            raise ValueError("matched batch: EEG/image/phrase/caption rows required")
        direct = positive_mass_loss(self.text_scores(eeg, caption_vectors),
                                    caption_ids, caption_ids)
        joint = self.grounding_scores(eeg, image_patches, caption_phrases,
                                     patch_mask=patch_mask, phrase_mask=phrase_mask,
                                     triadic=triadic)
        grounding = positive_mass_loss(joint, image_ids, image_ids)
        total = direct + grounding_weight * grounding
        if not bool(torch.isfinite(total)):
            raise ValueError("nonfinite loss")
        return {"total": total, "direct_caption": direct, "grounding": grounding}
