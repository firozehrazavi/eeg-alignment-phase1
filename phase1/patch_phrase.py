"""Small CPU-testable 06b-preserving patch/phrase experiment (NOT a claimed SOTA).

Usage assumes a verified, already-loaded historical 06b Aligner, plus *separately*
verified training-only spatial patch and encoded phrase features. Image and text
encoders stay frozen; this module does NOT download or generate those features.

The pairwise and triadic arms instantiate the exact same parameters. Their sole
controlled difference is additive EEG-patch / EEG-phrase versus multiplicative
EEG-conditioned EEG*patch*phrase matching. The latter is an experimental
hypothesis, not an established novel mechanism. Text inference needs only EEG
and a candidate-caption embedding matrix (no image encoder or image gallery).
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

from .core import positive_mask
from .models import Aligner, EMB


def _check(x, ndim, width, name):
    if not torch.is_tensor(x) or x.ndim != ndim or x.shape[-1] != width or not all(x.shape):
        raise ValueError(f'{name}: invalid shape')
    if not torch.isfinite(x).all():
        raise ValueError(f'{name}: nonfinite values')


def _nce(scores, query_ids, candidate_ids):
    """Identity-aware symmetric NCE; duplicate caption strings are positives."""
    if scores.shape != (len(query_ids), len(candidate_ids)) or not torch.isfinite(scores).all():
        raise ValueError('Invalid identity score matrix')
    pos = positive_mask(query_ids, candidate_ids, scores.device)
    if not pos.any(0).all() or not pos.any(1).all():
        raise ValueError('Each row and column needs an exact identity positive')
    picked = scores.masked_fill(~pos, -torch.inf)
    return (scores.logsumexp(1).sub(picked.logsumexp(1)).mean() +
            scores.logsumexp(0).sub(picked.logsumexp(0)).mean()) / 2


class PatchPhraseAligner(nn.Module):
    """Frozen historical EEG/Image backbone + one trainable EEG residual adapter.

    Baseline image scores are exactly unchanged at initialization in eval mode.
    Spatial patch and phrase features MUST be from a consistent *frozen* encoder
    with independently verified training row IDs; dimensions need not match.
    """

    def __init__(self, backbone: Aligner, patch_dim: int, text_dim: int,
                 rank: int = 64):
        super().__init__()
        if not isinstance(backbone, Aligner) or min(patch_dim, text_dim, rank) < 1:
            raise ValueError('Need historical Aligner and positive feature sizes')
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()
        self.patch_dim, self.text_dim, self.rank = patch_dim, text_dim, rank
        self.eeg_residual = nn.Sequential(
            nn.Linear(EMB, rank, bias=False), nn.Linear(rank, EMB, bias=False))
        nn.init.zeros_(self.eeg_residual[-1].weight)
        self.eeg_query = nn.Linear(EMB, rank)
        self.patch_project = nn.Linear(patch_dim, rank, bias=False)
        self.phrase_project = nn.Linear(text_dim, rank, bias=False)
        self.eeg_caption = nn.Linear(EMB, rank)
        self.text_caption = nn.Linear(text_dim, rank)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1. / 0.07)))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()  # prevent frozen 06b dropout, even in training
        return self

    def _eeg(self, eeg):
        if not torch.is_tensor(eeg) or eeg.ndim < 2 or not len(eeg):
            raise ValueError('EEG must be a nonempty batch')
        if not torch.isfinite(eeg).all():
            raise ValueError('Nonfinite EEG')
        with torch.no_grad():
            old = self.backbone.eeg(eeg).float()
        adapted = F.normalize(old + self.eeg_residual(old), dim=-1)
        return adapted, F.normalize(old, dim=-1)

    def _text_from_embedding(self, ze, candidate_captions):
        q = F.normalize(self.eeg_caption(ze), dim=-1)
        t = F.normalize(self.text_caption(candidate_captions.detach()), dim=-1)
        return self.logit_scale.exp().clamp(max=100) * q @ t.T

    def text_scores(self, eeg, candidate_captions):
        """Image-free EEG->caption *retrieval*, NOT free-form generation."""
        _check(candidate_captions, 2, self.text_dim, 'candidate captions')
        ze, _ = self._eeg(eeg)
        return self._text_from_embedding(ze, candidate_captions)

    def _image_from_embedding(self, ze, original_visual_layers):
        with torch.no_grad():
            zi = self.backbone.img([v.detach() for v in original_visual_layers])
        return self.backbone.scale().detach() * ze @ F.normalize(zi.float(), dim=-1).T

    def image_scores(self, eeg, original_visual_layers):
        """Historical 06b image route; never called in text_scores."""
        ze, _ = self._eeg(eeg)
        return self._image_from_embedding(ze, original_visual_layers)

    @staticmethod
    def _pool(q, tokens, mask, name):
        if mask is not None:
            if (mask.dtype != torch.bool or mask.ndim != 2 or mask.shape != tokens.shape[:2]
                    or not mask.any(1).all()):
                raise ValueError(f'{name}: invalid nonempty boolean mask')
        # Query-dependent candidate token selection; no global mean pooling.
        weights = torch.einsum('br,nkr->bnk', q, tokens) * 4.0
        if mask is not None:
            weights = weights.masked_fill(~mask.unsqueeze(0), torch.finfo(weights.dtype).min)
        attn = weights.softmax(-1)
        return torch.einsum('bnk,nkr->bnr', attn, tokens)

    def _ground_from_embedding(self, ze, patches, phrases, mode,
                               patch_mask, phrase_mask):
        q = F.normalize(self.eeg_query(ze), dim=-1)
        p = F.normalize(self.patch_project(patches.detach()), dim=-1)
        t = F.normalize(self.phrase_project(phrases.detach()), dim=-1)
        vp = self._pool(q, p, patch_mask, 'patch')
        vt = self._pool(q, t, phrase_mask, 'phrase')
        if mode == 'pairwise':
            score = 0.5 * ((q[:, None, :] * vp).sum(-1) +
                           (q[:, None, :] * vt).sum(-1))
        else:
            score = (q[:, None, :] * vp * vt).sum(-1) * math.sqrt(self.rank)
        return self.logit_scale.exp().clamp(max=100) * score

    def grounding_scores(self, eeg, patches, phrases, *, mode='triadic',
                         patch_mask=None, phrase_mask=None):
        """[B,N] candidates: patch & phrase *of same training image* per column.

        'pairwise' has identical parameter count and EEG-conditioned attention.
        The 'triadic' arm alone adds a nonseparable three-way interaction.
        """
        if mode not in ('pairwise', 'triadic'):
            raise ValueError('Unknown arm')
        _check(patches, 3, self.patch_dim, 'patches')
        _check(phrases, 3, self.text_dim, 'phrases')
        if len(patches) != len(phrases):
            raise ValueError('Patch/phrase candidate row mismatch')
        ze, _ = self._eeg(eeg)
        return self._ground_from_embedding(ze, patches, phrases, mode,
                                           patch_mask, phrase_mask)

    def loss_terms(self, eeg, original_visual_layers, patches, phrases,
                   captions, image_ids, caption_ids, *, mode='triadic',
                   patch_mask=None, phrase_mask=None,
                   image_weight=1., text_weight=1., grounding_weight=0.1,
                   retention_weight=1.):
        """Same objective, optimizer parameters and schedule for both arms.

        Caller MUST independently prove training-only provenance. This method
        only validates batch alignment; it cannot authenticate external caches.
        """
        n = len(image_ids)
        if len(eeg) != n or len(caption_ids) != n or n < 2:
            raise ValueError('Unaligned or too-small training batch')
        if (len(original_visual_layers) != len(self.backbone.img.proj)
                or any(len(v) != n for v in original_visual_layers)
                or len(patches) != n or len(phrases) != n or len(captions) != n):
            raise ValueError('Unaligned EEG/image/phrase/caption rows')
        for weight in (image_weight, text_weight, grounding_weight, retention_weight):
            if not math.isfinite(weight) or weight < 0:
                raise ValueError('Loss weights must be finite nonnegative')
        _check(captions, 2, self.text_dim, 'caption targets')
        _check(patches, 3, self.patch_dim, 'patches')
        _check(phrases, 3, self.text_dim, 'phrases')
        if mode not in ('pairwise', 'triadic'):
            raise ValueError('Unknown arm')
        ze, historical = self._eeg(eeg)  # ONE frozen EEG forward per batch
        image = _nce(self._image_from_embedding(ze, original_visual_layers),
                     image_ids, image_ids)
        text = _nce(self._text_from_embedding(ze, captions),
                    caption_ids, caption_ids)
        grounding = _nce(self._ground_from_embedding(
            ze, patches, phrases, mode, patch_mask, phrase_mask),
            image_ids, image_ids)
        retention = (1. - (ze * historical).sum(-1)).mean().clamp_min(0.)
        total = (image_weight * image + text_weight * text +
                 grounding_weight * grounding + retention_weight * retention)
        if not torch.isfinite(total):
            raise ValueError('Nonfinite loss')
        return dict(total=total, image=image, text=text, grounding=grounding,
                    retention=retention)
