"""Multi-head, sample-routed triadic scorer for EEG-image-text alignment.

The 06b Aligner backbone is preserved. The teacher combines both pairwise
relations with a sample-conditioned multi-head third-order interaction.
The student remains a direct EEG-to-caption scorer and never consumes images.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

from .models import Aligner, EMB


def _matrix(x, width, name):
    if not torch.is_tensor(x) or x.ndim != 2 or x.shape[1] != width or len(x) == 0:
        raise ValueError(f"Invalid {name} shape")
    if not torch.isfinite(x).all():
        raise ValueError(f"Nonfinite {name}")


class RoutedTriadicAligner(nn.Module):
    """Sample-routed multi-head triadic teacher with an image-free text student.

    For each EEG-image pair, a routing network predicts head weights. Each head
    contributes a low-rank third-order score between the paired EEG/image
    representation and every candidate caption. A direct EEG-caption student
    is trained alongside the teacher and can be used without image features.
    """
    def __init__(self, n_in, dims, text_dim, heads=4, head_dim=16,
                 init_logits=None, temperature=2.0, gamma=1.0):
        super().__init__()
        if heads < 1 or head_dim < 1 or text_dim < 1 or n_in < 1:
            raise ValueError("All model dimensions must be positive")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        if not math.isfinite(gamma) or gamma < 0:
            raise ValueError("gamma must be nonnegative and finite")
        self.n_in, self.dims, self.text_dim = n_in, list(dims), text_dim
        self.heads, self.head_dim = heads, head_dim
        self.width = heads * head_dim
        self.temperature, self.gamma = float(temperature), float(gamma)
        self.backbone = Aligner(n_in, self.dims, init_logits)
        self.proj_eeg = nn.Linear(EMB, self.width, bias=False)
        self.proj_image = nn.Linear(EMB, self.width, bias=False)
        self.proj_text = nn.Linear(text_dim, self.width, bias=False)
        hidden = max(32, self.width // 2)
        self.router = nn.Sequential(
            nn.Linear(4 * self.width, hidden), nn.GELU(),
            nn.Linear(hidden, heads),
        )

    def encode(self, eeg, visuals):
        if eeg.ndim < 2 or not len(eeg) or eeg[0].numel() != self.n_in:
            raise ValueError("EEG input shape mismatch")
        if len(visuals) != len(self.dims):
            raise ValueError("Wrong number of visual layers")
        for value, width in zip(visuals, self.dims):
            _matrix(value, width, "visual feature")
            if len(value) != len(eeg):
                raise ValueError("EEG and visual rows are not aligned")
        return self.backbone.eeg(eeg), self.backbone.img([x.detach() for x in visuals])

    def load_06b_backbone_state(self, state):
        expected = self.backbone.state_dict()
        if not isinstance(state, dict) or set(state) != set(expected):
            raise ValueError("Expected a plain compatible 06b Aligner state_dict")
        for key, value in state.items():
            if not torch.is_tensor(value) or value.shape != expected[key].shape:
                raise ValueError(f"Incompatible 06b tensor: {key}")
        self.backbone.load_state_dict(state, strict=True)

    def _represent(self, ze, zi, text):
        _matrix(ze, EMB, "EEG embedding")
        _matrix(zi, EMB, "image embedding")
        _matrix(text, self.text_dim, "text features")
        batch = len(ze)
        if len(zi) != batch:
            raise ValueError("EEG and image batch sizes differ")
        a = F.normalize(self.proj_eeg(ze.float()).view(batch, self.heads, self.head_dim), dim=-1)
        b = F.normalize(self.proj_image(zi.float()).view(batch, self.heads, self.head_dim), dim=-1)
        c = F.normalize(self.proj_text(text.detach().float()).view(len(text), self.heads, self.head_dim), dim=-1)
        return a, b, c

    def _scale(self):
        return self.backbone.scale()

    def image_scores(self, ze, zi):
        a = F.normalize(self.proj_eeg(ze.float()).view(len(ze), self.heads, self.head_dim), dim=-1)
        b = F.normalize(self.proj_image(zi.float()).view(len(zi), self.heads, self.head_dim), dim=-1)
        return self._scale() * torch.einsum("bhr,nhr->bhn", a, b).mean(dim=1)

    def student_scores(self, ze, text):
        """Image-free EEG-to-caption scores."""
        _matrix(ze, EMB, "EEG embedding")
        _matrix(text, self.text_dim, "text features")
        a = F.normalize(self.proj_eeg(ze.float()).view(len(ze), self.heads, self.head_dim), dim=-1)
        c = F.normalize(self.proj_text(text.detach().float()).view(len(text), self.heads, self.head_dim), dim=-1)
        return self._scale() * torch.einsum("bhr,nhr->bhn", a, c).mean(dim=1)

    def teacher_scores(self, ze, zi, text, interaction_index=None):
        a, b, c = self._represent(ze, zi, text)
        b_interaction = b
        if interaction_index is not None:
            index = torch.as_tensor(interaction_index, dtype=torch.long, device=b.device)
            if index.ndim != 1 or len(index) != len(b):
                raise ValueError("Interaction permutation length mismatch")
            if not torch.equal(index.sort().values, torch.arange(len(b), device=b.device)):
                raise ValueError("Interaction indices must be a complete permutation")
            b_interaction = b.index_select(0, index)
        route_input = torch.cat((
            a.flatten(1), b_interaction.flatten(1),
            (a * b_interaction).flatten(1),
            (a - b_interaction).abs().flatten(1),
        ), dim=1)
        gates = F.softmax(self.router(route_input), dim=1)
        eeg_text = torch.einsum("bhr,nhr->bhn", a, c).mean(dim=1)
        image_text = torch.einsum("bhr,nhr->bhn", b, c).mean(dim=1)
        third_order = torch.einsum("bhr,nhr->bhn", a * b_interaction, c)
        third_order = (gates.unsqueeze(-1) * third_order).sum(dim=1)
        logits = eeg_text + image_text + self.gamma * math.sqrt(self.head_dim) * third_order
        return self._scale() * logits
