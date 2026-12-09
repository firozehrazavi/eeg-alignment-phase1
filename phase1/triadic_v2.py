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
from .triadic_model import symmetric_identity_nce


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
                 init_logits=None, temperature=2.0, gamma=1.0,
                 image_space="projected"):
        super().__init__()
        if heads < 1 or head_dim < 1 or text_dim < 1 or n_in < 1:
            raise ValueError("All model dimensions must be positive")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        if not math.isfinite(gamma) or gamma < 0:
            raise ValueError("gamma must be nonnegative and finite")
        if image_space not in {"projected", "backbone"}:
            raise ValueError("image_space must be 'projected' or 'backbone'")
        self.n_in, self.dims, self.text_dim = n_in, list(dims), text_dim
        self.heads, self.head_dim = heads, head_dim
        self.width = heads * head_dim
        self.rank = self.width
        self.temperature, self.gamma = float(temperature), float(gamma)
        self.image_space = image_space
        self.backbone = Aligner(n_in, self.dims, init_logits)
        if image_space == "backbone":
            self.text_log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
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

    def scale(self):
        return self.backbone.scale()

    def text_scale(self):
        """Text logits keep the 06b scale unless the image route is the 06b space."""
        if self.image_space == "backbone":
            return self.text_log_scale.exp().clamp(max=100)
        return self.backbone.scale()

    def image_scores(self, ze, zi):
        if self.image_space == "backbone":
            _matrix(ze, EMB, "EEG embedding")
            _matrix(zi, EMB, "image embedding")
            return self.scale() * (F.normalize(ze.float(), dim=-1)
                                   @ F.normalize(zi.float(), dim=-1).T)
        a = F.normalize(self.proj_eeg(ze.float()).view(len(ze), self.heads, self.head_dim), dim=-1)
        b = F.normalize(self.proj_image(zi.float()).view(len(zi), self.heads, self.head_dim), dim=-1)
        return self.scale() * torch.einsum("bhr,nhr->bhn", a, b).mean(dim=1)

    def student_query(self, ze):
        """Unit EEG query; its dot product with text_keys is the mean head cosine."""
        _matrix(ze, EMB, "EEG embedding")
        a = F.normalize(self.proj_eeg(ze.float()).view(len(ze), self.heads, self.head_dim), dim=-1)
        return a.flatten(1) / math.sqrt(self.heads)

    def text_keys(self, text):
        _matrix(text, self.text_dim, "text features")
        c = F.normalize(self.proj_text(text.detach().float()).view(len(text), self.heads, self.head_dim), dim=-1)
        return c.flatten(1) / math.sqrt(self.heads)

    def student_scores(self, ze, text):
        """Image-free EEG-to-text scores; no image representation is accepted."""
        return self.text_scale() * (self.student_query(ze) @ self.text_keys(text).T)

    def representations(self, ze, zi, text):
        """Pooled normalized representations for diagnostics only."""
        a, b, c = self._represent(ze, zi, text)
        return (F.normalize(a.flatten(1), dim=-1),
                F.normalize(b.flatten(1), dim=-1),
                F.normalize(c.flatten(1), dim=-1))

    @staticmethod
    def _collapse_duplicate_mass(probabilities, caption_ids):
        if caption_ids is None:
            return probabilities
        if len(caption_ids) != probabilities.shape[1]:
            raise ValueError("Caption IDs must match candidate rows")
        groups = {}
        for j, caption_id in enumerate(caption_ids):
            groups.setdefault(caption_id, []).append(j)
        result = probabilities.clone()
        for positions in groups.values():
            if len(positions) > 1:
                result[:, positions] = result[:, positions].sum(1, keepdim=True) / len(positions)
        return result

    def loss_terms(self, ze, zi, text, image_ids, caption_ids,
                   lambda_et=0.1, lambda_teacher=0.1, lambda_kd=0.1,
                   interaction_index=None, use_teacher=True, use_kd=True):
        weights = (lambda_et, lambda_teacher, lambda_kd)
        if any(not math.isfinite(w) or w < 0 for w in weights):
            raise ValueError("Loss weights must be finite and nonnegative")
        if len(image_ids) != len(ze) or len(caption_ids) != len(ze):
            raise ValueError("Training identities must align with EEG rows")
        if len(zi) != len(image_ids) or len(text) != len(caption_ids):
            raise ValueError("Candidate features and identities must align")
        image_logits = self.image_scores(ze, zi)
        student_logits = self.student_scores(ze, text)
        image_loss = symmetric_identity_nce(image_logits, image_ids, image_ids)
        student_loss = symmetric_identity_nce(student_logits, caption_ids, caption_ids)
        zero = image_loss.new_zeros(())
        teacher_loss, kd_loss, teacher_logits = zero, zero, None
        if use_teacher or use_kd:
            teacher_logits = self.teacher_scores(ze, zi, text, interaction_index)
            if use_teacher:
                teacher_loss = symmetric_identity_nce(teacher_logits, caption_ids, caption_ids)
            if use_kd:
                target = F.softmax(teacher_logits.detach() / self.temperature, dim=1)
                target = self._collapse_duplicate_mass(target, caption_ids)
                kd_loss = F.kl_div(
                    F.log_softmax(student_logits / self.temperature, dim=1),
                    target, reduction="batchmean"
                ) * self.temperature ** 2
        total = image_loss + lambda_et * student_loss
        if use_teacher:
            total = total + lambda_teacher * teacher_loss
        if use_kd:
            total = total + lambda_kd * kd_loss
        if not torch.isfinite(total):
            raise ValueError("Nonfinite routed triadic objective")
        return {"total": total, "image": image_loss, "student": student_loss,
                "teacher": teacher_loss, "distill": kd_loss,
                "image_logits": image_logits, "student_logits": student_logits,
                "teacher_logits": teacher_logits}

    def teacher_components(self, ze, zi, text, interaction_index=None):
        """Unscaled EEG-text, image-text and routed third-order teacher terms."""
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
        return {
            "eeg_text": eeg_text,
            "image_text": image_text,
            "third_order": math.sqrt(self.head_dim) * third_order,
            "gates": gates,
        }

    def teacher_scores(self, ze, zi, text, interaction_index=None):
        parts = self.teacher_components(ze, zi, text, interaction_index)
        logits = parts["eeg_text"] + parts["image_text"] + self.gamma * parts["third_order"]
        return self.text_scale() * logits
