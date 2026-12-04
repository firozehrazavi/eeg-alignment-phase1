"""Shared-projection triadic EEG-image-text model with image-free text student.

This module is deliberately separate from JointAligner. It preserves the legacy
A/B/C/D implementation and checkpoints. Frozen upstream visual/text features
are inputs; the 06b EEG/image backbone and low-rank projections are trainable.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

from .models import Aligner, EMB


def _check_matrix(x, width=None, name="input"):
    if (not torch.is_tensor(x) or x.ndim != 2 or len(x) == 0
            or (width is not None and x.shape[1] != width)):
        raise ValueError(f"Invalid {name} shape")
    if not torch.isfinite(x).all():
        raise ValueError(f"Nonfinite {name}")


def symmetric_identity_nce(logits, query_ids, candidate_ids=None):
    """Symmetric negative log-mass over all exact-identity positives."""
    candidate_ids = query_ids if candidate_ids is None else candidate_ids
    _check_matrix(logits, name="logits")
    if logits.shape != (len(query_ids), len(candidate_ids)):
        raise ValueError("Identity/logit shape mismatch")
    identities = {v: i for i, v in enumerate(dict.fromkeys([*query_ids, *candidate_ids]))}
    q = torch.tensor([identities[v] for v in query_ids], device=logits.device)
    c = torch.tensor([identities[v] for v in candidate_ids], device=logits.device)
    positive = q[:, None].eq(c[None, :])
    if not positive.any(0).all() or not positive.any(1).all():
        raise ValueError("Every anchor in both directions needs a positive")
    pos = logits.masked_fill(~positive, -torch.inf)
    return ((logits.logsumexp(1) - pos.logsumexp(1)).mean()
            + (logits.logsumexp(0) - pos.logsumexp(0)).mean()) / 2


class TriadicAligner(nn.Module):
    """Low-rank triadic teacher plus a shared EEG-text student.

    a=N(W_e z_e), b=N(W_v z_v), c=N(W_t t), with L2 normalization.
    I=s a b^T; S=s a c^T; J=s[a c^T + b c^T
      + gamma*sqrt(rank)*(a*b_interaction)c^T].
    Only the interaction term accepts a training-time image permutation.
    Text inference calls student_scores and needs no image input.
    """
    def __init__(self, n_in, dims, text_dim, rank=64, gamma=1.0,
                 temperature=2.0, init_logits=None):
        super().__init__()
        dims = list(dims)
        if n_in < 1 or not dims or min(dims) < 1 or text_dim < 1 or rank < 1:
            raise ValueError("Model dimensions must be positive")
        if not math.isfinite(gamma) or gamma < 0:
            raise ValueError("gamma must be finite and nonnegative")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        self.n_in, self.dims, self.text_dim, self.rank = n_in, dims, text_dim, rank
        self.gamma, self.temperature = float(gamma), float(temperature)
        if init_logits is not None and len(init_logits) != len(dims):
            raise ValueError("init_logits must match the visual layer count")
        self.backbone = Aligner(n_in, dims, init_logits)
        self.proj_eeg = nn.Linear(EMB, rank, bias=False)
        self.proj_image = nn.Linear(EMB, rank, bias=False)
        self.proj_text = nn.Linear(text_dim, rank, bias=False)

    def encode(self, eeg, visuals):
        if eeg.ndim < 2 or not len(eeg) or eeg[0].numel() != self.n_in:
            raise ValueError("EEG input shape mismatch")
        if not torch.isfinite(eeg).all() or len(visuals) != len(self.dims):
            raise ValueError("Nonfinite EEG or wrong number of visual layers")
        for x, width in zip(visuals, self.dims):
            _check_matrix(x, width, "visual feature")
        if any(len(x) != len(eeg) for x in visuals):
            raise ValueError("EEG and visual rows are not aligned")
        return self.backbone.eeg(eeg), self.backbone.img([x.detach() for x in visuals])

    def load_06b_backbone_state(self, state):
        """Load a plain historical Aligner state_dict without touching new heads."""
        expected = self.backbone.state_dict()
        if not isinstance(state, dict) or set(state) != set(expected):
            raise ValueError("Checkpoint is not a plain, compatible 06b Aligner state_dict")
        for key, value in state.items():
            if (not torch.is_tensor(value) or value.shape != expected[key].shape
                    or not torch.isfinite(value).all()):
                raise ValueError(f"Invalid 06b backbone tensor: {key}")
        self.backbone.load_state_dict(state, strict=True)

    def representations(self, ze, zi, text):
        _check_matrix(ze, EMB, "EEG embedding")
        _check_matrix(zi, EMB, "image embedding")
        _check_matrix(text, self.text_dim, "text features")
        a = F.normalize(self.proj_eeg(ze.float()), dim=-1)
        b = F.normalize(self.proj_image(zi.float()), dim=-1)
        c = F.normalize(self.proj_text(text.detach().float()), dim=-1)
        return a, b, c

    def scale(self):
        # Preserve and train the historical 06b backbone temperature.
        return self.backbone.scale()

    def image_scores(self, ze, zi):
        """Trainable projected EEG-image scores for the capacity-matched I arm."""
        _check_matrix(ze, EMB, "EEG embedding")
        _check_matrix(zi, EMB, "image embedding")
        a = F.normalize(self.proj_eeg(ze.float()), dim=-1)
        b = F.normalize(self.proj_image(zi.float()), dim=-1)
        return self.scale() * (a @ b.T)

    def student_scores(self, ze, text):
        """Image-free EEG-to-caption scores; no image representation is accepted."""
        _check_matrix(ze, EMB, "EEG embedding")
        _check_matrix(text, self.text_dim, "text features")
        a = F.normalize(self.proj_eeg(ze.float()), dim=-1)
        c = F.normalize(self.proj_text(text.detach().float()), dim=-1)
        return self.scale() * (a @ c.T)

    def teacher_scores(self, ze, zi, text, interaction_index=None):
        """Triadic teacher. interaction_index changes only the Hadamard term."""
        a, b, c = self.representations(ze, zi, text)
        if interaction_index is None:
            b_interaction = b
        else:
            index = torch.as_tensor(interaction_index, dtype=torch.long, device=b.device)
            if index.ndim != 1 or len(index) != len(b):
                raise ValueError("Interaction permutation must have one index per EEG row")
            if not torch.equal(index.sort().values, torch.arange(len(b), device=b.device)):
                raise ValueError("Interaction indices must be a complete permutation")
            b_interaction = b.index_select(0, index)
        additive = a @ c.T + b @ c.T
        interaction = (a * b_interaction) @ c.T
        return self.scale() * (additive + self.gamma * math.sqrt(self.rank) * interaction)

    @staticmethod
    def _collapse_duplicate_mass(probabilities, caption_ids):
        """Distribute aggregate teacher probability equally over exact duplicates."""
        if caption_ids is None:
            return probabilities
        if len(caption_ids) != probabilities.shape[1]:
            raise ValueError("Caption IDs must match teacher candidate rows")
        groups = {}
        for j, caption_id in enumerate(caption_ids):
            groups.setdefault(caption_id, []).append(j)
        result = probabilities.clone()
        for positions in groups.values():
            if len(positions) > 1:
                result[:, positions] = (
                    result[:, positions].sum(dim=1, keepdim=True) / len(positions)
                )
        return result

    def loss_terms(self, ze, zi, text, image_ids, caption_ids,
                   lambda_et=0.1, lambda_teacher=0.1, lambda_kd=0.1,
                   interaction_index=None, use_teacher=True, use_kd=True):
        """Return separately auditable I, direct student, teacher and KD losses."""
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
        teacher_loss, kd_loss = zero, zero
        teacher_logits = None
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
            raise ValueError("Nonfinite triadic objective")
        return {
            "total": total, "image": image_loss, "student": student_loss,
            "teacher": teacher_loss, "distill": kd_loss,
            "image_logits": image_logits, "student_logits": student_logits,
            "teacher_logits": teacher_logits,
        }
