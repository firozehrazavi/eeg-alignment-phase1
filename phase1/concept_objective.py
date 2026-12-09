"""Concept-identity objectives for the routed tri-modal teacher and text student.

Text candidates are concept identities. A candidate list may repeat a concept
(for example several prompts per concept); every function below therefore
works on identities, never on row positions. Aggregation uses log-mean-exp,
so exactly duplicated candidate rows never change a concept's probability.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .triadic_model import symmetric_identity_nce

ARMS = ("I", "P", "A", "J", "J_cross", "J_noKD")
ARM_SPEC = {
    "I": dict(student_grad=False, teacher=False, kd=False, gamma=0.0, cross=False),
    "P": dict(student_grad=True, teacher=False, kd=False, gamma=0.0, cross=False),
    "A": dict(student_grad=True, teacher=True, kd=True, gamma=0.0, cross=False),
    "J": dict(student_grad=True, teacher=True, kd=True, gamma=1.0, cross=False),
    "J_cross": dict(student_grad=True, teacher=True, kd=True, gamma=1.0, cross=True),
    "J_noKD": dict(student_grad=True, teacher=True, kd=False, gamma=1.0, cross=False),
}


def concept_index(concepts, gallery, device=None):
    lookup = {concept: index for index, concept in enumerate(gallery)}
    if len(lookup) != len(gallery):
        raise ValueError("Concept gallery must contain unique identities")
    missing = sorted(set(concepts) - set(lookup))
    if missing:
        raise ValueError("Concepts outside the gallery: " + ", ".join(missing[:5]))
    return torch.tensor([lookup[c] for c in concepts], dtype=torch.long, device=device)


def multi_positive_concept_loss(logits, query_concepts, candidate_concepts):
    """Symmetric multi-positive InfoNCE over concept identities.

    Query->candidate: every candidate row of the query's concept is positive.
    Candidate->query: only candidates whose concept occurs among the queries
    are anchors; all queries of that concept are positive.
    """
    if logits.ndim != 2 or logits.shape != (len(query_concepts), len(candidate_concepts)):
        raise ValueError("Concept logits/identity shape mismatch")
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite concept logits")
    names = {v: i for i, v in enumerate(dict.fromkeys([*candidate_concepts, *query_concepts]))}
    q = torch.tensor([names[v] for v in query_concepts], device=logits.device)
    c = torch.tensor([names[v] for v in candidate_concepts], device=logits.device)
    positive = q[:, None].eq(c[None, :])
    if not positive.any(1).all():
        raise ValueError("Every query concept needs a text candidate")
    pos = logits.masked_fill(~positive, -torch.inf)
    forward = (logits.logsumexp(1) - pos.logsumexp(1)).mean()
    anchors = positive.any(0)
    backward = (logits[:, anchors].logsumexp(0) - pos[:, anchors].logsumexp(0)).mean()
    return (forward + backward) / 2


def concept_log_probs(logits, candidate_concepts, gallery, temperature=1.0):
    """Log probability per gallery concept using log-mean-exp over its rows."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    if logits.ndim != 2 or logits.shape[1] != len(candidate_concepts):
        raise ValueError("Candidate identities must match logit columns")
    index = concept_index(candidate_concepts, gallery, logits.device)
    membership = F.one_hot(index, num_classes=len(gallery)).to(logits.dtype if logits.is_floating_point() else torch.float32)
    counts = membership.sum(0)
    if (counts == 0).any():
        raise ValueError("Every gallery concept needs at least one candidate row")
    scaled = logits.float() / temperature
    membership = membership.float()
    shift = scaled.max(dim=1, keepdim=True).values.detach()
    mass = (scaled - shift).exp() @ membership
    grouped = (mass / counts.float()).log() + shift
    return grouped.log_softmax(dim=1)


def concept_distillation(teacher_logits, student_logits, teacher_concepts,
                         student_concepts, gallery, temperature):
    """KL(teacher || student) between concept distributions, Hinton-scaled."""
    if len(teacher_logits) != len(student_logits):
        raise ValueError("Teacher and student must score the same queries")
    target = concept_log_probs(teacher_logits.detach(), teacher_concepts, gallery, temperature)
    predicted = concept_log_probs(student_logits, student_concepts, gallery, temperature)
    loss = F.kl_div(predicted, target, reduction="batchmean", log_target=True)
    return loss * temperature ** 2


def loss_terms(model, ze, zi, text, row_concepts, image_ids, candidate_concepts,
               arm, lambda_text=1.0, lambda_teacher=0.5, lambda_kd=1.0,
               interaction_index=None):
    """Matched objective for one arm; every component is returned for audit."""
    if arm not in ARM_SPEC:
        raise ValueError("Unknown arm: " + str(arm))
    for name, weight in (("text", lambda_text), ("teacher", lambda_teacher), ("kd", lambda_kd)):
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"lambda_{name} must be finite and nonnegative")
    spec = ARM_SPEC[arm]
    if len(row_concepts) != len(ze) or len(image_ids) != len(ze) or len(zi) != len(ze):
        raise ValueError("Row identities must align with EEG and image rows")
    if spec["cross"] and interaction_index is None:
        raise ValueError("J_cross requires an image permutation")
    if not spec["cross"] and interaction_index is not None:
        raise ValueError("Only J_cross may permute images")

    image_logits = model.image_scores(ze, zi)
    image_loss = symmetric_identity_nce(image_logits, image_ids, image_ids)
    student_input = ze if spec["student_grad"] else ze.detach()
    student_logits = model.student_scores(student_input, text)
    student_loss = multi_positive_concept_loss(student_logits, row_concepts, candidate_concepts)
    zero = image_loss.new_zeros(())
    teacher_loss, kd_loss, teacher_logits = zero, zero, None
    previous_gamma = model.gamma
    model.gamma = spec["gamma"]
    try:
        if spec["teacher"]:
            teacher_logits = model.teacher_scores(ze, zi, text, interaction_index)
            teacher_loss = multi_positive_concept_loss(
                teacher_logits, row_concepts, candidate_concepts)
            if spec["kd"]:
                kd_loss = concept_distillation(
                    teacher_logits, student_logits, candidate_concepts,
                    candidate_concepts, sorted(set(candidate_concepts)), model.temperature)
    finally:
        model.gamma = previous_gamma
    total = image_loss + lambda_text * student_loss
    if spec["teacher"]:
        total = total + lambda_teacher * teacher_loss
    if spec["kd"]:
        total = total + lambda_kd * kd_loss
    if not torch.isfinite(total):
        raise FloatingPointError("Nonfinite concept objective")
    return {
        "total": total, "image": image_loss, "student": student_loss,
        "teacher": teacher_loss, "distill": kd_loss,
        "image_logits": image_logits, "student_logits": student_logits,
        "teacher_logits": teacher_logits,
    }
