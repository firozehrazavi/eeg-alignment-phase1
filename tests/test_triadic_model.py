import unittest

import torch

from phase1.models import Aligner
from phase1.triadic_model import TriadicAligner, symmetric_identity_nce


class TriadicAlignerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(23)
        self.model = TriadicAligner(6, [7, 5], 8, rank=4, gamma=1.0)
        self.eeg = torch.randn(4, 2, 3)
        self.visuals = [torch.randn(4, 7), torch.randn(4, 5)]
        self.text = torch.randn(4, 8)
        self.image_ids = ["im0", "im1", "im2", "im3"]
        self.caption_ids = ["cap0", "cap1", "cap2", "cap3"]

    def encoded(self):
        return self.model.encode(self.eeg, self.visuals)

    def test_backbone_initialization_matches_plain_06b(self):
        torch.manual_seed(23)
        historical = Aligner(6, [7, 5])
        for key, value in historical.state_dict().items():
            torch.testing.assert_close(
                value, self.model.backbone.state_dict()[key], rtol=0, atol=0
            )

    def test_route_c_initialization_is_preserved(self):
        target = TriadicAligner(
            6, [7, 5], 8, rank=4, init_logits=[-2.0, 0.0]
        )
        torch.testing.assert_close(
            target.backbone.img.logits,
            torch.tensor([-2.0, 0.0]),
            rtol=0, atol=0,
        )

    def test_loads_plain_06b_backbone_checkpoint(self):
        historical = Aligner(6, [7, 5])
        target = TriadicAligner(6, [7, 5], 8, rank=4)
        target.load_06b_backbone_state(historical.state_dict())
        for key, value in historical.state_dict().items():
            torch.testing.assert_close(value, target.backbone.state_dict()[key], rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "plain, compatible"):
            target.load_06b_backbone_state(
                {"backbone." + key: value for key, value in historical.state_dict().items()}
            )

    def test_student_is_direct_and_image_free(self):
        ze, _ = self.encoded()
        scores = self.model.student_scores(ze, self.text)
        self.assertEqual(tuple(scores.shape), (4, 4))
        self.assertTrue(torch.isfinite(scores).all())

    def test_interaction_permutation_changes_only_interaction(self):
        ze, zi = self.encoded()
        identity = torch.arange(4)
        permuted = torch.tensor([1, 0, 3, 2])
        self.model.gamma = 0.0
        base = self.model.teacher_scores(ze, zi, self.text, identity)
        moved_without_interaction = self.model.teacher_scores(ze, zi, self.text, permuted)
        torch.testing.assert_close(base, moved_without_interaction, rtol=0, atol=0)
        self.model.gamma = 1.0
        base = self.model.teacher_scores(ze, zi, self.text, identity)
        moved = self.model.teacher_scores(ze, zi, self.text, permuted)
        self.assertFalse(torch.allclose(base, moved))

    def test_kd_updates_shared_eeg_text_student_but_not_image_projection(self):
        ze, zi = self.encoded()
        teacher = self.model.teacher_scores(ze, zi, self.text).detach()
        student = self.model.student_scores(ze, self.text)
        target = torch.softmax(teacher / self.model.temperature, dim=1)
        kd = torch.nn.functional.kl_div(
            torch.log_softmax(student / self.model.temperature, dim=1),
            target, reduction="batchmean"
        ) * self.model.temperature ** 2
        kd.backward()
        self.assertIsNotNone(self.model.proj_eeg.weight.grad)
        self.assertIsNotNone(self.model.proj_text.weight.grad)
        self.assertIsNone(self.model.proj_image.weight.grad)
        self.assertIsNone(self.text.grad)

    def test_direct_student_loss_updates_eeg_and_text_projection(self):
        ze, zi = self.encoded()
        terms = self.model.loss_terms(
            ze, zi, self.text, self.image_ids, self.caption_ids,
            lambda_et=1.0, lambda_teacher=0.0, lambda_kd=0.0,
            use_teacher=False, use_kd=False,
        )
        terms["student"].backward()
        self.assertGreater(self.model.proj_eeg.weight.grad.norm().item(), 0)
        self.assertGreater(self.model.proj_text.weight.grad.norm().item(), 0)
        self.assertIsNone(self.model.proj_image.weight.grad)

    def test_teacher_loss_updates_all_three_projections(self):
        ze, zi = self.encoded()
        logits = self.model.teacher_scores(ze, zi, self.text)
        symmetric_identity_nce(logits, self.caption_ids).backward()
        for parameter in (
            self.model.proj_eeg.weight,
            self.model.proj_image.weight,
            self.model.proj_text.weight,
        ):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.norm().item(), 0)

    def test_full_objective_is_finite_and_separates_terms(self):
        ze, zi = self.encoded()
        terms = self.model.loss_terms(
            ze, zi, self.text, self.image_ids, self.caption_ids
        )
        for name in ("total", "image", "student", "teacher", "distill"):
            self.assertTrue(torch.isfinite(terms[name]), name)
        terms["total"].backward()
        for module in (self.model.proj_eeg, self.model.proj_image, self.model.proj_text):
            self.assertIsNotNone(module.weight.grad)

    def test_duplicate_caption_ids_are_supported(self):
        logits = torch.tensor(
            [[4.0, 3.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            requires_grad=True,
        )
        loss = symmetric_identity_nce(logits, ["a", "a", "b"], ["a", "a", "b"])
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_invalid_permutation_and_shapes_fail(self):
        ze, zi = self.encoded()
        with self.assertRaisesRegex(ValueError, "complete permutation"):
            self.model.teacher_scores(ze, zi, self.text, [0, 0, 2, 3])
        with self.assertRaises(ValueError):
            self.model.student_scores(ze, self.text[:, :4])
        with self.assertRaises(ValueError):
            self.model.teacher_scores(ze, zi, self.text * float("inf"))


if __name__ == "__main__":
    unittest.main()
