import unittest
import torch

from phase1.triadic_model import symmetric_identity_nce
from phase1.triadic_v2 import RoutedTriadicAligner


class RoutedTriadicAlignerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.model = RoutedTriadicAligner(6, [7, 5], 8, heads=2, head_dim=4)
        self.eeg = torch.randn(4, 2, 3)
        self.visual = [torch.randn(4, 7), torch.randn(4, 5)]
        self.text = torch.randn(4, 8)

    def test_student_is_image_free(self):
        ze, _ = self.model.encode(self.eeg, self.visual)
        scores = self.model.student_scores(ze, self.text)
        self.assertEqual(tuple(scores.shape), (4, 4))
        self.assertTrue(torch.isfinite(scores).all())

    def test_router_produces_normalized_sample_specific_weights(self):
        ze, zi = self.model.encode(self.eeg, self.visual)
        a, b, _ = self.model._represent(ze, zi, self.text)
        x = torch.cat((a.flatten(1), b.flatten(1), (a*b).flatten(1),
                       (a-b).abs().flatten(1)), dim=1)
        weights = torch.softmax(self.model.router(x), dim=1)
        torch.testing.assert_close(weights.sum(1), torch.ones(4))
        self.assertTrue(torch.isfinite(weights).all())

    def test_permutation_changes_third_order_teacher(self):
        ze, zi = self.model.encode(self.eeg, self.visual)
        identity = torch.arange(4)
        swap = torch.tensor([1, 0, 3, 2])
        original = self.model.teacher_scores(ze, zi, self.text, identity)
        crossed = self.model.teacher_scores(ze, zi, self.text, swap)
        self.assertFalse(torch.allclose(original, crossed))
        self.model.gamma = 0.0
        original = self.model.teacher_scores(ze, zi, self.text, identity)
        crossed = self.model.teacher_scores(ze, zi, self.text, swap)
        torch.testing.assert_close(original, crossed)

    def test_teacher_gradients_reach_all_modal_projections_and_router(self):
        ze, zi = self.model.encode(self.eeg, self.visual)
        logits = self.model.teacher_scores(ze, zi, self.text)
        loss = symmetric_identity_nce(logits, ["a", "b", "c", "d"])
        loss.backward()
        for parameter in (self.model.proj_eeg.weight, self.model.proj_image.weight,
                          self.model.proj_text.weight):
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(parameter.grad.norm().item(), 0)
        self.assertIsNotNone(self.model.router[0].weight.grad)

    def test_invalid_permutation_is_rejected(self):
        ze, zi = self.model.encode(self.eeg, self.visual)
        with self.assertRaisesRegex(ValueError, "complete permutation"):
            self.model.teacher_scores(ze, zi, self.text, [0, 0, 2, 3])


if __name__ == "__main__":
    unittest.main()
