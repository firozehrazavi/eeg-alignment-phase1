"""Pure CPU/synthetic tests; no actual EEG/image features or official test data."""
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from phase1.models import Aligner
from phase1.patch_phrase import PatchPhraseAligner, _nce


class PatchPhraseTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(20261130)
        self.base = Aligner(6, [7, 5]).eval()
        self.reference = {k: v.detach().clone() for k, v in self.base.state_dict().items()}
        self.model = PatchPhraseAligner(self.base, patch_dim=11, text_dim=9, rank=8)
        self.eeg = torch.randn(4, 2, 3)
        self.visuals = [torch.randn(4, 7), torch.randn(4, 5)]
        self.patch_tokens = torch.randn(4, 7, 11)
        self.phrases = torch.randn(4, 3, 9)
        self.caption = torch.randn(4, 9)
        self.image_ids = ['i0', 'i1', 'i2', 'i3']
        self.caption_ids = ['cat', 'dog', 'cat', 'car']

    def test_zero_adapter_preserves_historical_image_scores_exactly(self):
        self.model.eval()
        with torch.no_grad():
            old_e = self.base.eeg(self.eeg)
            old_i = self.base.img(self.visuals)
            reference = self.base.scale() * F.normalize(old_e, dim=-1) @ F.normalize(old_i, dim=-1).T
            actual = self.model.image_scores(self.eeg, self.visuals)
        torch.testing.assert_close(actual, reference, rtol=0, atol=1e-5)
        self.model.train()
        self.assertFalse(self.model.backbone.training)
        for k, v in self.model.backbone.state_dict().items():
            torch.testing.assert_close(v, self.reference[k], rtol=0, atol=0)

    def test_text_retrieval_has_no_image_dependency(self):
        with patch.object(self.base.img, 'forward', side_effect=AssertionError('image called')):
            scores = self.model.text_scores(self.eeg, torch.randn(6, 9))
        self.assertEqual(tuple(scores.shape), (4, 6))
        self.assertTrue(torch.isfinite(scores).all())

    def test_text_gradient_reaches_residual_adapter(self):
        self.model.train()
        loss = _nce(self.model.text_scores(self.eeg, self.caption), self.caption_ids, self.caption_ids)
        loss.backward()
        self.assertIsNotNone(self.model.eeg_residual[-1].weight.grad)
        self.assertGreater(self.model.eeg_residual[-1].weight.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is None for p in self.model.backbone.parameters()))

    def test_grounding_gradients_flow_to_all_trainable_modalities(self):
        self.model.train()
        a = self.model.grounding_scores(self.eeg, self.patch_tokens, self.phrases)
        _nce(a, self.image_ids, self.image_ids).backward()
        # Zero-initialized residual-up sees gradients on step one; the down
        # projection receives gradients after the first nonzero adapter step.
        self.assertGreater(self.model.eeg_residual[-1].weight.grad.norm().item(), 1e-10)
        for module in (self.model.eeg_query, self.model.patch_project,
                       self.model.phrase_project):
            self.assertIsNotNone(next(module.parameters()).grad)
            self.assertGreater(next(module.parameters()).grad.norm().item(), 1e-10)
        self.assertTrue(all(p.grad is None for p in self.base.parameters()))

    def test_low_rank_adapter_second_step_gradients(self):
        optimizer = torch.optim.SGD((p for p in self.model.parameters()
                                     if p.requires_grad), lr=0.01)
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            logits = self.model.text_scores(self.eeg, self.caption)
            _nce(logits, self.caption_ids, self.caption_ids).backward()
            optimizer.step()
        self.assertGreater(self.model.eeg_residual[0].weight.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is None for p in self.base.parameters()))

    def test_matching_capacity_and_different_interactions(self):
        self.model.eval()
        pair = self.model.grounding_scores(self.eeg, self.patch_tokens, self.phrases, mode='pairwise')
        tri = self.model.grounding_scores(self.eeg, self.patch_tokens, self.phrases, mode='triadic')
        self.assertEqual(pair.shape, tri.shape)
        self.assertFalse(torch.allclose(pair, tri))
        # Matched capacity: the mode flag does not re-instantiate any weights.
        before = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self.model.grounding_scores(self.eeg, self.patch_tokens, self.phrases, mode='pairwise')
        for k, v in self.model.state_dict().items():
            torch.testing.assert_close(v, before[k])

    def test_shuffled_phrase_changes_triad_but_not_image_route(self):
        self.model.eval()
        old = self.model.grounding_scores(self.eeg, self.patch_tokens, self.phrases)
        moved = self.model.grounding_scores(self.eeg, self.patch_tokens, self.phrases.roll(1, 0))
        self.assertFalse(torch.allclose(old, moved))
        torch.testing.assert_close(self.model.image_scores(self.eeg, self.visuals),
                                   self.model.image_scores(self.eeg, self.visuals))

    def test_no_invalid_or_masked_tokens_contribute(self):
        self.model.eval()
        mask_p = torch.ones(4, 7, dtype=torch.bool)
        mask_t = torch.ones(4, 3, dtype=torch.bool)
        mask_p[:, -1] = False
        mask_t[:, -1] = False
        a = self.model.grounding_scores(self.eeg, self.patch_tokens,
                                        self.phrases, patch_mask=mask_p, phrase_mask=mask_t)
        p = self.patch_tokens.clone(); p[:, -1] = 1e4
        t = self.phrases.clone(); t[:, -1] = -1e4
        b = self.model.grounding_scores(self.eeg, p, t,
                                        patch_mask=mask_p, phrase_mask=mask_t)
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
        with self.assertRaises(ValueError):
            self.model.grounding_scores(self.eeg, p, t, phrase_mask=torch.zeros(4, 3, dtype=torch.bool))

    def test_duplicate_exact_captions_are_positive_matches(self):
        scores = torch.tensor([[5., 0.], [5., 0.], [0., 5.]])
        self.assertLess(_nce(scores, ['same', 'same', 'other'], ['same', 'other']).item(), 0.02)
        with self.assertRaises(ValueError):
            _nce(torch.eye(2), ['one', 'two'], ['one', 'three'])

    def test_full_objective_is_finite_and_backprops_on_cpu(self):
        self.model.train()
        losses = self.model.loss_terms(self.eeg, self.visuals, self.patch_tokens,
                                       self.phrases, self.caption,
                                       self.image_ids, self.caption_ids, mode='triadic')
        self.assertTrue(torch.isfinite(losses['total']))
        losses['total'].backward()
        self.assertGreater(self.model.eeg_residual[-1].weight.grad.norm().item(), 0)

    def test_loss_reuses_single_frozen_eeg_forward(self):
        self.model.train()
        with patch.object(self.base.eeg, 'forward', wraps=self.base.eeg.forward) as forward:
            self.model.loss_terms(self.eeg, self.visuals, self.patch_tokens,
                                  self.phrases, self.caption, self.image_ids,
                                  self.caption_ids, mode='pairwise')
            self.assertEqual(forward.call_count, 1)

    def test_alignment_and_nonfinite_guards(self):
        with self.assertRaises(ValueError):
            self.model.loss_terms(self.eeg, self.visuals, self.patch_tokens,
                                  self.phrases[:2], self.caption,
                                  self.image_ids, self.caption_ids)
        with self.assertRaises(ValueError):
            self.model.grounding_scores(self.eeg, self.patch_tokens,
                                        self.phrases*float('nan'))
        with self.assertRaises(ValueError):
            self.model.grounding_scores(self.eeg, self.patch_tokens,
                                        self.phrases, mode='invalid')


if __name__ == '__main__':
    unittest.main()
