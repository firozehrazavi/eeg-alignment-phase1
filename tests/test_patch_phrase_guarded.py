"""Synthetic CPU contract tests; no THINGS-EEG2 tensors were read."""
import copy
import unittest
import torch
from phase1.models import Aligner
from phase1.patch_phrase_guarded import GuardedPatchPhrase, positive_mass_loss


class TestGuardedPatchPhrase(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(47)
        self.base = Aligner(2 * 5, [7, 7])
        self.m = GuardedPatchPhrase(self.base, patch_dim=7, text_dim=9, rank=8)
        self.eeg = torch.randn(4, 2, 5)
        self.visual = [torch.randn(4, 7), torch.randn(4, 7)]
        self.patches = torch.randn(4, 3, 7)
        self.phrases = torch.randn(4, 2, 9)
        self.captions = torch.randn(4, 9)
        self.ids = ['img0', 'img1', 'img2', 'img3']
        self.cids = ['a', 'b', 'b', 'c']

    def test_direct_inference_with_no_image_inputs_and_shape(self):
        scores = self.m.text_scores(self.eeg, self.captions)
        self.assertEqual(tuple(scores.shape), (4, 4))
        self.assertTrue(bool(torch.isfinite(scores).all()))

    def test_frozen_06b_image_scores_are_exactly_preserved_at_train_and_eval(self):
        self.m.train()
        self.assertFalse(self.m.base.training)
        got = self.m.image_scores(self.eeg, self.visual)
        with torch.no_grad():
            z = self.base.eeg(self.eeg)
            v = self.base.img(self.visual)
            expected = self.base.scale() * (torch.nn.functional.normalize(z, dim=-1) @
                                            torch.nn.functional.normalize(v, dim=-1).T)
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
        self.assertFalse(any(p.requires_grad for p in self.base.parameters()))

    def test_optimizer_cannot_change_legacy_image_retrieval(self):
        before = self.m.image_scores(self.eeg, self.visual).clone()
        optimizer = torch.optim.SGD((p for p in self.m.parameters() if p.requires_grad), lr=0.01)
        optimizer.zero_grad()
        loss = self.m.loss_terms(self.eeg, self.patches, self.phrases, self.captions,
                                 visual_layers=self.visual, image_ids=self.ids, caption_ids=self.cids,
                                 triadic=True)['total']
        loss.backward()
        optimizer.step()
        after = self.m.image_scores(self.eeg, self.visual)
        torch.testing.assert_close(after, before, rtol=0, atol=0)

    def test_direct_caption_grad_reaches_eeg_adapter(self):
        loss = positive_mass_loss(self.m.text_scores(self.eeg, self.captions),
                                  self.cids, self.cids)
        loss.backward()
        self.assertGreater(self.m.eeg_adapter.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(self.base.eeg.inp.weight.grad)

    def test_both_arms_share_exact_parameter_count_and_trainable_projectors(self):
        a = self.m.grounding_scores(self.eeg, self.patches, self.phrases, triadic=False)
        b = self.m.grounding_scores(self.eeg, self.patches, self.phrases, triadic=True)
        self.assertEqual(tuple(a.shape), (4, 4))
        self.assertGreater((b-a).abs().max().item(), 1e-5)
        control = copy.deepcopy(self.m)
        self.assertEqual(tuple((n, p.numel()) for n, p in self.m.named_parameters() if p.requires_grad),
                         tuple((n, p.numel()) for n, p in control.named_parameters() if p.requires_grad))

    def test_triad_is_nonlinear_patch_phrase_interaction(self):
        p2 = self.patches.clone(); p2[0] *= -1
        t2 = self.phrases.clone(); t2[0] *= -1
        def residual(p,t):
            return (self.m.grounding_scores(self.eeg,p,t,triadic=True)-
                    self.m.grounding_scores(self.eeg,p,t,triadic=False))[:,0]
        cross = residual(p2,t2)-residual(p2,self.phrases)-residual(self.patches,t2)+residual(self.patches,self.phrases)
        self.assertGreater(cross.abs().max().item(), 1e-6)

    def test_masking_and_reject_all_masked(self):
        pm = torch.ones(4,3,dtype=torch.bool); tm = torch.ones(4,2,dtype=torch.bool)
        pm[:,2] = False; tm[:,1] = False
        got = self.m.grounding_scores(self.eeg,self.patches,self.phrases,patch_mask=pm,phrase_mask=tm)
        self.assertTrue(bool(torch.isfinite(got).all()))
        pm[1]=False
        with self.assertRaises(ValueError):
            self.m.grounding_scores(self.eeg,self.patches,self.phrases,patch_mask=pm)

    def test_duplicate_captions_not_false_negatives(self):
        scores=torch.zeros(3,3)
        loss=positive_mass_loss(scores,['a','b','b'],['a','b','b'])
        expected=(torch.log(torch.tensor(3.0))+2*torch.log(torch.tensor(1.5)))/3
        torch.testing.assert_close(loss,expected)
        with self.assertRaises(ValueError):
            positive_mass_loss(scores,['a','missing','b'],['a','b','b'])

    def test_loss_backpropagates_through_tri_modal_path(self):
        terms=self.m.loss_terms(self.eeg,self.patches,self.phrases,self.captions,
                               visual_layers=self.visual,image_ids=self.ids,caption_ids=self.cids,triadic=True)
        terms['total'].backward()
        for x in [self.m.eeg_adapter,self.m.query,self.m.patch,self.m.phrase,self.m.visual_delta,
                  self.m.caption_eeg,self.m.caption_text]:
            self.assertIsNotNone(x.weight.grad)
            self.assertGreater(x.weight.grad.abs().sum().item(),0)

    def test_updated_image_path_starts_identical_and_learns(self):
        original=self.m.image_scores(self.eeg,self.visual)
        updated=self.m.image_scores_updated(self.eeg,self.visual,self.patches)
        torch.testing.assert_close(updated,original,atol=0,rtol=0)
        opt=torch.optim.SGD((p for p in self.m.parameters() if p.requires_grad),lr=.1)
        opt.zero_grad()
        loss=self.m.loss_terms(self.eeg,self.patches,self.phrases,self.captions,
                               visual_layers=self.visual,image_ids=self.ids,caption_ids=self.cids,triadic=True)['total']
        loss.backward()
        self.assertGreater(self.m.visual_delta.weight.grad.abs().sum().item(),0)
        opt.step()
        after=self.m.image_scores_updated(self.eeg,self.visual,self.patches)
        self.assertGreater((after-original).abs().max().item(),1e-5)
        torch.testing.assert_close(self.m.image_scores(self.eeg,self.visual),original,atol=0,rtol=0)

    def test_patch_phrase_pair_associations_are_explicit(self):
        p2=self.patches.clone(); t2=self.phrases.clone()
        p2[0,0]*=-1; t2[0,0]*=-1
        def tri(p,t):
            return (self.m.grounding_scores(self.eeg,p,t,triadic=True)-
                    self.m.grounding_scores(self.eeg,p,t,triadic=False))[:,0]
        cross=tri(p2,t2)-tri(p2,self.phrases)-tri(self.patches,t2)+tri(self.patches,self.phrases)
        self.assertGreater(cross.abs().max().item(),1e-6)

    def test_text_inference_requires_no_image_and_rejects_injected_image(self):
        self.assertEqual(tuple(self.m.text_scores(self.eeg,self.captions).shape),(4,4))
        with self.assertRaises(TypeError):
            self.m.text_scores(self.eeg,self.captions,image_patches=self.patches)
        with self.assertRaises(ValueError):
            self.m.image_scores_updated(self.eeg,self.visual,self.patches[:3])

    def test_wrong_row_count_rejected(self):
        with self.assertRaises(ValueError):
            self.m.loss_terms(self.eeg,self.patches[:3],self.phrases,self.captions,
                              visual_layers=self.visual,image_ids=self.ids,caption_ids=self.cids,triadic=True)
        with self.assertRaises(ValueError):
            self.m.text_scores(self.eeg,self.captions[:,:-1])


if __name__=='__main__':
    unittest.main()
