import math
import torch
from torch import nn
import torch.nn.functional as F
from .triadic_model import symmetric_identity_nce, TriadicAligner

class AnchoredCaptionHead(nn.Module):
    def __init__(self, dim, text_dim, residual=False, rank=64):
        super().__init__()
        self.residual = residual
        self.text = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, dim, bias=False))
        self.log_scale = nn.Parameter(torch.tensor(math.log(1/0.07)))
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        nn.init.zeros_(self.up.weight)
        if not residual:
            self.down.requires_grad_(False)
            self.up.requires_grad_(False)
    def query(self, e):
        e = F.normalize(e.detach().float(), dim=-1)
        delta = self.up(self.down(e)) if self.residual else torch.zeros_like(e)
        return F.normalize(e + delta, dim=-1), delta
    def keys(self, t):
        return F.normalize(self.text(t.detach().float()), dim=-1)
    def student_scores(self, e, t):
        a, _ = self.query(e)
        return a @ self.keys(t).T
    def loss(self, e, i, t, ids):
        a, delta = self.query(e)
        b = F.normalize(i.detach().float(), dim=-1)
        c = self.keys(t)
        scale = self.log_scale.exp().clamp(max=100)
        it, et = scale*(b@c.T), scale*(a@c.T)
        target = TriadicAligner._collapse_duplicate_mass(F.softmax(it.detach()/2, dim=1), ids)
        kd = 4*F.kl_div(F.log_softmax(et/2, dim=1), target, reduction="batchmean")
        return symmetric_identity_nce(it,ids,ids) + .5*symmetric_identity_nce(et,ids,ids) + .5*kd + .1*delta.square().sum(-1).mean()
