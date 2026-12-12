"""
Model components of the exploratory architecture: the Stage 1 bottleneck
(demographic branch, residual branch, adversarial heads behind a gradient reversal
layer, decoder) and the Stage 2 projector into the Poincare ball.

Usage:
    python src/model.py
"""
import torch
import torch.nn as nn

from hyperbolic import expmap0


class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x, lambd=1.0):
    return GradientReversalFunction.apply(x, lambd)


class DisentangleBottleneck(nn.Module):
    """Splits a frozen speaker embedding into a demographic branch (trained
    to predict gender/language) and a residual branch (adversarially trained
    to NOT predict gender/language, via gradient reversal), following the
    causal-bottleneck idea of Olijslager et al. 2026 (arXiv:2602.01363),
    adapted here with the two demographic fields KinshipVoice actually has
    (gender, language) -- there is no age field in this dataset.

    Includes a reconstruction decoder over concat(e_demo, e_res) -> x. This
    is the auxiliary term the paper calls for to stop e_res collapsing
    to a trivial constant under adversarial pressure: since the decoder must
    reconstruct x from BOTH branches, e_res is pushed to keep whatever signal
    e_demo doesn't already explain (i.e. non-demographic, kinship-relevant
    signal), rather than just being squeezed to zero. (First version of this
    module trained without this term and it visibly under-performed -- see
    ../paper/sections -- this is the fix.)
    """

    def __init__(self, in_dim, res_dim, demo_dim, num_genders, num_languages, grl_lambda=1.0):
        super().__init__()
        self.demo_head = nn.Sequential(nn.Linear(in_dim, demo_dim), nn.ReLU(), nn.Linear(demo_dim, demo_dim))
        self.res_head = nn.Sequential(nn.Linear(in_dim, res_dim), nn.ReLU(), nn.Linear(res_dim, res_dim))

        self.gender_clf = nn.Linear(demo_dim, num_genders)
        self.lang_clf = nn.Linear(demo_dim, num_languages)

        self.adv_gender_clf = nn.Linear(res_dim, num_genders)
        self.adv_lang_clf = nn.Linear(res_dim, num_languages)

        self.decoder = nn.Sequential(
            nn.Linear(demo_dim + res_dim, in_dim), nn.ReLU(), nn.Linear(in_dim, in_dim),
        )

        self.grl_lambda = grl_lambda

    def forward(self, x):
        e_demo = self.demo_head(x)
        e_res = self.res_head(x)

        x_recon = self.decoder(torch.cat([e_demo, e_res], dim=-1))

        gender_logits = self.gender_clf(e_demo)
        lang_logits = self.lang_clf(e_demo)

        adv_gender_logits = self.adv_gender_clf(grad_reverse(e_res, self.grl_lambda))
        adv_lang_logits = self.adv_lang_clf(grad_reverse(e_res, self.grl_lambda))

        return {
            "e_demo": e_demo,
            "e_res": e_res,
            "x_recon": x_recon,
            "gender_logits": gender_logits,
            "lang_logits": lang_logits,
            "adv_gender_logits": adv_gender_logits,
            "adv_lang_logits": adv_lang_logits,
        }


class HyperbolicProjector(nn.Module):
    """Maps a (residual) Euclidean embedding into the Poincare ball via a
    learned linear map followed by the exponential map at the origin. One
    shared projector for both parent-role and child-role embeddings -- the
    parent/child asymmetry is created by the (order-dependent) entailment
    energy function, not by separate projector weights.
    """

    def __init__(self, in_dim, hyp_dim, c=1.0):
        super().__init__()
        self.proj = nn.Linear(in_dim, hyp_dim)
        self.c = c

    def forward(self, x):
        v = self.proj(x)
        return expmap0(v, c=self.c)


class EuclideanAsymmetricAffine(nn.Module):
    """Ablation-ladder Row 2: reproduces the mechanism of the best system in
    Mishra & Kinnunen 2026 -- a learned affine map applied to the parent
    embedding only, then cosine-scored against the (unmodified) child
    embedding. No disentanglement, no hyperbolic geometry.
    """

    def __init__(self, in_dim):
        super().__init__()
        self.affine = nn.Linear(in_dim, in_dim)

    def forward(self, parent_emb, child_emb):
        parent_proj = self.affine(parent_emb)
        return nn.functional.cosine_similarity(parent_proj, child_emb, dim=-1)
