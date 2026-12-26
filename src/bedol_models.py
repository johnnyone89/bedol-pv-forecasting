"""Modules shared by the core workflow and the supplementary experiments.

The recurrent state enters the convex update only. The gate and proposal
depend on the projected observation. Site identity enters after pooling.
All decoder inputs at a lead are available before its target is revealed.
"""

import math
import torch
from torch import nn
import torch.nn.functional as F

FUTURE_TIME_DIM = 6
class NLinearAnchor(nn.Module):
    """NLinear last-value centering: subtract last value -> linear projection -> add it back."""
    def __init__(self, lookback, horizon):
        super().__init__()
        self.linear = nn.Linear(lookback, horizon)
        nn.init.constant_(self.linear.weight, 1.0 / lookback)
        nn.init.zeros_(self.linear.bias)

    def forward(self, y_hist):
        last = y_hist[:, -1:].detach()
        return self.linear(y_hist - last) + last


class BayesianLinear(nn.Module):
    def __init__(self, in_features, out_features, prior_sigma=1.0):
        super().__init__()
        self.prior_sigma = float(prior_sigma)
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features).normal_(0, 0.03))
        self.weight_rho = nn.Parameter(torch.full((out_features, in_features), -4.5))
        self.bias_mu = nn.Parameter(torch.zeros(out_features))
        self.bias_rho = nn.Parameter(torch.full((out_features,), -4.5))

    @staticmethod
    def _sigma(rho):
        return F.softplus(rho) + 1e-6

    def forward(self, x, sample=True):
        if sample:
            ws, bs = self._sigma(self.weight_rho), self._sigma(self.bias_rho)
            w = self.weight_mu + ws * torch.randn_like(ws)
            b = self.bias_mu + bs * torch.randn_like(bs)
        else:
            w, b = self.weight_mu, self.bias_mu
        return F.linear(x, w, b)

    def kl(self):
        ps2 = self.prior_sigma ** 2
        ws, bs = self._sigma(self.weight_rho), self._sigma(self.bias_rho)
        klw = 0.5 * torch.sum((ws**2 + self.weight_mu**2)/ps2 - 1 - torch.log(ws**2/ps2))
        klb = 0.5 * torch.sum((bs**2 + self.bias_mu**2)/ps2 - 1 - torch.log(bs**2/ps2))
        return klw + klb

class SelectiveSSMHistoryEncoder(nn.Module):
    """BEDOL selective energy-dynamics encoder.

    State update:
        s_t = alpha_t * s_{t-1} + (1-alpha_t) * tanh(U x_t)
    where alpha_t in (0,1) in exact arithmetic.  Because the proposal is bounded by tanh and the
    update is a coordinate-wise convex combination, s_t remains in [-1,1]^d
    when initialized in that set.  `fixed_transition=True` removes the
    input-dependent transition and is used as a direct dynamical ablation.
    """
    def __init__(self, hist_dim, hidden, dropout=.1, fixed_transition=False):
        super().__init__()
        self.hidden = hidden
        self.fixed_transition = bool(fixed_transition)
        self.inp = nn.Linear(hist_dim, hidden)
        self.u = nn.Linear(hidden, hidden)
        self.delta = nn.Linear(hidden, hidden)
        self.gate = nn.Linear(hidden, hidden)
        self.a_bias = nn.Parameter(torch.full((hidden,), -1.5))
        self.out = nn.Sequential(nn.Linear(2*hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.LayerNorm(hidden))

    def _run_states(self, x, return_diagnostics=False):
        z = self.inp(x)
        state = torch.zeros(z.size(0), z.size(-1), device=z.device, dtype=z.dtype)
        if self.fixed_transition:
            alpha = torch.sigmoid(self.a_bias).expand_as(z)
        else:
            alpha = torch.sigmoid(self.a_bias + self.delta(z))
        proposal = torch.tanh(self.u(z))
        states = []
        for at,ut in zip(alpha.unbind(1),proposal.unbind(1)):
            state = at*state + (1-at)*ut
            states.append(state)
        states = torch.stack(states,1)
        ys = states*torch.sigmoid(self.gate(z))
        result = self.out(torch.cat([ys[:,-1],ys.mean(1)],dim=-1))
        if return_diagnostics:
            return result, dict(alpha=alpha,state=states,proposal=proposal)
        return result

    def forward(self,x):
        return self._run_states(x)

def make_history_encoder(name, hist_dim, hidden, dropout, p):
    assert name=='SelectiveSSM'
    return SelectiveSSMHistoryEncoder(hist_dim, hidden, dropout, p.get("fixed_transition", False))

class BEDOLFamily(nn.Module):
    def __init__(self, encoder_name, hist_dim, n_sites, lookback=168, horizon=24,
                 hidden_dim=96, latent_dim=48, site_emb_dim=16, dropout=.1,
                 prior_sigma=1.0, use_bayes=True, use_nlinear=True,
                 use_site_embedding=True, use_hetero=True, encoder_params=None):
        super().__init__()
        self.encoder_name = encoder_name
        self.lookback, self.horizon = lookback, horizon
        self.use_bayes, self.use_nlinear = use_bayes, use_nlinear
        self.use_site_embedding, self.use_hetero = use_site_embedding, use_hetero
        self.encoder_params = encoder_params or {}

        self.encoder = make_history_encoder(encoder_name, hist_dim, hidden_dim, dropout, self.encoder_params)
        self.site_emb = nn.Embedding(n_sites, site_emb_dim)
        latent_in = hidden_dim + site_emb_dim
        self.bayes_latent = BayesianLinear(latent_in, latent_dim, prior_sigma) if use_bayes else nn.Linear(latent_in, latent_dim)
        self.nlinear = NLinearAnchor(lookback, horizon) if use_nlinear else None

        dec_in = 1 + FUTURE_TIME_DIM + site_emb_dim + latent_dim + 1
        self.init_hidden = nn.Linear(latent_dim + site_emb_dim, hidden_dim)
        self.decoder_cell = nn.GRUCell(dec_in, hidden_dim)
        self.delta_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim//2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim//2,1))
        self.log_sigma_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim//2), nn.GELU(), nn.Linear(hidden_dim//2,1))
        self.residual_gate = nn.Sequential(nn.Linear(latent_dim+site_emb_dim+FUTURE_TIME_DIM,32), nn.GELU(), nn.Linear(32,1))

    def encode(self, x_hist, site_idx, sample_bayes=True):
        pooled = self.encoder(x_hist)
        se = self.site_emb(site_idx)
        if not self.use_site_embedding:
            se = torch.zeros_like(se)
        inp = torch.cat([pooled, se], dim=-1)
        if self.use_bayes:
            z = self.bayes_latent(inp, sample=sample_bayes)
        else:
            z = self.bayes_latent(inp)
        return torch.tanh(z), se

    def forward(self, x_hist, future_time, site_idx, y_true=None,
                teacher_forcing_prob=0.0, sample_bayes=True):
        y_hist = x_hist[:,:,0]
        if self.use_nlinear:
            anchor = self.nlinear(y_hist)
        else:
            anchor = torch.zeros(y_hist.size(0), self.horizon, device=y_hist.device, dtype=y_hist.dtype)

        z, se = self.encode(x_hist, site_idx, sample_bayes)
        h = torch.tanh(self.init_hidden(torch.cat([z,se], dim=-1)))
        prev = y_hist[:,-1]
        preds=[]; log_sigmas=[]

        for j in range(self.horizon):
            ft = future_time[:,j,:]
            inp = torch.cat([prev[:,None], ft, se, z, anchor[:,j:j+1]], dim=-1)
            h = self.decoder_cell(inp, h)
            delta = self.delta_head(h).squeeze(-1)
            gate = torch.sigmoid(self.residual_gate(torch.cat([z,se,ft],dim=-1))).squeeze(-1)
            mu = torch.relu(anchor[:,j] + gate*delta)
            if self.use_hetero:
                log_sigma = self.log_sigma_head(h).squeeze(-1).clamp(-6.0, 1.5)
            else:
                log_sigma = torch.full_like(mu, -2.5)
            preds.append(mu); log_sigmas.append(log_sigma)

            if self.training and y_true is not None and teacher_forcing_prob > 0:
                use_truth = torch.rand_like(mu) < teacher_forcing_prob
                prev = torch.where(use_truth, y_true[:,j], mu.detach())
            else:
                prev = mu

        return torch.stack(preds,1), torch.stack(log_sigmas,1), anchor

    def kl(self):
        if self.use_bayes:
            return self.bayes_latent.kl()
        return torch.tensor(0.0, device=next(self.parameters()).device)

def cosine_tf(epoch, max_epochs, p0=0.65, zero_fraction=0.70):
    cutoff = max(2, int(max_epochs * zero_fraction))
    if epoch >= cutoff:
        return 0.0
    x = epoch / max(cutoff - 1, 1)
    return float(p0 * 0.5 * (1 + math.cos(math.pi * x)))

class AdaptiveDecoderBaseline(nn.Module):
    """Decoder-only adaptive-learning reimplementation inspired by Mathematics (2025)."""
    def __init__(self,d_model=96,nhead=4,layers=2,site_emb=16,dropout=.1):
        super().__init__(); self.proj=nn.Linear(22,d_model); self.pos=nn.Parameter(torch.randn(1,168,d_model)*.01)
        enc=nn.TransformerEncoderLayer(d_model,nhead,4*d_model,dropout,batch_first=True,norm_first=True,activation='gelu')
        self.dec=nn.TransformerEncoder(enc,layers); self.emb=nn.Embedding(6,site_emb); self.ft=nn.Linear(FUTURE_TIME_DIM,24)
        self.head=nn.Sequential(nn.Linear(d_model+site_emb+24,96),nn.GELU(),nn.Linear(96,1)); self.stats=nn.Sequential(nn.Linear(4,64),nn.GELU(),nn.Linear(64,24))
    def forward(self,x_hist,future_time,site_idx,**kwargs):
        B,L,_=x_hist.shape; mask=torch.triu(torch.ones(L,L,device=x_hist.device,dtype=torch.bool),diagonal=1)
        z=self.dec(self.proj(x_hist)+self.pos[:,:L],mask=mask)[:,-1]
        se=self.emb(site_idx); ctx=torch.cat([z,se],-1)[:,None,:].expand(-1,24,-1); ft=self.ft(future_time)
        base=self.head(torch.cat([ctx,ft],-1)).squeeze(-1)
        y=x_hist[:,:,0]; t=torch.linspace(-1,1,L,device=y.device); ym=y.mean(1); ys=y.std(1); last=y[:,-1]; slope=((y-ym[:,None])*t).mean(1)/(t.pow(2).mean()+1e-6)
        corr=self.stats(torch.stack([ym,ys,last,slope],1)); mu=torch.relu(base+corr)
        return mu,torch.zeros_like(mu),mu
