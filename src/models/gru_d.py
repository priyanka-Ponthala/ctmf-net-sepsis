"""GRU-D (Che et al., 2018): a GRU that knows how OLD each measurement is.

Two learned "decays", driven by delta = hours since each variable was measured:
  input decay   gamma_x = exp(-relu(w_x * delta + b_x))           (one rate per variable)
                x_hat   = m*x + (1-m) * (gamma_x*x_last + (1-gamma_x)*x_mean)
                -> a fresh value is used as is; a stale value fades toward the
                   training mean (x_mean = 0 because values are z-scored).
  hidden decay  gamma_h = exp(-relu(W_h delta + b_h))               (64 rates)
                h       = gamma_h * h   before every step
                -> long silences make the model "forget" old state.
GRU cell input = [x_hat, mask, static]. Output: one sepsis logit per hour.
Causal: hour t's output depends only on hours <= t (one-directional loop).
"""
import torch
import torch.nn as nn


class GRUD(nn.Module):
    def __init__(self, n_features: int = 34, n_static: int = 6, hidden: int = 64):
        super().__init__()
        # Input decay: one weight/bias per variable (diagonal, as in the paper).
        # Zero init -> gamma_x = 1 at the start, i.e. plain "last value carried forward".
        self.w_x = nn.Parameter(torch.zeros(n_features))
        self.b_x = nn.Parameter(torch.zeros(n_features))
        self.decay_h = nn.Linear(n_features, hidden)     # hidden decay from all gaps
        self.cell = nn.GRUCell(2 * n_features + n_static, hidden)
        self.head = nn.Linear(hidden, 1)
        self.hidden = hidden

    def forward(self, batch: dict) -> torch.Tensor:
        x, m = batch["values"], batch["masks"]           # (B, T, 34); x = last observed value when m = 0
        delta, static = batch["gaps"], batch["static"]   # gaps in hours; static (B, T, 6)

        # Decays for all hours at once (they only use hour t's own gaps -> still causal).
        gamma_x = torch.exp(-torch.relu(self.w_x * delta + self.b_x))
        x_hat = m * x + (1 - m) * gamma_x * x            # (1 - gamma_x) * x_mean vanishes: x_mean = 0
        gamma_h = torch.exp(-torch.relu(self.decay_h(delta)))
        inputs = torch.cat([x_hat, m, static], dim=-1)

        h = x.new_zeros(x.shape[0], self.hidden)
        outputs = []
        for t in range(x.shape[1]):                      # step through the stay hour by hour
            h = self.cell(inputs[:, t], gamma_h[:, t] * h)
            outputs.append(h)
        return self.head(torch.stack(outputs, dim=1)).squeeze(-1)   # (B, T) logits
