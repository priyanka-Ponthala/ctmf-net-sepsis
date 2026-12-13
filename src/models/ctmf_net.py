"""CTMF-Net: Clinical Trajectory and Missingness Fusion Network (proposed model).

Two branches read the same ICU stay hour by hour (causally) and a learned gate
decides, per hour and per hidden unit, how much to trust each:

  Clinical Trajectory   WHAT the numbers are and how they move
      [values, deltas, context, static, rolling] (113) -> Linear 64
      -> causal Conv1D(k=3) x2 (sees hours t-2..t: short-term patterns)
      -> GRU(64) (long-term memory)                                  -> h_c
  Measurement Pattern   WHEN things were measured (what clinicians chose to check)
      per variable: [mask, log1p(gap hours)] -> its OWN Linear 2->8 (one einsum)
      -> concat 34*8 -> Linear 64 + ReLU -> GRU(64)                   -> h_m
  Gated fusion          g = sigmoid(W_g [h_c ; h_m] + b_g);   h = g*h_c + (1-g)*h_m
  Head                  Linear 64->32 -> ReLU -> Dropout 0.2 -> Linear 32->1 (logit per hour)

Ablation switches: branch (both/clinical/missing), fusion (gate/concat),
use_mask, use_gap, window (only the last N hours of history).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

CLINICAL_KEYS = ["values", "deltas", "context", "static", "rolling"]   # 34+34+15+6+24 = 113


class CTMFNet(nn.Module):
    def __init__(self, n_clinical: int = 113, n_features: int = 34, hidden: int = 64, emb: int = 8,
                 branch: str = "both", fusion: str = "gate", use_mask: bool = True,
                 use_gap: bool = True, window: int = None):
        super().__init__()
        assert branch in ("both", "clinical", "missing") and fusion in ("gate", "concat")
        self.branch, self.fusion, self.window = branch, fusion, window
        self.use_mask, self.use_gap = float(use_mask), float(use_gap)

        if branch != "missing":   # Clinical Trajectory branch
            self.clin_in = nn.Linear(n_clinical, hidden)
            self.conv1 = nn.Conv1d(hidden, hidden, kernel_size=3)
            self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3)
            self.clin_gru = nn.GRU(hidden, hidden, batch_first=True)
            self.drop = nn.Dropout(0.1)
        if branch != "clinical":  # Measurement Pattern branch
            # One small 2->8 linear map PER variable: a weight tensor (34, 2, 8) + bias (34, 8).
            self.emb_w = nn.Parameter(torch.randn(n_features, 2, emb) * 0.5)
            self.emb_b = nn.Parameter(torch.zeros(n_features, emb))
            self.miss_in = nn.Linear(n_features * emb, hidden)
            self.miss_gru = nn.GRU(hidden, hidden, batch_first=True)
        if branch == "both":      # gate (or concat projection): same size, so the ablation is fair
            self.fuse = nn.Linear(2 * hidden, hidden)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))

    # ---- branches ----------------------------------------------------------
    def _causal_conv(self, conv, x):
        """Conv1D that only looks back: pad (kernel-1) zeros on the LEFT of time."""
        x = F.pad(x.transpose(1, 2), (conv.kernel_size[0] - 1, 0))   # (B, H, T + 2)
        return self.drop(F.relu(conv(x))).transpose(1, 2)            # back to (B, T, H)

    def clinical(self, clin):
        x = self._causal_conv(self.conv1, self.clin_in(clin))
        x = self._causal_conv(self.conv2, x)
        return self.clin_gru(x)[0]                                   # h_c: (B, T, 64)

    def pattern(self, mask, log_gap):
        z = torch.stack([mask, log_gap], dim=-1)                     # (B, T, 34, 2)
        # einsum: for every variable f, multiply its [mask, gap] by ITS OWN 2x8 matrix.
        # ReLU here so the per-variable map is not just folded into the next Linear.
        e = F.relu(torch.einsum("btfi,fio->btfo", z, self.emb_w) + self.emb_b)
        x = F.relu(self.miss_in(e.flatten(2)))                       # (B, T, 34*8) -> (B, T, 64)
        return self.miss_gru(x)[0]                                   # h_m: (B, T, 64)

    def encode(self, clin, mask, log_gap):
        """Returns (h, gate); gate is None unless gated fusion is used."""
        if self.branch == "clinical":
            return self.clinical(clin), None
        if self.branch == "missing":
            return self.pattern(mask, log_gap), None
        h_c, h_m = self.clinical(clin), self.pattern(mask, log_gap)
        both = torch.cat([h_c, h_m], dim=-1)
        if self.fusion == "concat":
            return F.relu(self.fuse(both)), None
        g = torch.sigmoid(self.fuse(both))                           # 1 = trust clinical, 0 = trust pattern
        return g * h_c + (1 - g) * h_m, g

    # ---- forward -----------------------------------------------------------
    def forward(self, batch: dict, return_gate: bool = False):
        clin = torch.cat([batch[k] for k in CLINICAL_KEYS], dim=-1)
        mask = batch["masks"] * self.use_mask                        # --no_mask -> zeros
        log_gap = torch.log1p(batch["gaps"]) * self.use_gap          # --no_gap  -> zeros
        if self.window:
            h, g = self._encode_windowed(clin, mask, log_gap)
        else:
            h, g = self.encode(clin, mask, log_gap)
        logits = self.head(h).squeeze(-1)                            # (B, T)
        return (logits, g) if return_gate else logits

    def _encode_windowed(self, *inputs):
        """Each hour t sees ONLY hours t-N+1..t: cut every hour's window, encode
        each window as its own short sequence, keep the last step's output.
        Hours before admission are zero padding."""
        B, T, N = inputs[0].shape[0], inputs[0].shape[1], self.window

        def windows(x):                                              # (B, T, F) -> (B*T, N, F)
            x = F.pad(x, (0, 0, N - 1, 0)).unfold(1, N, 1)           # (B, T, F, N)
            return x.permute(0, 1, 3, 2).reshape(B * T, N, -1)

        h, g = self.encode(*map(windows, inputs))
        last = lambda y: None if y is None else y[:, -1].reshape(B, T, -1)
        return last(h), last(g)
