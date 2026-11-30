"""Style-conditioned PyTorch neural allograph generator (Phase 3).

Generates organic, non-repetitive multi-stroke human trajectories per symbol
while sharing a consistent writer-style latent vector across the whole page.
"""

import os
import numpy as np
import torch
import torch.nn as nn

from myo_handwriting.writing.allograph_engine import (
    _RAW_GLYPHS,
    _SYMBOL_ALIASES,
    _TURKISH_DIACRITICS,
    AllographProvider,
    HumanStyleAllographProvider,
    StrokeSpec,
    WriterStyle,
)

SEQ_LEN = 40
LATENT_DIM = 16


def build_symbol_vocab() -> list[str]:
    """Build deterministic ordered vocabulary covering math, Latin, and Turkish glyphs."""
    syms = list(_RAW_GLYPHS.keys()) + list(_TURKISH_DIACRITICS.keys())
    # Deduplicate preserving order
    seen: set[str] = set()
    vocab: list[str] = []
    for s in syms:
        if s not in seen:
            seen.add(s)
            vocab.append(s)
    return vocab


class NeuralAllographCVAE(nn.Module):
    """Conditional Variational Autoencoder for multi-stroke online symbol trajectories."""

    def __init__(self, num_symbols: int, seq_len: int = SEQ_LEN, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.num_symbols = num_symbols
        self.seq_len = seq_len
        self.latent_dim = latent_dim

        self.sym_emb = nn.Embedding(num_symbols, 48)

        # Encoder: (T, 4 + 48) -> BiGRU -> (mu, logvar)
        self.enc_in = nn.Sequential(nn.Linear(4 + 48, 96), nn.SiLU())
        self.enc_gru = nn.GRU(96, 96, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.enc_head = nn.Sequential(
            nn.Linear(96 * 4 + 48, 192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.SiLU(),
        )
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)

        # Sinusoidal positional embedding for decoder sequence steps
        pos = torch.linspace(0.0, 1.0, seq_len).unsqueeze(1)
        freqs = torch.arange(1, 9, dtype=torch.float32).unsqueeze(0) * np.pi
        pe = torch.cat([torch.sin(pos * freqs), torch.cos(pos * freqs)], dim=1)  # (T, 16)
        self.register_buffer("pe", pe)

        # Decoder: (sym_emb [48] + z [16]) -> aspect + 2-layer GRU -> (x, y, pen_down_logit, end_logit)
        self.cond_proj = nn.Sequential(nn.Linear(48 + latent_dim, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU())
        self.aspect_head = nn.Sequential(nn.Linear(128, 32), nn.SiLU(), nn.Linear(32, 1))
        self.dec_gru = nn.GRU(128 + 16, 160, num_layers=2, batch_first=True, dropout=0.1)
        self.dec_out = nn.Sequential(nn.Linear(160, 96), nn.SiLU(), nn.Linear(96, 4))

    def encode(self, seq: torch.Tensor, sym_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.sym_emb(sym_idx)  # (B, 48)
        emb_t = emb.unsqueeze(1).expand(-1, seq.shape[1], -1)
        h_in = self.enc_in(torch.cat([seq, emb_t], dim=-1))
        out, _ = self.enc_gru(h_in)  # (B, T, 192)
        pooled = torch.cat([out.mean(dim=1), out[:, -1, :], emb], dim=-1)
        h = self.enc_head(pooled)
        return self.fc_mu(h), torch.clamp(self.fc_logvar(h), -8.0, 4.0)

    def decode(self, sym_idx: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode (sym_idx [B], z [B, D]) -> (coords [B, T, 2], logits_pen_end [B, T, 2], aspect [B])."""
        emb = self.sym_emb(sym_idx)
        cond = self.cond_proj(torch.cat([emb, z], dim=-1))  # (B, 128)
        aspect = torch.nn.functional.softplus(self.aspect_head(cond)).squeeze(-1) + 0.18

        cond_t = cond.unsqueeze(1).expand(-1, self.seq_len, -1)
        pe_t = self.pe.unsqueeze(0).expand(cond.shape[0], -1, -1)
        dec_in = torch.cat([cond_t, pe_t], dim=-1)
        dec_h, _ = self.dec_gru(dec_in)
        raw = self.dec_out(dec_h)  # (B, T, 4)
        coords = raw[..., :2]
        logits = raw[..., 2:]  # (pen_down_logit, end_logit)
        return coords, logits, aspect

    def forward(self, seq: torch.Tensor, sym_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(seq, sym_idx)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        coords, logits, aspect = self.decode(sym_idx, z)
        return coords, logits, aspect, mu, logvar


def _smooth_interior(pts: np.ndarray) -> np.ndarray:
    """Gentle 3-tap smoothing preserving endpoints cleanly."""
    if len(pts) < 4:
        return pts
    out = pts.copy()
    out[1:-1] = 0.15 * pts[:-2] + 0.70 * pts[1:-1] + 0.15 * pts[2:]
    return out


class NeuralAllographProvider(AllographProvider):
    """AllographProvider backed by the GPU-trained NeuralAllographCVAE checkpoint."""

    def __init__(
        self,
        checkpoint_path: str | None = None,
        style: WriterStyle | None = None,
        style_seed: int = 42,
        style_temp: float = 0.25,
    ):
        self.style = style or WriterStyle()
        self.style_temp = float(style_temp)
        self._fallback = HumanStyleAllographProvider(self.style)

        if checkpoint_path is None:
            from myo_handwriting.paths import MODELS_DIR

            checkpoint_path = str(MODELS_DIR / "neural_allograph.pt")
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        self.vocab: list[str] = ckpt["vocab"]
        self.sym_to_idx: dict[str, int] = {s: i for i, s in enumerate(self.vocab)}
        self.seq_len: int = int(ckpt.get("seq_len", SEQ_LEN))
        self.latent_dim: int = int(ckpt.get("latent_dim", LATENT_DIM))

        self.model = NeuralAllographCVAE(len(self.vocab), seq_len=self.seq_len, latent_dim=self.latent_dim)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        # Persistent writer-identity latent vector so repeated glyphs belong to one writer
        z_rng = np.random.default_rng(style_seed)
        self.z_writer = torch.tensor(z_rng.normal(0.0, 0.35, size=(1, self.latent_dim)), dtype=torch.float32)

    def get_glyph(self, symbol: str, rng: np.random.Generator) -> tuple[list[StrokeSpec], float]:
        sym = _SYMBOL_ALIASES.get(symbol, symbol)
        if sym in (" ", "\t", "space"):
            return [], 0.45
        if sym not in self.sym_to_idx:
            return self._fallback.get_glyph(symbol, rng)

        idx_t = torch.tensor([self.sym_to_idx[sym]], dtype=torch.long)
        eps = torch.tensor(rng.normal(0.0, self.style_temp, size=(1, self.latent_dim)), dtype=torch.float32)
        z = self.z_writer + eps

        with torch.no_grad():
            coords, logits, aspect = self.model.decode(idx_t, z)

        pts_all = coords[0].numpy().astype(float)
        probs = torch.sigmoid(logits[0]).numpy()
        pen_down = probs[:, 0] > 0.5
        end_prob = probs[:, 1]
        aspect_w = float(aspect[0].item())

        # Truncate sequence at first end-of-glyph marker (minimum 4 samples)
        end_hits = np.where(end_prob[3:] > 0.5)[0]
        if len(end_hits) > 0:
            n_valid = int(end_hits[0]) + 4
        else:
            n_valid = self.seq_len
        pts_all = pts_all[:n_valid]
        pen_down = pen_down[:n_valid]

        # Extract contiguous pen-down strokes
        specs: list[StrokeSpec] = []
        cur_pts: list[np.ndarray] = []
        for i in range(n_valid):
            if pen_down[i]:
                cur_pts.append(pts_all[i])
            else:
                if len(cur_pts) >= 2:
                    specs.append(StrokeSpec(points=_smooth_interior(np.asarray(cur_pts))))
                cur_pts = []
        if len(cur_pts) >= 2:
            specs.append(StrokeSpec(points=_smooth_interior(np.asarray(cur_pts))))
        elif len(cur_pts) == 1 and not specs:
            specs.append(StrokeSpec(points=np.vstack([cur_pts[0], cur_pts[0] + np.array([0.02, 0.0])])))

        if not specs:
            return self._fallback.get_glyph(symbol, rng)
        return specs, max(aspect_w, 0.30)
