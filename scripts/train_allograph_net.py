"""Train the style-conditioned NeuralAllographCVAE on real human Google MathWriting symbols (GPU).

Streams isolated human online symbol InkML trajectories from Google's MathWriting dataset,
combines them with smooth structural anchors for full math + Turkish vocabulary coverage,
trains the CVAE on CUDA (RTX 4070 SUPER), saves models/neural_allograph.pt, and exports
a visual inspection sheet neural_glyphs_check.png.
"""

from collections import defaultdict
import io
import itertools
import os
import tarfile
import xml.etree.ElementTree as ET
import numpy as np
import requests
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from PIL import Image, ImageDraw

from pathlib import Path
import sys

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from myo_handwriting.paths import MODELS_DIR, RUNS_DIR
from myo_handwriting.writing.allograph_engine import HumanStyleAllographProvider, eval_catmull_rom
from myo_handwriting.writing.neural_allograph import LATENT_DIM, SEQ_LEN, NeuralAllographCVAE, build_symbol_vocab

GCS_URL = "https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz"

# Map MathWriting InkML annotation labels -> our canonical vocabulary symbols
_INKML_LABEL_MAP = {
    "\\pm": "±",
    "\\times": "×",
    "\\div": "÷",
    "\\cdot": "·",
    "\\le": "≤",
    "\\leq": "≤",
    "\\ge": "≥",
    "\\geq": "≥",
    "\\neq": "≠",
    "\\to": "→",
    "\\rightarrow": "→",
    "\\implies": "⇒",
    "\\Rightarrow": "⇒",
    "\\pi": "π",
    "\\Delta": "Δ",
    "\\alpha": "α",
    "\\beta": "β",
    "\\theta": "θ",
    "\\infty": "∞",
    "\\int": "∫",
    "\\sum": "∑",
    "\\{": "{",
    "\\}": "}",
}

_DESCENDERS = set("gjpqy,;çÇşŞ")
_X_HEIGHT = set("acemnorsuvwxzπ")
_CENTERED_OPS = set("+-=±×÷*·<>≤≥≠→⇒")
_DELIMS = set("()[]{}/∫")


def _parse_inkml_traces(xml_bytes: bytes) -> tuple[str | None, list[np.ndarray]]:
    """Extract (label, list of (M, 2) XY stroke arrays with +Y up) from an InkML file."""
    root = ET.fromstring(xml_bytes)
    label = None
    for ann in root.iter():
        if ann.tag.endswith("annotation") and ann.attrib.get("type") == "label":
            label = ann.text
            break
    if label is None:
        return None, []

    traces: list[np.ndarray] = []
    for tr in root.iter():
        if tr.tag.endswith("trace") and tr.text:
            pts: list[list[float]] = []
            for tok in tr.text.strip().split(","):
                nums = tok.strip().split()
                if len(nums) >= 2:
                    x = float(nums[0])
                    y = -float(nums[1])  # Flip InkML screen-down Y -> math +Y up
                    pts.append([x, y])
            if len(pts) >= 2:
                traces.append(np.asarray(pts, dtype=np.float32))
    return label, traces


def _normalize_symbol_strokes(sym: str, strokes: list[np.ndarray]) -> tuple[list[np.ndarray], float] | None:
    """Normalize raw InkML traces to consistent baseline & cap-height conventions."""
    all_pts = np.vstack(strokes)
    if len(all_pts) < 4:
        return None
    xmin, ymin = np.min(all_pts, axis=0)
    xmax, ymax = np.max(all_pts, axis=0)
    w_raw = float(xmax - xmin)
    h_raw = float(ymax - ymin)
    if w_raw < 1e-4 and h_raw < 1e-4:
        return None

    # Reject extreme degenerate aspect scribbles
    if sym in ("-", "=", "→", "⇒", "·", "."):
        scale = 0.56 / max(w_raw, h_raw, 1e-3)
        y_center = 0.40 if sym != "." else 0.04
        y_mid_raw = 0.5 * (ymin + ymax)
        norm = [
            np.column_stack([(s[:, 0] - xmin) * scale + 0.12, (s[:, 1] - y_mid_raw) * scale + y_center])
            for s in strokes
        ]
        aspect = float(np.clip(w_raw * scale + 0.24, 0.34, 1.20))
        return norm, aspect

    if sym in _DESCENDERS:
        y_lo, y_hi = -0.28, 0.62
    elif sym in _X_HEIGHT:
        y_lo, y_hi = 0.0, 0.58
    elif sym in _CENTERED_OPS:
        y_lo, y_hi = 0.12, 0.72
    elif sym in _DELIMS:
        y_lo, y_hi = -0.14, 1.00
    else:
        y_lo, y_hi = 0.0, 0.95

    target_h = y_hi - y_lo
    scale = target_h / max(h_raw, 0.35 * w_raw, 1e-3)
    if w_raw * scale > 1.25:
        return None

    norm = [
        np.column_stack([(s[:, 0] - xmin) * scale + 0.12, (s[:, 1] - ymin) * scale + y_lo])
        for s in strokes
    ]
    aspect = float(np.clip(w_raw * scale + 0.24, 0.35, 1.30))
    return norm, aspect


def _encode_sequence(strokes: list[np.ndarray], aspect: float, seq_len: int = SEQ_LEN) -> tuple[np.ndarray, float]:
    """Resample multi-stroke list into fixed (seq_len, 4) array: (x, y, pen_down, end_flag)."""
    # Compute arc lengths to allocate budget cleanly across strokes
    lengths: list[float] = []
    for s in strokes:
        ds = np.linalg.norm(np.diff(s, axis=0), axis=1)
        lengths.append(max(float(np.sum(ds)), 1e-3))
    n_bridges = max(len(strokes) - 1, 0)
    avail = max(seq_len - n_bridges - 1, len(strokes) * 3)
    total_l = sum(lengths)

    counts = [max(3, int(round(avail * (l / total_l)))) for l in lengths]
    while sum(counts) + n_bridges > seq_len - 1:
        max_i = int(np.argmax(counts))
        if counts[max_i] > 3:
            counts[max_i] -= 1
        else:
            break

    seq_pts: list[np.ndarray] = []
    pen_flags: list[float] = []
    for idx, (s, n_c) in enumerate(zip(strokes, counts)):
        ds = np.linalg.norm(np.diff(s, axis=0), axis=1)
        u_arc = np.concatenate([[0.0], np.cumsum(ds) / max(float(np.sum(ds)), 1e-6)])
        u_grid = np.linspace(0.0, 1.0, n_c)
        rx = np.interp(u_grid, u_arc, s[:, 0])
        ry = np.interp(u_grid, u_arc, s[:, 1])
        for px, py in zip(rx, ry):
            seq_pts.append(np.array([px, py], dtype=np.float32))
            pen_flags.append(1.0)
        if idx + 1 < len(strokes):
            # Single pen-up bridge point between strokes
            mid = 0.5 * (strokes[idx][-1] + strokes[idx + 1][0])
            seq_pts.append(mid.astype(np.float32))
            pen_flags.append(0.0)

    n_valid = min(len(seq_pts), seq_len)
    out = np.zeros((seq_len, 4), dtype=np.float32)
    for i in range(n_valid):
        out[i, 0] = seq_pts[i][0]
        out[i, 1] = seq_pts[i][1]
        out[i, 2] = pen_flags[i]
        out[i, 3] = 1.0 if i == n_valid - 1 else 0.0
    if n_valid < seq_len:
        out[n_valid:, 0] = seq_pts[n_valid - 1][0]
        out[n_valid:, 1] = seq_pts[n_valid - 1][1]
        out[n_valid:, 2] = 0.0
        out[n_valid:, 3] = 1.0
    return out, float(aspect)


def collect_mathwriting_symbols(
    vocab: list[str],
    cache_path: str,
    max_per_sym: int = 160,
    max_stream_files: int = 38000,
) -> dict[str, list[tuple[np.ndarray, float]]]:
    """Stream real human InkML symbols from MathWriting-2024 GCS archive (cached locally)."""
    if os.path.exists(cache_path):
        print(f"Loading cached MathWriting symbols from {cache_path}...")
        return torch.load(cache_path, weights_only=False)

    vocab_set = set(vocab)
    collected: dict[str, list[tuple[np.ndarray, float]]] = defaultdict(list)
    print(f"Streaming human InkML symbols from {GCS_URL} (stopping at {max_stream_files} symbol files)...")

    seen_files = 0
    resp = requests.get(GCS_URL, stream=True, timeout=30)
    resp.raise_for_status()
    tf = tarfile.open(fileobj=resp.raw, mode="r|gz")
    try:
        for member in tf:
            if not member.isfile():
                continue
            if "/symbols/" in member.name and member.name.endswith(".inkml"):
                seen_files += 1
                fobj = tf.extractfile(member)
                if fobj is not None:
                    raw_lbl, traces = _parse_inkml_traces(fobj.read())
                    if raw_lbl and traces:
                        sym = _INKML_LABEL_MAP.get(raw_lbl, raw_lbl)
                        if sym in vocab_set and len(collected[sym]) < max_per_sym:
                            norm = _normalize_symbol_strokes(sym, traces)
                            if norm is not None:
                                seq, asp = _encode_sequence(norm[0], norm[1])
                                collected[sym].append((seq, asp))
                if seen_files % 5000 == 0:
                    print(f"  streamed {seen_files} symbol InkMLs -> {sum(len(v) for v in collected.values())} kept across {len(collected)} symbols")
                if seen_files >= max_stream_files:
                    break
            elif seen_files > 100 and "/symbols/" not in member.name:
                # Reached end of symbols/ folder in tar stream
                break
    finally:
        tf.close()
        resp.close()

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(dict(collected), cache_path)
    print(f"Cached {sum(len(v) for v in collected.values())} real human samples across {len(collected)} symbols.")
    return dict(collected)


def _extract_strokes_from_seq(seq: np.ndarray) -> list[np.ndarray]:
    """Recover contiguous pen-down strokes from an encoded (T, 4) sequence."""
    strokes: list[np.ndarray] = []
    cur: list[np.ndarray] = []
    for row in seq:
        if row[3] > 0.5 and len(cur) > 0 and row[2] < 0.5:
            break
        if row[2] > 0.5:
            cur.append(row[:2])
        else:
            if len(cur) >= 2:
                strokes.append(np.asarray(cur, dtype=np.float32))
            cur = []
    if len(cur) >= 2:
        strokes.append(np.asarray(cur, dtype=np.float32))
    return strokes


def _align_real_sample(
    sym: str,
    real_seq: np.ndarray,
    aspect: float,
    proto_seq: np.ndarray,
    proto_n_strokes: int,
) -> tuple[list[np.ndarray], float, float] | None:
    """Align stroke ordering/direction of a real human sample to canonical motor topology.

    Preserves 100% of the human writer's spatial stroke geometry while preventing
    opposite traversal directions (e.g. CW vs CCW '0', bottom-up '9', flipped '=')
    from colliding into averaged crossing artifacts at decoding time.
    """
    strokes = _extract_strokes_from_seq(real_seq)
    if not strokes or len(strokes) != proto_n_strokes or len(strokes) > 3:
        return None

    proto_xy = proto_seq[:, :2]
    best_dist = float("inf")
    best_strokes: list[np.ndarray] | None = None

    k = len(strokes)
    for perm in itertools.permutations(range(k)):
        for flips in itertools.product([False, True], repeat=k):
            cand = [strokes[perm[i]][::-1] if flips[i] else strokes[perm[i]] for i in range(k)]
            # For single closed loops ('0', 'O', 'o', 'Δ'), align phase start around loop
            if k == 1 and (sym in ("0", "O", "o", "Δ") or np.linalg.norm(cand[0][-1] - cand[0][0]) < 0.22):
                s0 = cand[0]
                n_pts = len(s0)
                for shift in range(0, n_pts, max(1, n_pts // 8)):
                    rolled = np.roll(s0, -shift, axis=0)
                    enc, _ = _encode_sequence([rolled], aspect)
                    d = float(np.mean(np.linalg.norm(enc[:, :2] - proto_xy, axis=-1)))
                    if d < best_dist:
                        best_dist = d
                        best_strokes = [rolled]
            else:
                enc, _ = _encode_sequence(cand, aspect)
                d = float(np.mean(np.linalg.norm(enc[:, :2] - proto_xy, axis=-1)))
                if d < best_dist:
                    best_dist = d
                    best_strokes = cand

    max_allowed = 0.26 if k >= 2 else 0.24
    if best_strokes is None or best_dist > max_allowed:
        return None
    return best_strokes, float(aspect), best_dist


def build_training_dataset(
    vocab: list[str],
    real_data: dict[str, list[tuple[np.ndarray, float]]],
    min_per_sym: int = 120,
    anchor_per_sym: int = 36,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Combine topologically aligned real MathWriting human samples with smooth anchors."""
    sym_to_idx = {s: i for i, s in enumerate(vocab)}
    proc = HumanStyleAllographProvider()
    rng = np.random.default_rng(1234)

    seqs, aspects, labels = [], [], []
    real_count, aug_count = 0, 0

    for sym in vocab:
        idx = sym_to_idx[sym]
        # Canonical neutral prototype for topological stroke alignment
        proto_specs, proto_asp = proc.get_glyph(sym, np.random.default_rng(7))
        if not proto_specs:
            continue
        proto_curves = [eval_catmull_rom(sp.points, cusps=sp.cusps, samples_per_seg=10) for sp in proto_specs]
        proto_seq, _ = _encode_sequence(proto_curves, proto_asp)

        aligned_real: list[tuple[list[np.ndarray], float]] = []
        for seq_raw, asp_raw in real_data.get(sym, []):
            res = _align_real_sample(sym, seq_raw, asp_raw, proto_seq, len(proto_specs))
            if res is not None:
                aligned_real.append((res[0], res[1]))

        # Include each aligned real human sample plus mild intra-writer affine variations
        for strokes_r, asp_r in aligned_real:
            seq_r, enc_asp = _encode_sequence(strokes_r, asp_r)
            seqs.append(seq_r)
            aspects.append(enc_asp)
            labels.append(idx)
            real_count += 1
            for _ in range(2):
                sx = float(rng.uniform(0.95, 1.05))
                sy = float(rng.uniform(0.96, 1.04))
                sh = float(rng.uniform(-0.06, 0.06))
                jit = [
                    np.column_stack([s[:, 0] * sx + s[:, 1] * sh, s[:, 1] * sy]).astype(np.float32)
                    for s in strokes_r
                ]
                s_j, a_j = _encode_sequence(jit, float(np.clip(asp_r * sx, 0.30, 1.35)))
                seqs.append(s_j)
                aspects.append(a_j)
                labels.append(idx)
                real_count += 1

        # Add clean structural anchors + fill underrepresented glyphs (e.g. Turkish, '⇒')
        n_proc = max(anchor_per_sym, min_per_sym - len(aligned_real) * 3)
        for _ in range(n_proc):
            specs, asp = proc.get_glyph(sym, rng)
            if not specs:
                continue
            curves = [eval_catmull_rom(sp.points, cusps=sp.cusps, samples_per_seg=10) for sp in specs]
            seq, enc_asp = _encode_sequence(curves, asp)
            seqs.append(seq)
            aspects.append(enc_asp)
            labels.append(idx)
            aug_count += 1

    return (
        np.asarray(seqs, dtype=np.float32),
        np.asarray(aspects, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
        real_count,
        aug_count,
    )


def save_validation_grid(model: NeuralAllographCVAE, vocab: list[str], out_path: str) -> None:
    """Render 3 sampled neural handwriting variations across 40 math & Turkish glyphs."""
    model.eval()
    device = next(model.parameters()).device
    sample_syms = [
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        "x", "y", "z", "a", "b", "c", "d", "e", "f", "m",
        "n", "s", "t", "ç", "ğ", "ı", "ö", "ş", "ü", "π",
        "Δ", "+", "-", "=", "±", "(", ")", "[", "]", "⇒",
    ]
    sym_to_idx = {s: i for i, s in enumerate(vocab)}

    cols = 10
    rows = 4
    n_vars = 3
    cell_w, cell_h = 140, 165
    img = Image.new("RGB", (cols * cell_w, rows * cell_h), (250, 248, 242))
    draw = ImageDraw.Draw(img)

    rng = np.random.default_rng(77)
    z_base = rng.normal(0.0, 0.30, size=(1, LATENT_DIM)).astype(np.float32)

    for idx, sym in enumerate(sample_syms):
        r = idx // cols
        c = idx % cols
        bx = c * cell_w + 14
        by = r * cell_h + 12
        draw.rectangle([c * cell_w + 4, r * cell_h + 4, (c + 1) * cell_w - 4, (r + 1) * cell_h - 4], outline=(220, 220, 226))
        draw.text((bx, by), sym, fill=(100, 105, 118))

        s_idx = torch.tensor([sym_to_idx[sym]], dtype=torch.long, device=device)
        for v in range(n_vars):
            z = torch.tensor(z_base + rng.normal(0.0, 0.22, size=(1, LATENT_DIM)).astype(np.float32), device=device)
            with torch.no_grad():
                coords, logits, _ = model.decode(s_idx, z)
            pts = coords[0].cpu().numpy()
            probs = torch.sigmoid(logits[0]).cpu().numpy()
            end_hits = np.where(probs[3:, 1] > 0.5)[0]
            nv = int(end_hits[0]) + 4 if len(end_hits) > 0 else SEQ_LEN

            ox = c * cell_w + 18 + v * 38
            oy_base = r * cell_h + 124
            scale = 40.0
            prev = None
            for i in range(nv):
                if probs[i, 0] > 0.5:
                    px = ox + pts[i, 0] * scale
                    py = oy_base - pts[i, 1] * scale
                    if prev is not None:
                        draw.line([prev, (px, py)], fill=(20, 40, 120), width=2)
                    prev = (px, py)
                else:
                    prev = None

    img.save(out_path)
    print(f"Saved neural glyph validation grid: {out_path}")


def main() -> None:
    models_dir = str(MODELS_DIR)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(RUNS_DIR, exist_ok=True)
    cache_path = str(MODELS_DIR / "mathwriting_symbols_cache.pt")
    ckpt_path = str(MODELS_DIR / "neural_allograph.pt")
    grid_path = str(RUNS_DIR / "neural_glyphs_check.png")

    vocab = build_symbol_vocab()
    real_data = collect_mathwriting_symbols(vocab, cache_path=cache_path)
    seqs, aspects, labels, real_n, aug_n = build_training_dataset(vocab, real_data)
    print(f"Training corpus: total={len(seqs)} | real_human_samples={real_n} | structural_anchor_samples={aug_n} | vocab={len(vocab)}")

    # Shuffle and 95/5 train/val split
    perm = np.random.default_rng(42).permutation(len(seqs))
    n_val = max(int(0.05 * len(seqs)), 100)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    tr_ds = TensorDataset(torch.from_numpy(seqs[tr_idx]), torch.from_numpy(aspects[tr_idx]), torch.from_numpy(labels[tr_idx]))
    va_ds = TensorDataset(torch.from_numpy(seqs[val_idx]), torch.from_numpy(aspects[val_idx]), torch.from_numpy(labels[val_idx]))
    tr_loader = DataLoader(tr_ds, batch_size=256, shuffle=True, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=256, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training NeuralAllographCVAE on {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    model = NeuralAllographCVAE(num_symbols=len(vocab), seq_len=SEQ_LEN, latent_dim=LATENT_DIM).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    epochs = 100
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    huber = nn.SmoothL1Loss(beta=0.05, reduction="none")
    bce = nn.BCEWithLogitsLoss()

    best_val = float("inf")
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        beta_kl = 0.022 * min(1.0, ep / 30.0)
        tr_loss = 0.0
        for b_seq, b_asp, b_lbl in tr_loader:
            b_seq, b_asp, b_lbl = b_seq.to(device), b_asp.to(device), b_lbl.to(device)
            coords, logits, pred_asp, mu, logvar = model(b_seq, b_lbl)

            # Weight active coordinates higher than padded end tail
            active_mask = (1.0 - b_seq[..., 3:4]) + 0.15
            l_coord = (huber(coords, b_seq[..., :2]) * active_mask).mean()
            l_state = bce(logits, b_seq[..., 2:])
            l_asp = nn.functional.smooth_l1_loss(pred_asp, b_asp)
            # Curvature smoothness ONLY within contiguous pen-down strokes (never across bridges)
            pd_mask = (
                b_seq[:, 2:, 2:3]
                * b_seq[:, 1:-1, 2:3]
                * b_seq[:, :-2, 2:3]
                * (1.0 - b_seq[:, 2:, 3:4])
            )
            d2 = coords[:, 2:, :] - 2.0 * coords[:, 1:-1, :] + coords[:, :-2, :]
            l_smooth = (d2**2 * pd_mask).sum() / pd_mask.sum().clamp(min=1.0)
            l_kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())

            loss = 12.0 * l_coord + 0.45 * l_state + 0.35 * l_asp + 3.0 * l_smooth + beta_kl * l_kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += float(loss.item()) * len(b_seq)

        sched.step()
        tr_loss /= len(tr_ds)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for b_seq, b_asp, b_lbl in va_loader:
                b_seq, b_asp, b_lbl = b_seq.to(device), b_asp.to(device), b_lbl.to(device)
                coords, logits, pred_asp, mu, logvar = model(b_seq, b_lbl)
                active_mask = (1.0 - b_seq[..., 3:4]) + 0.15
                l_coord = (huber(coords, b_seq[..., :2]) * active_mask).mean()
                l_state = bce(logits, b_seq[..., 2:])
                l_asp = nn.functional.smooth_l1_loss(pred_asp, b_asp)
                loss = 12.0 * l_coord + 0.45 * l_state + 0.35 * l_asp
                va_loss += float(loss.item()) * len(b_seq)
        va_loss /= len(va_ds)

        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep % 15 == 0 or ep == 1 or ep == epochs:
            print(f"Epoch {ep:3d}/{epochs} | train_loss={tr_loss:.4f} | val_recon={va_loss:.4f}")

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save(
        {
            "vocab": vocab,
            "seq_len": SEQ_LEN,
            "latent_dim": LATENT_DIM,
            "state_dict": best_state,
            "real_human_samples": real_n,
            "structural_anchor_samples": aug_n,
            "best_val_recon": best_val,
        },
        ckpt_path,
    )
    print(f"Saved neural checkpoint: {ckpt_path} (best val_recon={best_val:.4f})")
    save_validation_grid(model, vocab, grid_path)


if __name__ == "__main__":
    main()
