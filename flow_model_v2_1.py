#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Flow Matching Transformer (v2.1).

Goals (per user request):
  1) Fix fatal issues in the original flow_model.py
     - Dataset: events with exactly max_particles were returned as all-zeros.
     - main(): referenced an undefined `samples` variable.
  2) Rebuild the dataset to follow `transformer_v6_4.py`'s per-particle 4D layout,
     but use a flow-friendly representation that avoids the phi periodic cut:
       per-particle features = 4 dims
         [Log_dT, Px, Py, Pz]
     and return (features, stop_flags, mask) like transformer_v6_4.py.
  3) Variable event length:
     - Keep ONLY the empirical scheme: sample event lengths from the real dataset
       length histogram (no learned length model).
  4) Training/validation:
     - Every epoch, compute validation loss.
     - Save ONLY the best checkpoint (lowest validation loss).
  5) Every epoch, generate ONE comparison plot (empirical), with the same
     6-subplot layout as `transformer_v6_4.py`:
       Time, Multiplicity, Eta, pT, Phi, and (Time vs Eta) 2D.
"""

import os
import math
import socket
import argparse
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup


# =============================================================================
# Section 1: Configuration / Paths
# =============================================================================

torch.manual_seed(462)
np.random.seed(462)


class Config:
    # Keep the same default as transformer_v6_4.py, but add local fallbacks.
    data_path = "/data/home/hzshi/diffusion/emission_data_v5.txt"
    output_dir = "/data/home/hzshi/diffusion/flow_matching_outputs_v2_8gpu"

    # Global batch size (will be divided across GPUs like transformer_v6_4.py).
    batch_size = 512
    epochs = 1000
    lr = 1e-4
    weight_decay = 1e-5

    hidden_dim = 256
    max_particles_per_event = 100
    feature_dim = 4  # [Log_dT, Px, Py, Pz]

    # DDP settings (single node). Default GPU count is 8 (as requested).
    num_gpus = 8
    ddp_backend = "nccl"  # "nccl" for GPUs, "gloo" fallback for CPU.
    master_addr = "127.0.0.1"
    master_port = 29500

    ode_steps = 100
    gen_batch_size = 16384  # Per-GPU batch size for generation (prevents OOM when num_samples is large)
    num_samples_per_epoch = gen_batch_size * num_gpus * 5  # Total samples to generate per epoch for plotting

    # Train/val split (event-level).
    val_fraction = 0.1
    split_seed = 12345

    num_workers = 4

    # NOTE: under DDP, each rank will set its own device; this is only a fallback.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_paths() -> None:
    # Data path fallback (same idea as transformer_v6_4.py).
    if not os.path.exists(Config.data_path):
        candidate = os.path.join(os.getcwd(), os.path.basename(Config.data_path))
        if os.path.exists(candidate):
            print(f"[config] Data path not found ({Config.data_path}); falling back to {candidate}")
            Config.data_path = candidate
        else:
            raise FileNotFoundError(f"Training data file not found: {Config.data_path}")

    # Output dir fallback (needed on machines without /data/home/...).
    try:
        os.makedirs(Config.output_dir, exist_ok=True)
    except Exception as e:
        fallback = os.path.join(os.getcwd(), os.path.basename(Config.output_dir))
        print(f"[config] Cannot create output_dir ({Config.output_dir}): {e}. Falling back to {fallback}")
        Config.output_dir = fallback
        os.makedirs(Config.output_dir, exist_ok=True)


_resolve_paths()


# =============================================================================
# Section 1.1: DDP Utilities (modeled after transformer_v6_4.py)
# =============================================================================

def _find_free_port() -> int:
    """Find an available TCP port for initializing a local process group."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return int(s.getsockname()[1])


def setup_distributed(rank: int, world_size: int, local_rank: int) -> torch.device:
    """Initialize torch.distributed and set the current CUDA device."""
    if world_size <= 1:
        return Config.device

    backend = Config.ddp_backend
    if backend == "nccl" and not torch.cuda.is_available():
        backend = "gloo"

    dist.init_process_group(
        backend=backend,
        init_method="env://",
        world_size=world_size,
        rank=rank,
    )

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        return torch.device(f"cuda:{local_rank}")

    return torch.device("cpu")


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    return rank == 0


def synchronize() -> None:
    if dist.is_initialized():
        dist.barrier()


def reduce_tensor(tensor: torch.Tensor, world_size: int) -> torch.Tensor:
    """Average-reduce a scalar tensor across all ranks."""
    if world_size <= 1:
        return tensor
    rt = tensor.detach().clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= world_size
    return rt


def gather_objects(obj, world_size: int, rank: int):
    """Gather Python objects from all ranks to rank 0 (like transformer_v6_4.py)."""
    if world_size <= 1:
        return [obj]
    if rank == 0:
        gathered = [None] * world_size
        dist.gather_object(obj, gathered, dst=0)
        return gathered
    dist.gather_object(obj, dst=0)
    return []


# =============================================================================
# Section 2: Feature Transform (4D per particle; flow-friendly)
# =============================================================================

class PhysicsFeatureTransformer:
    """Transforms raw particle kinematics to a flow-friendly feature space.

    For a flow model, treating phi as a 1D variable in [-pi, pi] introduces an
    artificial discontinuity at the boundary. Instead we learn in Cartesian
    momentum components (px, py, pz) and only compute (pT, eta, phi) for plots.
    """

    EPSILON = 1e-8
    FEATURE_NAMES = ["Log_dT", "Px", "Py", "Pz"]

    @staticmethod
    def compute_delta_time(times: np.ndarray) -> np.ndarray:
        delta_times = np.diff(times, prepend=0.0)
        return np.log(delta_times + PhysicsFeatureTransformer.EPSILON)

    @classmethod
    def transform_event(cls, particles: np.ndarray) -> np.ndarray:
        # particles: columns = [time, p0, px, py, pz, ...]
        time_order = np.argsort(particles[:, 0])
        particles = particles[time_order]

        times = particles[:, 0]
        px, py, pz = particles[:, 2], particles[:, 3], particles[:, 4]

        log_dt = cls.compute_delta_time(times)
        return np.stack([log_dt, px, py, pz], axis=1).astype(np.float32)


# =============================================================================
# Section 3: Dataset (match transformer_v6_4.py return structure)
# =============================================================================

class ParticleShowerDataset(Dataset):
    """
    Returns the same tuple structure as transformer_v6_4.py:
      (features, stop_flags, mask)

    - features: (max_particles, 4) float32  [Log_dT, Px, Py, Pz]
    - stop_flags: (max_particles,) int64    (1=continue, 0=stop/pad)
    - mask: (max_particles,) float32       (1=valid, 0=pad)
    """

    def __init__(self, data_path: str, max_particles: int):
        self.data_path = data_path
        self.max_particles = max_particles
        self.feature_dim = len(PhysicsFeatureTransformer.FEATURE_NAMES)

        print(f"[data] Loading data from {data_path}")
        raw_data = np.loadtxt(data_path, delimiter=",", skiprows=1)
        print(f"[data] Loaded {len(raw_data)} particles")

        events_raw: Dict[int, List[np.ndarray]] = {}
        for row in raw_data:
            shower_id = int(row[0])
            events_raw.setdefault(shower_id, []).append(row[1:7].copy())

        self.events: Dict[int, np.ndarray] = {}
        particle_counts: List[int] = []

        for event_id, particles_list in events_raw.items():
            particles = np.array(particles_list, dtype=np.float32)
            transformed = PhysicsFeatureTransformer.transform_event(particles)
            if transformed.shape[0] == 0:
                continue

            # Keep the first max_particles particles in time order (same idea as transformer).
            if transformed.shape[0] > self.max_particles:
                transformed = transformed[: self.max_particles]

            self.events[event_id] = transformed
            particle_counts.append(int(transformed.shape[0]))

        self.event_ids = list(self.events.keys())
        self.particle_counts = np.array(particle_counts, dtype=np.int64)
        self.particle_count_distribution = self._compute_count_distribution()

        print(f"[data] Prepared {len(self.event_ids)} events")
        if len(self.particle_counts) > 0:
            print(
                "[data] Particle count stats: "
                f"min={self.particle_counts.min()}, max={self.particle_counts.max()}, "
                f"mean={self.particle_counts.mean():.1f}, std={self.particle_counts.std():.1f}"
            )

    def _compute_count_distribution(self) -> Dict[str, np.ndarray]:
        unique, freq = np.unique(self.particle_counts, return_counts=True)
        prob = freq / freq.sum() if freq.sum() > 0 else np.ones_like(freq, dtype=np.float64) / max(len(freq), 1)
        return {"counts": unique, "probabilities": prob}

    def sample_particle_count(self, batch_size: int) -> np.ndarray:
        return np.random.choice(
            self.particle_count_distribution["counts"],
            size=batch_size,
            p=self.particle_count_distribution["probabilities"],
        )

    def __len__(self) -> int:
        return len(self.event_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        event_id = self.event_ids[idx]
        continuous_features = self.events[event_id]

        actual_length = min(len(continuous_features), self.max_particles)

        features = np.zeros((self.max_particles, self.feature_dim), dtype=np.float32)
        stop_flags = np.zeros(self.max_particles, dtype=np.int64)
        mask = np.zeros(self.max_particles, dtype=np.float32)

        if actual_length > 0:
            features[:actual_length, :] = continuous_features[:actual_length, :]
            mask[:actual_length] = 1.0

            # Stop flags (same convention as transformer_v6_4.py).
            if actual_length > 1:
                stop_flags[: actual_length - 1] = 1
            stop_flags[actual_length - 1] = 0

        return torch.from_numpy(features), torch.from_numpy(stop_flags), torch.from_numpy(mask)


# =============================================================================
# Section 4: Model (Flow Matching on 4D per-particle features)
# =============================================================================

class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding (particle index within event)."""

    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-(math.log(10000.0) / d_model)))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal embedding for the continuous time variable t in [0,1]."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        half_dim = self.dim // 2
        scale = math.log(10000.0) / (half_dim - 1)
        freqs = torch.exp(torch.arange(half_dim, device=device) * -scale)
        args = x[:, None] * freqs[None, :]
        return torch.cat((args.sin(), args.cos()), dim=-1)


class FlowMatchingTransformer(nn.Module):
    """Transformer encoder predicting the rectified-flow velocity field v(x_t, t)."""

    def __init__(self, feature_dim: int, hidden_dim: int, max_particles: int):
        super().__init__()

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        self.feature_embedding = nn.Linear(feature_dim, hidden_dim)
        self.positional_encoding = PositionalEncoding(hidden_dim, max_particles)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=8,
            dim_feedforward=hidden_dim * 4,
            batch_first=True,
            dropout=0.1,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=6)

        self.velocity_predictor = nn.Sequential(
            nn.Linear(hidden_dim + feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, feature_dim),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B, N, D)
        x_original = x
        t_emb = self.time_mlp(t)  # (B, H)

        x_emb = self.feature_embedding(x)
        x_encoded = self.positional_encoding(x_emb) + t_emb.unsqueeze(1)

        # Transformer uses True for padding positions.
        attn_mask = (~mask.bool()) if mask is not None else None
        x_transformed = self.transformer(x_encoded, src_key_padding_mask=attn_mask)

        x_combined = torch.cat([x_transformed, x_original], dim=-1)
        return self.velocity_predictor(x_combined)


class FlowMatching:
    """Conditional flow matching with linear interpolation path x_t."""

    def sample_time(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.rand(batch_size, device=device)

    def compute_flow(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        t = t.view(-1, 1, 1)
        x_t = t * x1 + (1.0 - t) * x0
        v_target = x1 - x0
        return x_t, v_target

    def loss(self, model: nn.Module, x1: torch.Tensor, mask: Optional[torch.Tensor], device: torch.device) -> torch.Tensor:
        batch_size = x1.shape[0]
        t = self.sample_time(batch_size, device)
        x0 = torch.randn_like(x1)
        x_t, v_target = self.compute_flow(x0, x1, t)
        v_pred = model(x_t, t, mask)

        if mask is None:
            return F.mse_loss(v_pred, v_target)

        w = mask.unsqueeze(-1)  # (B, N, 1)
        denom = w.sum().clamp(min=1.0)
        return ((v_pred - v_target) ** 2 * w).sum() / denom


# =============================================================================
# Section 5: Generation (Euler ODE) + Feature -> Physics conversion
# =============================================================================

class ODESolver:
    """Euler solver for dx/dt = v_theta(x,t)."""

    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model
        self.device = device

    @torch.no_grad()
    def sample_with_lengths(
        self,
        lengths: np.ndarray,
        feature_dim: int,
        max_particles: int,
        num_steps: int,
        show_progress: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self.model.eval()

        lengths = np.asarray(lengths, dtype=np.int64)
        batch_size = int(lengths.shape[0])

        x = torch.randn(batch_size, max_particles, feature_dim, device=self.device)
        mask = torch.zeros(batch_size, max_particles, device=self.device)
        for i, L in enumerate(lengths):
            L = int(np.clip(L, 1, max_particles))
            mask[i, :L] = 1.0

        dt = 1.0 / float(num_steps)
        iterator = range(num_steps)
        if show_progress:
            iterator = tqdm(iterator, desc="Generating", leave=False)

        for step in iterator:
            t = torch.full((batch_size,), step * dt, device=self.device)
            v = self.model(x, t, mask)
            x = x + v * dt * mask.unsqueeze(-1)

        return x, mask


@torch.no_grad()
def features_to_physics_events(features: torch.Tensor, lengths: np.ndarray) -> List[np.ndarray]:
    """
    Convert model features [log_dt, px, py, pz] to the physical event format
    used by `transformer_v6_4.py` plotting utilities:
        [time_abs, E(=1), px, py, pz, eta]
    """
    log_dt = features[..., 0]
    px = features[..., 1]
    py = features[..., 2]
    pz = features[..., 3]

    dt = torch.exp(log_dt)
    time_abs = torch.cumsum(dt, dim=1)

    # Derived kinematics for plotting (real data uses the same definitions).
    pt = torch.sqrt(px**2 + py**2)
    theta = torch.atan2(pt, pz)
    theta_safe = torch.where(theta < 0, theta + math.pi, theta)
    eta = -torch.log(torch.tan(theta_safe / 2.0 + 1e-8))
    E = torch.ones_like(time_abs)

    phys = torch.stack([time_abs, E, px, py, pz, eta], dim=-1)  # (B, N, 6)
    phys_np = phys.cpu().numpy().astype(np.float32)

    lengths = np.asarray(lengths, dtype=np.int64)
    events: List[np.ndarray] = []
    for i, L in enumerate(lengths):
        L = int(max(L, 0))
        events.append(phys_np[i, :L, :])
    return events


# =============================================================================
# Section 6: Plotting (same 6-subplot layout as transformer_v6_4.py)
# =============================================================================

class DistributionAnalyzer:
    """Standalone plotting utilities (copied/trimmed from transformer_v6_4.py)."""

    # Cache to avoid repeatedly loading and preprocessing the (large) real dataset
    # on every epoch when generating comparison plots.
    _REAL_CACHE: Dict[Tuple[str, int], Tuple[
        List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray], int, int
    ]] = {}

    # Paper-facing legend labels (avoid generic "real"/"generated").
    _PAPER_REAL_LABEL = "ngl-resum"
    _PAPER_MODEL_LABEL = "flow-matching"

    # -------------------------------------------------------------------------
    # Paper-quality comparison plot (time + rapidity only; outline style)
    # -------------------------------------------------------------------------

    @staticmethod
    def _calculate_rapidity(E: np.ndarray, pz: np.ndarray) -> np.ndarray:
        """Rapidity y = 0.5 ln((E+pz)/(E-pz)) implemented as arctanh(pz/E)."""
        eps = 1e-10
        E_safe = np.maximum(np.abs(E), eps)
        ratio = np.clip(pz / E_safe, -1 + eps, 1 - eps)
        return np.arctanh(ratio)

    @staticmethod
    def _load_real_particles_time_rapidity(
        data_path: str,
        max_particles: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load real CSV and return flattened per-particle arrays for:
          - absolute time
          - rapidity y (computed with E=|p|)

        Only keeps the first max_particles particles per event.
        """
        # Expected CSV columns (by usage elsewhere in this file):
        #   0: event_id, 1: time, 3: px, 4: py, 5: pz
        usecols = (0, 1, 3, 4, 5)
        data = np.loadtxt(
            data_path, delimiter=",", skiprows=1, usecols=usecols, dtype=np.float32
        )
        if data.size == 0:
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

        event_ids = data[:, 0].astype(np.int64)
        sort_idx = np.argsort(event_ids, kind="stable")
        data = data[sort_idx]
        event_ids = event_ids[sort_idx]

        # Keep first max_particles per event (in this sorted view).
        _, event_counts = np.unique(event_ids, return_counts=True)
        starts = np.repeat(np.cumsum(np.r_[0, event_counts[:-1]]), event_counts)
        within_event_idx = np.arange(len(event_ids), dtype=np.int64) - starts
        valid_mask = within_event_idx < max_particles
        data = data[valid_mask]

        if data.size == 0:
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

        times = data[:, 1].astype(np.float32)
        px = data[:, 2].astype(np.float32)
        py = data[:, 3].astype(np.float32)
        pz = data[:, 4].astype(np.float32)
        E = np.sqrt(px**2 + py**2 + pz**2).astype(np.float32)
        rapidity = DistributionAnalyzer._calculate_rapidity(E, pz).astype(np.float32)

        return times, rapidity

    @staticmethod
    def _load_generated_particles_time_rapidity(
        generated_events: List[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert generated events (list of (n,6) arrays) to flattened arrays of:
          - absolute time
          - rapidity y (computed with E=|p|; do not use the stored E column)
        """
        if not generated_events:
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

        all_gen = np.concatenate(generated_events, axis=0)
        if all_gen.size == 0:
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

        times = all_gen[:, 0].astype(np.float32)
        px = all_gen[:, 2].astype(np.float32)
        py = all_gen[:, 3].astype(np.float32)
        pz = all_gen[:, 4].astype(np.float32)
        E = np.sqrt(px**2 + py**2 + pz**2).astype(np.float32)
        rapidity = DistributionAnalyzer._calculate_rapidity(E, pz).astype(np.float32)

        return times, rapidity

    @staticmethod
    def compare_distributions_paper(
        real_data_path: str,
        generated_events: List[np.ndarray],
        save_path: str,
        max_particles: int = 100,
        time_bins: int = 128,
        time_range: Tuple[float, float] = (0.0, 0.25),
        rapidity_bins: int = 128,
        rapidity_range: Tuple[float, float] = (-10.0, 10.0),
        title: Optional[str] = None,
        real_label: str = _PAPER_REAL_LABEL,
        model_label: str = _PAPER_MODEL_LABEL,
    ) -> None:
        """
        Paper-quality comparison plot:
          - left: time distribution (outline only)
          - right: rapidity distribution (outline only)

        No fills, no errorbars.
        """
        import matplotlib as mpl

        real_time, real_y = DistributionAnalyzer._load_real_particles_time_rapidity(
            real_data_path, max_particles=max_particles
        )
        gen_time, gen_y = DistributionAnalyzer._load_generated_particles_time_rapidity(generated_events)

        if real_time.size == 0 or gen_time.size == 0:
            print("[paper-compare] Empty real or generated data; skipping plot.")
            return

        paper_rc = {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 12,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "legend.fontsize": 11,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "axes.linewidth": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }

        def _set_line_ylim_not_from_zero(ax: plt.Axes, h1: np.ndarray, h2: np.ndarray) -> None:
            pos = np.concatenate([h1[h1 > 0.0], h2[h2 > 0.0]])
            if pos.size == 0:
                return
            y_lo = float(np.percentile(pos, 5))
            y_hi = float(np.max(pos))
            if not np.isfinite(y_lo) or not np.isfinite(y_hi) or y_hi <= 0.0:
                return
            ymin = max(0.5 * y_lo, 0.1 * np.min(pos))
            ymax = 1.05 * y_hi
            if ymin < ymax:
                ax.set_ylim(ymin, ymax)

        # Precompute histogram heights with fixed bin edges and plot with ax.step to
        # avoid boundary "closure" segments (e.g. a vertical line at t=0).
        time_edges = np.linspace(time_range[0], time_range[1], time_bins + 1, dtype=np.float64)
        rap_edges = np.linspace(rapidity_range[0], rapidity_range[1], rapidity_bins + 1, dtype=np.float64)

        real_time_h, _ = np.histogram(real_time, bins=time_edges, density=True)
        gen_time_h, _ = np.histogram(gen_time, bins=time_edges, density=True)
        real_y_h, _ = np.histogram(real_y, bins=rap_edges, density=True)
        gen_y_h, _ = np.histogram(gen_y, bins=rap_edges, density=True)

        with mpl.rc_context(paper_rc):
            fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)

            real_color = "blue"
            gen_color = "orange"

            axes[0].step(
                time_edges,
                np.r_[real_time_h, real_time_h[-1]],
                where="post",
                linewidth=1.5,
                color=real_color,
                label=real_label,
            )
            axes[0].step(
                time_edges,
                np.r_[gen_time_h, gen_time_h[-1]],
                where="post",
                linewidth=1.5,
                color=gen_color,
                label=model_label,
            )
            axes[0].set_xlabel(r"$t$")
            axes[0].set_ylabel("Density")
            _set_line_ylim_not_from_zero(axes[0], real_time_h, gen_time_h)

            axes[1].step(
                rap_edges,
                np.r_[real_y_h, real_y_h[-1]],
                where="post",
                linewidth=1.5,
                color=real_color,
                label=real_label,
            )
            axes[1].step(
                rap_edges,
                np.r_[gen_y_h, gen_y_h[-1]],
                where="post",
                linewidth=1.5,
                color=gen_color,
                label=model_label,
            )
            axes[1].set_xlabel("Rapidity $y$")
            axes[1].set_ylabel("Density")
            _set_line_ylim_not_from_zero(axes[1], real_y_h, gen_y_h)

            for ax in axes:
                ax.tick_params(direction="in", top=True, right=True)
                ax.grid(True, linestyle="--", linewidth=0.8, alpha=0.25)
                ax.legend(frameon=False, loc="best")

            if title:
                fig.suptitle(title)

            fig.savefig(save_path, bbox_inches="tight", pad_inches=0.02)
            plt.close(fig)

    @staticmethod
    def _compute_histogram_with_error(
        events: List[np.ndarray], bins: int, data_range: Tuple[float, float], density: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not events:
            bin_edges = np.linspace(data_range[0], data_range[1], bins + 1)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
            return bin_centers, np.zeros(bins), np.zeros(bins), bin_edges

        n_events = len(events)
        lengths = np.fromiter((len(e) for e in events), dtype=np.int64, count=n_events)
        total_particles = int(lengths.sum())
        if total_particles == 0:
            bin_edges = np.linspace(data_range[0], data_range[1], bins + 1)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
            return bin_centers, np.zeros(bins), np.zeros(bins), bin_edges

        bin_edges = np.linspace(data_range[0], data_range[1], bins + 1)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
        bin_width = (bin_edges[1] - bin_edges[0]) if len(bin_edges) > 1 else 1.0

        all_particles = np.concatenate(events)
        event_labels = np.repeat(np.arange(n_events, dtype=np.int64), lengths)

        bin_indices = np.digitize(all_particles, bin_edges[1:-1])
        bin_indices = np.clip(bin_indices, 0, bins - 1)
        combined_idx = event_labels * bins + bin_indices

        counts_flat = np.bincount(combined_idx, minlength=n_events * bins)
        event_bin_counts = counts_flat.reshape(n_events, bins).astype(np.float64)

        total_counts = event_bin_counts.sum(axis=0)
        total_in_range = total_counts.sum()

        if density and total_in_range > 0:
            heights = total_counts / (total_in_range * bin_width)
            avg_particles_per_event = total_in_range / n_events
            event_densities = event_bin_counts / (avg_particles_per_event * bin_width)

            if n_events > 1:
                sample_std = np.std(event_densities, axis=0, ddof=1)
                errors = sample_std / np.sqrt(n_events)
            else:
                errors = np.zeros(bins)
        else:
            heights = total_counts.astype(float)
            if n_events > 1:
                sample_std = np.std(event_bin_counts, axis=0, ddof=1)
                errors = sample_std / np.sqrt(n_events)
            else:
                errors = np.zeros(bins)

        return bin_centers, heights, errors, bin_edges

    @staticmethod
    def _plot_histogram_with_errorbar(
        ax: plt.Axes,
        real_events: List[np.ndarray],
        gen_events: List[np.ndarray],
        bins: int,
        data_range: Tuple[float, float],
        title: str,
        xlabel: str,
        errorbar_interval: int = 5,
        use_log_scale: bool = False,
    ) -> float:
        bin_centers, real_heights, _, bin_edges = DistributionAnalyzer._compute_histogram_with_error(
            real_events, bins, data_range
        )
        _, gen_heights, gen_errors, _ = DistributionAnalyzer._compute_histogram_with_error(gen_events, bins, data_range)

        bin_width = (bin_edges[1] - bin_edges[0]) if len(bin_edges) > 1 else 1.0
        ax.bar(bin_centers, real_heights, width=bin_width, alpha=0.5, label="Real", color="blue", align="center")
        ax.bar(bin_centers, gen_heights, width=bin_width, alpha=0.5, label="Generated", color="orange", align="center")

        max_error = float(np.max(gen_errors)) if len(gen_errors) > 0 else 0.0
        errorbar_indices = np.arange(errorbar_interval // 2, bins, errorbar_interval)
        valid_mask = gen_heights[errorbar_indices] > 0
        eb_centers = bin_centers[errorbar_indices][valid_mask]
        eb_heights = gen_heights[errorbar_indices][valid_mask]
        eb_errors = gen_errors[errorbar_indices][valid_mask]

        if len(eb_centers) > 0:
            ax.errorbar(
                eb_centers,
                eb_heights,
                yerr=eb_errors,
                fmt="none",
                ecolor="red",
                elinewidth=1.5,
                capsize=3,
                capthick=1.5,
                label="Gen. ±1 SE",
                alpha=0.8,
            )

        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.legend(loc="best", fontsize=8)
        if use_log_scale:
            ax.set_yscale("log")
        return max_error

    @staticmethod
    def _load_real_events_for_comparison(
        data_path: str, max_particles: int
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray], int, int]:
        # float32 reduces memory and avoids keeping a large float64 matrix alive through views.
        data = np.loadtxt(data_path, delimiter=",", skiprows=1, dtype=np.float32)
        if data.size == 0:
            return [], [], [], [], [], 0, 0

        event_ids = data[:, 0].astype(np.int64)
        sort_idx = np.argsort(event_ids, kind="stable")
        data = data[sort_idx]
        event_ids = event_ids[sort_idx]

        # Keep the first max_particles per event.
        _, event_counts = np.unique(event_ids, return_counts=True)
        starts = np.repeat(np.cumsum(np.r_[0, event_counts[:-1]]), event_counts)
        within_event_idx = np.arange(len(event_ids), dtype=np.int64) - starts
        valid_mask = within_event_idx < max_particles
        data = data[valid_mask]
        event_ids = event_ids[valid_mask]

        if data.size == 0:
            return [], [], [], [], [], 0, 0

        times_all = data[:, 1]
        px_all = data[:, 3]
        py_all = data[:, 4]
        pz_all = data[:, 5]

        pt_all = np.sqrt(px_all**2 + py_all**2)
        phi_all = np.arctan2(py_all, px_all)
        theta = np.arctan2(pt_all, pz_all)
        theta_safe = np.where(theta < 0, theta + np.pi, theta)
        eta_all = -np.log(np.tan(theta_safe / 2.0 + 1e-8))

        _, split_points = np.unique(event_ids, return_index=True)
        split_points = split_points[1:]

        events_times = np.split(times_all, split_points)
        events_pt = np.split(pt_all, split_points)
        events_eta = np.split(eta_all, split_points)
        events_phi = np.split(phi_all, split_points)
        events_lengths = [np.array([len(e)], dtype=np.int64) for e in events_times]

        return events_times, events_pt, events_eta, events_phi, events_lengths, len(events_times), len(data)

    @staticmethod
    def _load_real_events_for_comparison_cached(
        data_path: str, max_particles: int
    ) -> Tuple[
        Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray], int, int],
        bool,
    ]:
        """Load and preprocess the real dataset once, then reuse it across epochs."""
        key = (os.path.abspath(data_path), int(max_particles))
        cached = key in DistributionAnalyzer._REAL_CACHE
        if cached:
            return DistributionAnalyzer._REAL_CACHE[key], True

        res = DistributionAnalyzer._load_real_events_for_comparison(data_path, max_particles)
        DistributionAnalyzer._REAL_CACHE[key] = res
        return res, False

    @staticmethod
    def _load_generated_events_for_comparison(
        generated_events: List[np.ndarray],
    ) -> Tuple[
        List[np.ndarray],
        List[np.ndarray],
        List[np.ndarray],
        List[np.ndarray],
        List[np.ndarray],
        np.ndarray,
        np.ndarray,
        int,
        int,
    ]:
        n_events = len(generated_events)
        if n_events == 0:
            empty = np.array([], dtype=np.float32)
            return [], [], [], [], [], empty, empty, 0, 0

        lengths = np.fromiter((len(e) for e in generated_events), dtype=np.int64, count=n_events)
        n_particles = int(lengths.sum())
        if n_particles == 0:
            empty = np.array([], dtype=np.float32)
            events_lengths = [np.array([int(l)], dtype=np.int64) for l in lengths]
            return [], [], [], [], events_lengths, empty, empty, n_events, 0

        all_gen_data = np.concatenate(generated_events, axis=0)
        times_all = all_gen_data[:, 0]
        px_all = all_gen_data[:, 2]
        py_all = all_gen_data[:, 3]
        eta_all = all_gen_data[:, 5]

        pt_all = np.sqrt(px_all**2 + py_all**2)
        phi_all = np.arctan2(py_all, px_all)

        split_points = np.cumsum(lengths)[:-1]
        events_times = np.split(times_all, split_points)
        events_pt = np.split(pt_all, split_points)
        events_eta = np.split(eta_all, split_points)
        events_phi = np.split(phi_all, split_points)
        events_lengths = [np.array([int(l)], dtype=np.int64) for l in lengths]

        return (
            events_times,
            events_pt,
            events_eta,
            events_phi,
            events_lengths,
            times_all,
            eta_all,
            n_events,
            n_particles,
        )

    @staticmethod
    def compare_distributions(
        real_data_path: str,
        generated_events: List[np.ndarray],
        save_path: str,
        max_particles: int = 100,
        errorbar_interval: int = 1,
    ) -> None:
        """Save the same 2x3 comparison figure layout as transformer_v6_4.py."""
        import time

        start_time = time.time()

        print("[compare] Loading real data...")
        (
            real_events_times,
            real_events_pt,
            real_events_eta,
            real_events_phi,
            real_events_lengths,
            n_real_events,
            n_real_particles,
        ), used_cache = DistributionAnalyzer._load_real_events_for_comparison_cached(real_data_path, max_particles)

        if used_cache:
            print("[compare] Using cached real data.")

        print(
            f"[compare] Real data processed: {n_real_events} events, {n_real_particles} particles "
            f"({time.time() - start_time:.2f}s)"
        )

        if not generated_events:
            print("[compare] No generated events; skipping plot.")
            return

        step2_start = time.time()
        print("[compare] Processing generated data...")
        (
            gen_events_times,
            gen_events_pt,
            gen_events_eta,
            gen_events_phi,
            gen_events_lengths,
            gen_times_all,
            gen_eta_all,
            n_gen_events,
            n_gen_particles,
        ) = DistributionAnalyzer._load_generated_events_for_comparison(generated_events)

        print(
            f"[compare] Generated data processed: {n_gen_events} events, {n_gen_particles} particles "
            f"({time.time() - step2_start:.2f}s)"
        )

        # Sample same number of real events for SE comparison.
        if n_gen_events > n_real_events:
            sample_size = n_real_events
            sampled_indices = np.arange(n_real_events)
        else:
            sample_size = n_gen_events
            np.random.seed(42)
            sampled_indices = np.random.choice(n_real_events, size=sample_size, replace=False)

        sampled_real_events_times = [real_events_times[i] for i in sampled_indices]
        sampled_real_events_pt = [real_events_pt[i] for i in sampled_indices]
        sampled_real_events_eta = [real_events_eta[i] for i in sampled_indices]
        sampled_real_events_phi = [real_events_phi[i] for i in sampled_indices]
        sampled_real_events_lengths = [real_events_lengths[i] for i in sampled_indices]

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        epoch_info = os.path.basename(save_path).split("_")[-1].split(".")[0]
        fig.suptitle(
            f"Distribution Comparison (Epoch: {epoch_info}) - flow_model_v2_1\n"
            "Red errorbars: ±1 standard error (event-level statistics)",
            fontsize=14,
        )

        max_errors: Dict[str, float] = {}

        max_errors["Time"] = DistributionAnalyzer._plot_histogram_with_errorbar(
            axes[0, 0],
            real_events_times,
            gen_events_times,
            bins=100,
            data_range=(0, 0.25),
            title="Time Distribution",
            xlabel="Time",
            errorbar_interval=errorbar_interval,
        )

        max_errors["Multiplicity"] = DistributionAnalyzer._plot_histogram_with_errorbar(
            axes[0, 1],
            real_events_lengths,
            gen_events_lengths,
            bins=100,
            data_range=(0, 100),
            title="Multiplicity (Event Length)",
            xlabel="Number of Particles",
            errorbar_interval=errorbar_interval,
            use_log_scale=True,
        )

        max_errors["Eta"] = DistributionAnalyzer._plot_histogram_with_errorbar(
            axes[0, 2],
            real_events_eta,
            gen_events_eta,
            bins=100,
            data_range=(-10, 10),
            title="Pseudorapidity (η)",
            xlabel="η",
            errorbar_interval=errorbar_interval,
        )

        max_errors["pT"] = DistributionAnalyzer._plot_histogram_with_errorbar(
            axes[1, 0],
            real_events_pt,
            gen_events_pt,
            bins=100,
            data_range=(0, 1.0),
            title="Transverse Momentum (pT)",
            xlabel="pT [GeV]",
            errorbar_interval=errorbar_interval,
            use_log_scale=True,
        )

        max_errors["Phi"] = DistributionAnalyzer._plot_histogram_with_errorbar(
            axes[1, 1],
            real_events_phi,
            gen_events_phi,
            bins=100,
            data_range=(-np.pi, np.pi),
            title="Azimuthal Angle (φ)",
            xlabel="φ [rad]",
            errorbar_interval=errorbar_interval,
        )

        # Compute max SE for sampled real data (for printing, same as transformer).
        feature_configs = {
            "Time": {"events": sampled_real_events_times, "bins": 100, "range": (0, 0.25)},
            "Multiplicity": {"events": sampled_real_events_lengths, "bins": 100, "range": (0, 100)},
            "Eta": {"events": sampled_real_events_eta, "bins": 100, "range": (-10, 10)},
            "pT": {"events": sampled_real_events_pt, "bins": 100, "range": (0, 1.0)},
            "Phi": {"events": sampled_real_events_phi, "bins": 100, "range": (-np.pi, np.pi)},
        }
        sampled_real_max_errors: Dict[str, float] = {}
        for name, cfg in feature_configs.items():
            _, _, errors, _ = DistributionAnalyzer._compute_histogram_with_error(cfg["events"], cfg["bins"], cfg["range"])
            sampled_real_max_errors[name] = float(np.max(errors)) if len(errors) > 0 else 0.0

        print(f"\n{'='*70}")
        print(f"[compare] Standard Error Comparison (Epoch {epoch_info})")
        print(f"  Valid generated events: {n_gen_events}")
        print(f"  Sampled real events:    {sample_size}")
        print(f"{'='*70}")
        print(
            f"  {'Feature':<12s} | {'Generated SE':>14s} | {'Real (sampled) SE':>18s} | {'Ratio (Gen/Real)':>16s}"
        )
        print(f"  {'-'*12}-+-{'-'*14}-+-{'-'*18}-+-{'-'*16}")
        for name in ["Time", "Multiplicity", "Eta", "pT", "Phi"]:
            gen_se = max_errors[name]
            real_se = sampled_real_max_errors[name]
            ratio = gen_se / real_se if real_se > 0 else float("inf")
            print(f"  {name:<12s} | {gen_se:>14.6e} | {real_se:>18.6e} | {ratio:>16.4f}")
        print(f"{'='*70}\n")

        # Plot 6: 2D Distribution (Time vs Eta) using generated samples.
        if len(gen_times_all) > 0:
            h = axes[1, 2].hist2d(gen_times_all, gen_eta_all, bins=100, cmap="viridis", range=[[0, 0.25], [-10, 10]])
            plt.colorbar(h[3], ax=axes[1, 2])
        axes[1, 2].set_title("Generated: Time vs η")
        axes[1, 2].set_xlabel("Time")
        axes[1, 2].set_ylabel("η")

        plt.tight_layout(rect=[0, 0.03, 1, 0.93])
        plt.savefig(save_path, dpi=150)
        plt.close()

        print(f"[compare] Saved {save_path} (total {time.time() - start_time:.2f}s)")


# =============================================================================
# Section 7: Training Loop (per-epoch validation + empirical generation + plots)
# =============================================================================

def _unwrap_ddp(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


@torch.no_grad()
def distributed_generate_events(
    model: nn.Module,
    dataset: ParticleShowerDataset,
    num_samples: int,
    epoch: int,
    rank: int,
    world_size: int,
    device: torch.device,
) -> List[np.ndarray]:
    """
    Distributed generation across GPUs.

    Returns the full event list on rank 0; returns [] on other ranks.
    """
    samples_per_rank = num_samples // world_size
    remainder = num_samples % world_size
    local_num = samples_per_rank + (1 if rank < remainder else 0)

    # Ensure different random streams across ranks/epochs.
    np.random.seed(10_000 + 97 * epoch + rank)
    torch.manual_seed(10_000 + 97 * epoch + rank)

    # Empirical length sampling from the real dataset histogram.
    lengths = dataset.sample_particle_count(local_num)

    # IMPORTANT: never generate all local_num samples in one giant batch.
    # Attention memory scales ~ O(batch * seq_len^2); for very large num_samples
    # this will OOM. We therefore generate in smaller chunks like transformer_v6_4.py.
    ode = ODESolver(model, device)
    local_events: List[np.ndarray] = []

    gen_bs = int(max(1, Config.gen_batch_size))
    batch_starts = range(0, local_num, gen_bs)
    if is_main_process(rank):
        batch_starts = tqdm(batch_starts, desc=f"Rank {rank} generating (empirical)", leave=False)

    for start in batch_starts:
        end = min(start + gen_bs, local_num)
        lengths_batch = lengths[start:end]

        feats, _mask = ode.sample_with_lengths(
            lengths_batch,
            feature_dim=Config.feature_dim,
            max_particles=Config.max_particles_per_event,
            num_steps=Config.ode_steps,
            show_progress=False,  # progress shown by the outer tqdm
        )
        local_events.extend(features_to_physics_events(feats, lengths_batch))

    if world_size <= 1:
        return local_events

    gathered = gather_objects(local_events, world_size, rank)
    if rank == 0:
        combined: List[np.ndarray] = []
        for part in gathered:
            combined.extend(part)
        return combined
    return []


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    flow_matching: FlowMatching,
    device: torch.device,
    epoch: int,
    rank: int,
    world_size: int,
) -> float:
    """Compute a masked validation loss, averaged over valid particles across all ranks."""
    model.eval()

    # Make the validation metric reproducible per-epoch (still stochastic, but stable).
    torch.manual_seed(20_000 + 101 * epoch + rank)
    np.random.seed(20_000 + 101 * epoch + rank)

    total_num = torch.zeros((), device=device)
    total_den = torch.zeros((), device=device)

    for features, _stop_flags, mask in dataloader:
        features = features.to(device).float()
        mask = mask.to(device).float()

        batch_size = features.shape[0]
        t = flow_matching.sample_time(batch_size, device)
        x0 = torch.randn_like(features)
        x_t, v_target = flow_matching.compute_flow(x0, features, t)
        v_pred = model(x_t, t, mask)

        w = mask.unsqueeze(-1)
        total_num += ((v_pred - v_target) ** 2 * w).sum()
        total_den += w.sum()

    if world_size > 1 and dist.is_initialized():
        dist.all_reduce(total_num, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_den, op=dist.ReduceOp.SUM)

    return float((total_num / total_den.clamp(min=1.0)).item())


def _save_loss_curve(
    train_losses: List[float],
    val_losses: List[float],
    save_path: str,
) -> None:
    """Save a log-log loss curve that is updated every epoch (rank 0 only)."""
    if not train_losses or not val_losses:
        return

    # Log scales require strictly positive values.
    eps = 1e-12
    epochs = np.arange(1, len(train_losses) + 1, dtype=np.float64)
    train_y = np.maximum(np.asarray(train_losses, dtype=np.float64), eps)
    val_y = np.maximum(np.asarray(val_losses, dtype=np.float64), eps)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_y, label="Train", linewidth=2)
    ax.plot(epochs, val_y, label="Val", linewidth=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch (log)")
    ax.set_ylabel("Loss (log)")
    ax.set_title("Loss Curve (log-log)")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def train(
    model: nn.Module,
    dataloader: DataLoader,
    val_dataloader: DataLoader,
    dataset: ParticleShowerDataset,
    sampler: Optional[DistributedSampler],
    optimizer: torch.optim.Optimizer,
    flow_matching: FlowMatching,
    device: torch.device,
    epochs: int,
    rank: int,
    world_size: int,
) -> None:
    num_training_steps = len(dataloader) * epochs
    num_warmup_steps = int(num_training_steps * 0.1)
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=num_training_steps
    )

    best_val = float("inf")
    best_path = os.path.join(Config.output_dir, "flow_model_v2_1_best.pt")
    loss_curve_path = os.path.join(Config.output_dir, "loss_curve_v2_1.png")
    train_losses: List[float] = []
    val_losses: List[float] = []

    for epoch in range(epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)

        model.train()
        train_num = torch.zeros((), device=device)
        train_den = torch.zeros((), device=device)

        progress_bar = dataloader
        if is_main_process(rank):
            progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")

        for features, _stop_flags, mask in progress_bar:
            optimizer.zero_grad(set_to_none=True)

            features = features.to(device).float()
            mask = mask.to(device).float()

            # Flow loss in feature space (masked to valid particles).
            loss = flow_matching.loss(model, features, mask, device)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            lr_scheduler.step()

            with torch.no_grad():
                denom = mask.sum()
                train_num += loss.detach() * denom
                train_den += denom
            if is_main_process(rank):
                progress_bar.set_postfix(
                    loss=f"{loss.item():.4f}",
                    lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                )

        if world_size > 1 and dist.is_initialized():
            dist.all_reduce(train_num, op=dist.ReduceOp.SUM)
            dist.all_reduce(train_den, op=dist.ReduceOp.SUM)
        avg_loss = float((train_num / train_den.clamp(min=1.0)).item())

        val_loss = evaluate(
            model=model,
            dataloader=val_dataloader,
            flow_matching=flow_matching,
            device=device,
            epoch=epoch + 1,
            rank=rank,
            world_size=world_size,
        )

        if is_main_process(rank):
            train_losses.append(avg_loss)
            val_losses.append(val_loss)

            print(
                f"\n[train] Epoch {epoch+1}/{epochs} "
                f"train_loss={avg_loss:.6f} | val_loss={val_loss:.6f} | best_val={best_val:.6f}"
            )

            if val_loss < best_val:
                best_val = val_loss
                base_model = _unwrap_ddp(model)
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "val_loss": val_loss,
                        "model_state_dict": base_model.state_dict(),
                    },
                    best_path,
                )
                print(f"[train] New best checkpoint saved to {best_path}")

            # Update the loss curve plot every epoch (log-log axes).
            _save_loss_curve(train_losses, val_losses, loss_curve_path)

        # ---------------------------------------------------------------------
        # Generate + plot empirical length scheme each epoch
        # ---------------------------------------------------------------------
        model.eval()

        # Empirical length sampling from real dataset histogram.
        events_emp = distributed_generate_events(
            model=model,
            dataset=dataset,
            num_samples=Config.num_samples_per_epoch,
            epoch=epoch + 1,
            rank=rank,
            world_size=world_size,
            device=device,
        )
        if is_main_process(rank):
            DistributionAnalyzer.compare_distributions(
                Config.data_path,
                events_emp,
                os.path.join(Config.output_dir, f"comparison_empirical_epoch_{epoch+1}.png"),
                max_particles=Config.max_particles_per_event,
                errorbar_interval=1,
            )

        synchronize()


# =============================================================================
# Section 8: Main
# =============================================================================

def ddp_worker(rank: int, world_size: int, args: Optional[argparse.Namespace] = None) -> None:
    """
    One DDP worker process (one GPU).

    You can launch it via torchrun, OR via the built-in mp.spawn in main().
    """
    local_rank = int(os.environ.get("LOCAL_RANK", rank))

    # If we are in mp.spawn mode, env:// still expects these to exist.
    os.environ.setdefault("RANK", str(rank))
    os.environ.setdefault("WORLD_SIZE", str(world_size))
    os.environ.setdefault("LOCAL_RANK", str(local_rank))

    device = setup_distributed(rank, world_size, local_rank)

    # Rank-dependent seeding to avoid identical noise streams across GPUs.
    torch.manual_seed(462 + rank)
    np.random.seed(462 + rank)

    if is_main_process(rank):
        print(f"[ddp] world_size={world_size} | device={device} | output_dir={Config.output_dir}")

    dataset = ParticleShowerDataset(Config.data_path, max_particles=Config.max_particles_per_event)

    # -------------------------------------------------------------------------
    # Generate-only mode: load checkpoint, generate events, and save paper plot.
    # -------------------------------------------------------------------------
    if args is not None and bool(getattr(args, "generate_only", False)):
        ckpt_path = getattr(args, "checkpoint", None) or os.path.join(
            Config.output_dir, "flow_model_v2_1_best.pt"
        )
        if not os.path.exists(ckpt_path):
            candidate = os.path.join(os.getcwd(), os.path.basename(ckpt_path))
            if os.path.exists(candidate):
                ckpt_path = candidate
            else:
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        if is_main_process(rank):
            print(f"[generate-only] Loading checkpoint: {ckpt_path}")
        synchronize()

        checkpoint = torch.load(ckpt_path, map_location="cpu")
        state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint

        flow_net = FlowMatchingTransformer(
            feature_dim=Config.feature_dim,
            hidden_dim=Config.hidden_dim,
            max_particles=Config.max_particles_per_event,
        ).to(device)
        flow_net.load_state_dict(state_dict, strict=True)
        flow_net.eval()

        num_samples = getattr(args, "num_samples", None)
        if num_samples is None:
            num_samples = int(max(1, Config.gen_batch_size) * max(1, world_size) * 5)
        num_samples = int(num_samples)

        if is_main_process(rank):
            print(f"[generate-only] Generating {num_samples} events (empirical lengths)...")

        generated = distributed_generate_events(
            model=flow_net,
            dataset=dataset,
            num_samples=num_samples,
            epoch=0,
            rank=rank,
            world_size=world_size,
            device=device,
        )

        if is_main_process(rank):
            paper_plot_path = getattr(args, "paper_plot", None) or os.path.join(os.getcwd(), "comparison_paper_flow.png")
            real_label = getattr(args, "real_label", None) or DistributionAnalyzer._PAPER_REAL_LABEL
            model_label = getattr(args, "model_label", None) or DistributionAnalyzer._PAPER_MODEL_LABEL

            print(f"[generate-only] Saving paper plot to: {paper_plot_path}")
            DistributionAnalyzer.compare_distributions_paper(
                real_data_path=Config.data_path,
                generated_events=generated,
                save_path=paper_plot_path,
                max_particles=Config.max_particles_per_event,
                title=None,
                real_label=real_label,
                model_label=model_label,
            )

        cleanup_distributed()
        return

    # -------------------------------------------------------------------------
    # Train/val split (deterministic across ranks)
    # -------------------------------------------------------------------------
    n_events = len(dataset)
    all_indices = np.arange(n_events, dtype=np.int64)
    rng = np.random.RandomState(int(Config.split_seed))
    rng.shuffle(all_indices)

    val_size = int(round(float(Config.val_fraction) * n_events))
    val_size = max(1, min(val_size, n_events - 1)) if n_events >= 2 else 0

    val_indices = all_indices[:val_size]
    train_indices = all_indices[val_size:]

    train_set = Subset(dataset, train_indices)
    val_set = Subset(dataset, val_indices) if val_size > 0 else Subset(dataset, np.array([], dtype=np.int64))

    if is_main_process(rank):
        print(f"[split] train_events={len(train_set)} | val_events={len(val_set)} | val_fraction={Config.val_fraction}")

    sampler: Optional[DistributedSampler] = None
    val_sampler: Optional[DistributedSampler] = None
    if world_size > 1:
        sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank, shuffle=True)
        val_sampler = DistributedSampler(val_set, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)

    # Match transformer_v6_4.py semantics: Config.batch_size is a GLOBAL batch size.
    local_batch_size = max(1, Config.batch_size // world_size)
    if is_main_process(rank) and (Config.batch_size % world_size != 0):
        print(
            f"[ddp] Warning: global batch_size ({Config.batch_size}) is not divisible by world_size ({world_size}). "
            f"Using per-rank batch_size={local_batch_size} (effective global ~{local_batch_size * world_size})."
        )

    dataloader = DataLoader(
        train_set,
        batch_size=local_batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=Config.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    val_dataloader = DataLoader(
        val_set,
        batch_size=local_batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=Config.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    flow_net = FlowMatchingTransformer(
        feature_dim=Config.feature_dim,
        hidden_dim=Config.hidden_dim,
        max_particles=Config.max_particles_per_event,
    ).to(device)

    if world_size > 1:
        # DDP wrapper (modeled after transformer_v6_4.py style).
        ddp_model = DDP(
            flow_net,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            find_unused_parameters=False,
        )
    else:
        ddp_model = flow_net

    flow_matching = FlowMatching()
    optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=Config.lr, weight_decay=Config.weight_decay)

    train(
        model=ddp_model,
        dataloader=dataloader,
        val_dataloader=val_dataloader,
        dataset=dataset,
        sampler=sampler,
        optimizer=optimizer,
        flow_matching=flow_matching,
        device=device,
        epochs=Config.epochs,
        rank=rank,
        world_size=world_size,
    )

    cleanup_distributed()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Flow Matching Transformer (v2.1): train (default) or generate-only from a checkpoint."
    )
    # torchrun may pass --local_rank; ignore it here (we use LOCAL_RANK env var).
    parser.add_argument("--local_rank", "--local-rank", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--generate_only",
        "--generate-only",
        action="store_true",
        help="Load a checkpoint and only generate events + a paper-style comparison plot.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint (.pt). Default: output_dir/flow_model_v2_1_best.pt",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Total number of events to generate (default: gen_batch_size*world_size*5).",
    )
    parser.add_argument(
        "--paper_plot",
        type=str,
        default=None,
        help="Output path for the paper-style (time, rapidity) comparison plot.",
    )
    parser.add_argument(
        "--real_label",
        type=str,
        default=None,
        help=f"Legend label for reference data (default: {DistributionAnalyzer._PAPER_REAL_LABEL}).",
    )
    parser.add_argument(
        "--model_label",
        type=str,
        default=None,
        help=f"Legend label for generated data (default: {DistributionAnalyzer._PAPER_MODEL_LABEL}).",
    )
    return parser


def main() -> None:
    """
    DDP entrypoint.

    - Preferred (matches transformer_v6_4.py):
        torchrun --standalone --nproc_per_node=8 flow_model_v2_1.py
      (the nproc value can be set to Config.num_gpus if you like)

    - Convenience (single-node): running `python flow_model_v2_1.py` will spawn
      `min(Config.num_gpus, torch.cuda.device_count())` processes automatically.
    """
    parser = _build_arg_parser()
    args = parser.parse_args()

    # Torchrun path
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        ddp_worker(rank=rank, world_size=world_size, args=args)
        return

    # Spawn path
    available_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    world_size = int(min(Config.num_gpus, available_gpus)) if available_gpus > 0 else 1

    if world_size <= 1:
        ddp_worker(rank=0, world_size=1, args=args)
        return

    os.environ.setdefault("MASTER_ADDR", Config.master_addr)
    os.environ.setdefault("MASTER_PORT", str(_find_free_port()))

    mp.spawn(ddp_worker, args=(world_size, args), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
