#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Nested Autoregressive Transformer (v6.3) for particle shower event generation.

Model:
  - Outer autoregressive Transformer over particles (sequence length = particles/event)
  - Inner autoregressive GRU over per-particle discretized features:
    [log(dt), log(pT), eta, phi] + stop/continue flag
  - Phi is treated as periodic:
    - CircularOutputHead (circular convolution) for logits
    - circular soft labels + circular-mean regression term in the loss

Training / eval:
  - PyTorch DDP (NCCL) for multi-GPU training
  - Ordinal-aware cross entropy (Gaussian soft labels) + regression-on-bin-centers + stop loss
  - Distributed generation each epoch and distribution comparison plots
  - v6.3: generated events that hit max_length without predicting stop are discarded for
    both the full comparison and the rapidity-truncated comparison

Usage (single node, 8 GPUs):
  torchrun --standalone --nproc_per_node=8 transformer_v6_3.py

Generate only (no training; load latest best_model.pth and make a paper plot):
  torchrun --standalone --nproc_per_node=8 transformer_v6_3.py --generate_only --checkpoint /path/to/best_model.pth
"""

import os
import math
import logging
import argparse
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, random_split
from torch.utils.data.distributed import DistributedSampler
from torch.cuda.amp import GradScaler, autocast
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for distributed training
import matplotlib.pyplot as plt
from tqdm import tqdm


# =============================================================================
# Section 1: Configuration
# =============================================================================

@dataclass
class DistributedConfig:
    """
    Configuration for distributed training on multiple GPUs.

    Attributes:
        data_path: Path to input data file.
        output_dir: Directory for checkpoints and outputs.

        batch_size: Global batch size (will be divided among GPUs).
        gen_batch_size: Batch size for generation per GPU.
        epochs: Total training epochs.
        lr: Base learning rate (scaled by world_size for large batch training).

        feature_dim: Number of kinematic features per particle.
        max_particles_per_event: Maximum sequence length.
        num_bins: Vocabulary size for discretized features.

        num_layers: Transformer decoder layers.
        num_heads: Attention heads.
        feature_embed_dim: Embedding dimension per feature.
        gru_hidden_size: GRU hidden dimension.
        gru_num_layers: GRU layers.

        dropout: Dropout probability.
        num_samples: Total samples to generate (distributed across GPUs).

        use_amp: Enable Automatic Mixed Precision (FP16).
        gradient_accumulation_steps: Accumulate gradients for larger effective batch.
    """
    # Data paths
    data_path: str = '/public/home/shihaozhe/diffusion/emission_data_v5.txt'
    output_dir: str = '/public/home/shihaozhe/diffusion/nested_gpt_v6_3'

    # Training hyperparameters
    batch_size: int = 512  # Global batch size (64 per GPU for 8 GPUs)
    gen_batch_size: int = 8192  # Per-GPU batch size for generation
    epochs: int = 1000
    lr: float = 1e-5

    # Learning rate scheduler settings (v5.9)
    lr_warmup_ratio: float = 0.25  # Ratio of epochs to maintain high LR (25%)
    lr_min_ratio: float = 0.01    # Minimum LR as ratio of initial LR (1%)

    # Feature discretization (v6.0: increased from 128 to 256)
    feature_dim: int = 4
    max_particles_per_event: int = 100
    num_bins: int = 256  # Increased for finer resolution

    # Model architecture
    num_layers: int = 6
    num_heads: int = 8
    feature_embed_dim: int = 64
    gru_hidden_size: int = 256
    gru_num_layers: int = 2

    # Regularization
    dropout: float = 0.3

    # Generation
    num_samples: int = 1000000
    noise_scale: float = 0.1  # Noise scale for first particle (fraction of std)

    # DDP specific settings
    use_amp: bool = True  # Mixed precision for faster training on 4090
    gradient_accumulation_steps: int = 1

    # v6.0: Loss function settings
    ordinal_loss_sigma: float = 2.0  # Gaussian sigma for ordinal-aware label smoothing
    regression_loss_weight: float = 0.1  # Weight for regression loss (MSE on bin centers)
    stop_loss_weight: float = 0.2  # Weight for stop prediction loss

    # v6.1: Circular output layer settings for phi
    phi_circular_kernel_size: int = 15  # Kernel size for circular convolution (odd number)
    phi_feature_index: int = 3  # Index of phi feature (0: log_dT, 1: log_pT, 2: eta, 3: phi)
    phi_ordinal_sigma: float = 0.5  # Smaller sigma for phi to avoid boundary confusion

    # v6.2: Rapidity cutoff settings for truncated comparison
    truncated_data_path: str = '/public/home/shihaozhe/diffusion/emission_data_v6.txt'  # Truncated real data
    rapidity_cutoff: float = 0.8  # Rapidity threshold: |y| < this value triggers truncation

    # Derived attributes
    hidden_dim: int = field(init=False)

    def __post_init__(self):
        # Allow simple per-run overrides without editing the source file.
        self.data_path = os.environ.get('DIFFUSION_DATA_PATH', self.data_path)
        self.output_dir = os.environ.get('DIFFUSION_OUTPUT_DIR', self.output_dir)
        self.truncated_data_path = os.environ.get('DIFFUSION_TRUNCATED_DATA_PATH', self.truncated_data_path)
        self.hidden_dim = self.feature_dim * self.feature_embed_dim


CONFIG = DistributedConfig()


# =============================================================================
# Section 2: Distributed Utilities
# =============================================================================

def setup_distributed() -> Tuple[int, int, torch.device]:
    """
    Initialize distributed training environment.

    Returns:
        Tuple of (rank, world_size, device)
    """
    if 'RANK' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    elif 'SLURM_PROCID' in os.environ:
        rank = int(os.environ['SLURM_PROCID'])
        world_size = int(os.environ['SLURM_NTASKS'])
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            local_rank = rank % torch.cuda.device_count()
        else:
            local_rank = 0
    else:
        rank = 0
        world_size = 1
        local_rank = 0

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f'cuda:{local_rank}')
        backend = 'nccl'
    else:
        device = torch.device('cpu')
        backend = 'gloo'

    if world_size > 1:
        dist.init_process_group(
            backend=backend,
            init_method='env://',
            world_size=world_size,
            rank=rank
        )

    return rank, world_size, device


def cleanup_distributed():
    """Clean up distributed training resources."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    """Check if current process is the main process (rank 0)."""
    return rank == 0


def synchronize():
    """Synchronize all processes (barrier)."""
    if dist.is_initialized():
        dist.barrier()


def reduce_tensor(tensor: torch.Tensor, world_size: int) -> torch.Tensor:
    """Reduce tensor across all processes by averaging."""
    if world_size == 1:
        return tensor
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= world_size
    return rt


def gather_objects(obj: Any, world_size: int, rank: int) -> List[Any]:
    """Gather Python objects from all processes to rank 0."""
    if world_size == 1:
        return [obj]
    if rank == 0:
        gathered = [None] * world_size
        dist.gather_object(obj, gathered, dst=0)
        return gathered
    else:
        dist.gather_object(obj, dst=0)
        return []


class DistributedLogger:
    """Logger that only outputs on the main process."""

    def __init__(self, name: str, rank: int):
        self.logger = logging.getLogger(name)
        self.rank = rank

        if is_main_process(rank):
            self.logger.setLevel(logging.INFO)
            if not self.logger.handlers:
                handler = logging.StreamHandler()
                handler.setFormatter(logging.Formatter(
                    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
                ))
                self.logger.addHandler(handler)
        else:
            self.logger.setLevel(logging.WARNING)

    def info(self, msg: str):
        if is_main_process(self.rank):
            self.logger.info(msg)

    def warning(self, msg: str):
        self.logger.warning(f"[Rank {self.rank}] {msg}")

    def error(self, msg: str):
        self.logger.error(f"[Rank {self.rank}] {msg}")


# =============================================================================
# Section 3: Data Processing
# =============================================================================

class PhysicsFeatureTransformer:
    """Transforms raw particle kinematics to model-friendly feature space."""

    EPSILON = 1e-8
    FEATURE_NAMES = ['Log_dT', 'Log_pT', 'Eta', 'Phi']

    @staticmethod
    def compute_delta_time(times: np.ndarray) -> np.ndarray:
        delta_times = np.diff(times, prepend=0.0)
        return np.log(delta_times + PhysicsFeatureTransformer.EPSILON)

    @staticmethod
    def cartesian_to_spherical(
        px: np.ndarray, py: np.ndarray, pz: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        eps = PhysicsFeatureTransformer.EPSILON
        pt = np.sqrt(px**2 + py**2)
        log_pt = np.log(pt + eps)
        phi = np.arctan2(py, px)
        theta = np.arctan2(pt, pz + eps)
        theta = np.clip(theta, eps, np.pi - eps)
        eta = -np.log(np.tan(theta / 2.0))
        return log_pt, eta, phi

    @classmethod
    def transform_event(cls, particles: np.ndarray) -> np.ndarray:
        time_order = np.argsort(particles[:, 0])
        particles = particles[time_order]
        times = particles[:, 0]
        px, py, pz = particles[:, 2], particles[:, 3], particles[:, 4]
        log_dt = cls.compute_delta_time(times)
        log_pt, eta, phi = cls.cartesian_to_spherical(px, py, pz)
        return np.stack([log_dt, log_pt, eta, phi], axis=1)


class FeatureDiscretizer:
    """Handles discretization of continuous features into bins."""

    def __init__(self, num_bins: int):
        self.num_bins = num_bins
        self.bin_edges: List[np.ndarray] = []
        self.bin_centers: List[np.ndarray] = []

    def fit(self, features: np.ndarray, feature_names: List[str], logger: DistributedLogger) -> None:
        feature_dim = features.shape[1]
        logger.info(f"Computing {self.num_bins} quantile bins for {feature_dim} features...")

        for i in range(feature_dim):
            feat_data = features[:, i]
            quantiles = np.linspace(0.01, 0.99, self.num_bins - 1)
            edges = np.quantile(feat_data, quantiles)
            # Keep a fixed number of bins; duplicated quantiles simply create zero-width bins.
            min_val, max_val = feat_data.min(), feat_data.max()
            edges = np.insert(edges, 0, min_val - 1e-3)
            edges = np.append(edges, max_val + 1e-3)
            self.bin_edges.append(edges)
            self.bin_centers.append((edges[:-1] + edges[1:]) / 2.0)
            logger.info(f"  {feature_names[i]}: range=[{min_val:.4f}, {max_val:.4f}]")

    def digitize(self, values: np.ndarray, feature_idx: int) -> np.ndarray:
        bin_indices = np.digitize(values, self.bin_edges[feature_idx]) - 1
        return np.clip(bin_indices, 0, self.num_bins - 1)

    def get_stats_dict(self) -> Dict[str, Any]:
        return {'bin_edges': self.bin_edges, 'bin_centers': self.bin_centers}


class ParticleShowerDataset(Dataset):
    """PyTorch Dataset for particle shower events."""

    def __init__(
        self,
        data_path: str,
        max_particles: int,
        num_bins: int,
        logger: DistributedLogger
    ):
        self.max_particles = max_particles
        self.num_bins = num_bins
        self.feature_dim = len(PhysicsFeatureTransformer.FEATURE_NAMES)

        logger.info(f"Loading data from {data_path}")
        raw_data = np.loadtxt(data_path, delimiter=',', skiprows=1)
        logger.info(f"Loaded {len(raw_data)} particles")

        events_raw = self._group_by_event(raw_data)
        self.events, all_features, self.first_particles, first_particle_stats = \
            self._transform_events(events_raw, logger)

        self.discretizer = FeatureDiscretizer(num_bins)
        self.discretizer.fit(all_features, PhysicsFeatureTransformer.FEATURE_NAMES, logger)

        self.event_ids = list(self.events.keys())
        logger.info(f"Prepared {len(self.event_ids)} events")

        self.dataset_stats = {
            'first_particles_array': np.array(self.first_particles),
            'first_particle_stats': first_particle_stats,
            **self.discretizer.get_stats_dict()
        }

    def _group_by_event(self, raw_data: np.ndarray) -> Dict[int, List[np.ndarray]]:
        events = {}
        for row in raw_data:
            shower_id = int(row[0])
            if shower_id not in events:
                events[shower_id] = []
            events[shower_id].append(row[1:7].copy())
        return events

    def _transform_events(
        self, events_raw: Dict[int, List[np.ndarray]], logger: DistributedLogger
    ) -> Tuple[Dict[int, np.ndarray], np.ndarray, List[np.ndarray], Dict[str, np.ndarray]]:
        """Transform events and compute statistics for noise injection."""
        events = {}
        all_features_list = []
        first_particles = []

        for event_id, particles_list in events_raw.items():
            particles = np.array(particles_list)
            transformed = PhysicsFeatureTransformer.transform_event(particles)
            events[event_id] = transformed
            all_features_list.append(transformed)
            first_features = transformed[0, :].copy()
            stop_flag = 0.0 if len(particles) == 1 else 1.0
            first_particles.append(np.append(first_features, stop_flag))

        all_features = np.concatenate(all_features_list, axis=0).astype(np.float32)

        first_particles_array = np.array(first_particles)
        first_features_only = first_particles_array[:, :-1]

        first_particle_stats = {
            'mean': first_features_only.mean(axis=0).astype(np.float32),
            'std': first_features_only.std(axis=0).astype(np.float32),
            'min': first_features_only.min(axis=0).astype(np.float32),
            'max': first_features_only.max(axis=0).astype(np.float32),
        }

        logger.info("First particle statistics for noise injection:")
        for i, name in enumerate(PhysicsFeatureTransformer.FEATURE_NAMES):
            logger.info(f"  {name}: mean={first_particle_stats['mean'][i]:.4f}, "
                       f"std={first_particle_stats['std'][i]:.4f}")

        return events, all_features, first_particles, first_particle_stats

    def __len__(self) -> int:
        return len(self.event_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        event_id = self.event_ids[idx]
        continuous_features = self.events[event_id]
        actual_length = min(len(continuous_features), self.max_particles)

        particle_bins = np.zeros((self.max_particles, self.feature_dim), dtype=np.int64)
        stop_flags = np.zeros(self.max_particles, dtype=np.int64)
        mask = np.zeros(self.max_particles, dtype=np.float32)

        if actual_length > 0:
            for feat_idx in range(self.feature_dim):
                particle_bins[:actual_length, feat_idx] = self.discretizer.digitize(
                    continuous_features[:actual_length, feat_idx], feat_idx
                )
            stop_flags[:actual_length - 1] = 1
            stop_flags[actual_length - 1] = 0
            mask[:actual_length] = 1.0

        return (
            torch.LongTensor(particle_bins),
            torch.LongTensor(stop_flags),
            torch.FloatTensor(mask)
        )


# =============================================================================
# Section 4: Model Architecture
# =============================================================================

class SinusoidalPositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, hidden_dim: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, hidden_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, hidden_dim, 2).float() * (-math.log(10000.0) / hidden_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class TransformerDecoderBlock(nn.Module):
    """Transformer decoder block with causal self-attention."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads,
            dropout=dropout, batch_first=True
        )
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout)
        )
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        attn_output, _ = self.attention(x, x, x, attn_mask=attn_mask)
        x = self.ln1(x + self.dropout(attn_output))
        ff_output = self.feed_forward(x)
        x = self.ln2(x + ff_output)
        return x


class CircularOutputHead(nn.Module):
    """
    Output head with circular convolution for periodic variables like phi.

    This layer uses 1D circular convolution to ensure that bin 0 and bin (num_bins-1)
    share parameters, enabling the model to learn distributions that span the
    periodic boundary (e.g., phi at ±π).

    Architecture:
        1. Linear projection: hidden_size -> num_bins
        2. Circular padding: wrap edges to create periodic boundary
        3. 1D convolution: smooth the logits with shared local parameters

    The circular convolution allows adjacent bins (including across the boundary)
    to influence each other, making it easier for the model to learn distributions
    that peak near the periodic boundary.
    """

    def __init__(self, hidden_size: int, num_bins: int, kernel_size: int = 15):
        super().__init__()
        self.num_bins = num_bins
        self.kernel_size = kernel_size

        # Ensure kernel_size is odd for symmetric padding
        if kernel_size % 2 == 0:
            self.kernel_size = kernel_size + 1

        # Linear projection to num_bins dimensions
        self.linear = nn.Linear(hidden_size, num_bins)

        # 1D convolution with circular padding
        # This creates local parameter sharing between adjacent bins
        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=self.kernel_size,
            padding=0,  # We do circular padding manually
            bias=True
        )

        # Initialize conv weights to approximate identity + smoothing
        self._init_conv_weights()

    def _init_conv_weights(self):
        """Initialize convolution weights for stable training."""
        with torch.no_grad():
            # Initialize as a narrow Gaussian centered at the middle
            center = self.kernel_size // 2
            positions = torch.arange(self.kernel_size).float()
            weights = torch.exp(-0.5 * ((positions - center) / 2.0) ** 2)
            weights = weights / weights.sum()  # Normalize
            self.conv.weight.data = weights.view(1, 1, -1)
            self.conv.bias.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch_size, hidden_size)

        Returns:
            logits: Output tensor of shape (batch_size, num_bins)
        """
        # Linear projection
        logits = self.linear(x)  # (batch_size, num_bins)

        # Add channel dimension for conv1d
        logits = logits.unsqueeze(1)  # (batch_size, 1, num_bins)

        # Circular padding
        pad_size = self.kernel_size // 2
        logits_padded = torch.cat([
            logits[:, :, -pad_size:],  # Last pad_size elements -> beginning
            logits,
            logits[:, :, :pad_size]    # First pad_size elements -> end
        ], dim=2)  # (batch_size, 1, num_bins + 2*pad_size)

        # Apply 1D convolution
        logits = self.conv(logits_padded)  # (batch_size, 1, num_bins)

        # Remove channel dimension
        logits = logits.squeeze(1)  # (batch_size, num_bins)

        return logits


class GRUFeatureDecoder(nn.Module):
    """
    Autoregressive GRU decoder for particle features.

    v6.1 Update: Uses CircularOutputHead for phi feature to handle periodic
    boundary conditions at ±π.
    """

    def __init__(
        self, context_dim: int, feature_embed_dim: int, hidden_size: int,
        num_layers: int, num_bins: int, feature_dim: int,
        phi_feature_index: int = 3, phi_circular_kernel_size: int = 15
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.feature_dim = feature_dim
        self.phi_feature_index = phi_feature_index

        self.context_projection = nn.Linear(context_dim, hidden_size * num_layers)
        self.gru = nn.GRU(
            input_size=feature_embed_dim, hidden_size=hidden_size,
            num_layers=num_layers, batch_first=True
        )
        self.sos_token = nn.Parameter(torch.randn(1, 1, feature_embed_dim))

        # v6.1: Use CircularOutputHead for phi, regular Linear for others
        self.feature_heads = nn.ModuleList()
        for i in range(feature_dim):
            if i == phi_feature_index:
                # Circular output head for phi (periodic variable)
                self.feature_heads.append(
                    CircularOutputHead(hidden_size, num_bins, phi_circular_kernel_size)
                )
            else:
                # Standard linear head for non-periodic features
                self.feature_heads.append(nn.Linear(hidden_size, num_bins))

        self.stop_head = nn.Linear(hidden_size, 2)

    def _init_hidden(self, context: torch.Tensor) -> torch.Tensor:
        batch_size = context.size(0)
        h_flat = self.context_projection(context)
        h = h_flat.view(batch_size, self.num_layers, self.hidden_size)
        return h.permute(1, 0, 2).contiguous()

    def forward(
        self, context: torch.Tensor, target_features: torch.Tensor,
        feature_embeddings: nn.ModuleList
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = context.size(0)
        h = self._init_hidden(context)

        sos = self.sos_token.expand(batch_size, 1, -1)
        gru_inputs = [sos]
        for i in range(self.feature_dim):
            f_embed = feature_embeddings[i](target_features[:, i:i+1])
            gru_inputs.append(f_embed)

        gru_input_seq = torch.cat(gru_inputs, dim=1)
        gru_outputs, _ = self.gru(gru_input_seq, h)

        feature_logits = []
        for i in range(self.feature_dim):
            logits = self.feature_heads[i](gru_outputs[:, i, :])
            feature_logits.append(logits)

        feature_logits = torch.stack(feature_logits, dim=1)
        stop_logits = self.stop_head(gru_outputs[:, self.feature_dim, :])

        return feature_logits, stop_logits

    def generate_step(
        self, context: torch.Tensor, feature_embeddings: nn.ModuleList,
        temperature: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = context.size(0)
        device = context.device
        h = self._init_hidden(context)
        gru_input = self.sos_token.expand(batch_size, 1, -1)

        sampled_features = torch.zeros(batch_size, self.feature_dim, dtype=torch.long, device=device)

        for i in range(self.feature_dim):
            output, h = self.gru(gru_input, h)
            logits = self.feature_heads[i](output.squeeze(1)) / temperature
            probs = F.softmax(logits, dim=-1)
            sampled = torch.multinomial(probs, 1).squeeze(1)
            sampled_features[:, i] = sampled
            gru_input = feature_embeddings[i](sampled.unsqueeze(1))

        output, _ = self.gru(gru_input, h)
        stop_logits = self.stop_head(output.squeeze(1))
        stop_probs = F.softmax(stop_logits, dim=-1)
        stop_decisions = torch.multinomial(stop_probs, 1).squeeze(1)

        return sampled_features, stop_decisions


class NestedAutoregressiveTransformer(nn.Module):
    """Hierarchical generative model for particle shower simulation."""

    def __init__(
        self, dataset_stats: Dict[str, Any], num_bins: int, feature_dim: int,
        feature_embed_dim: int, num_heads: int, num_layers: int,
        gru_hidden_size: int, gru_num_layers: int,
        max_sequence_length: int, dropout: float,
        # v6.0: Loss function parameters
        ordinal_sigma: float = 2.0,
        regression_weight: float = 0.1,
        stop_loss_weight: float = 0.2,
        # v6.1: Circular output layer parameters for phi
        phi_feature_index: int = 3,
        phi_circular_kernel_size: int = 15,
        phi_ordinal_sigma: float = 0.5  # Smaller sigma for phi
    ):
        super().__init__()

        self.num_bins = num_bins
        self.feature_dim = feature_dim
        self.hidden_dim = feature_dim * feature_embed_dim
        self.gru_hidden_size = gru_hidden_size
        self.gru_num_layers = gru_num_layers

        # v6.0: Store loss parameters
        self.ordinal_sigma = ordinal_sigma
        self.regression_weight = regression_weight
        self.stop_loss_weight = stop_loss_weight

        # v6.1: Store phi parameters
        self.phi_feature_index = phi_feature_index
        self.phi_ordinal_sigma = phi_ordinal_sigma

        self._register_stats_buffers(dataset_stats)

        self.feature_embeddings = nn.ModuleList([
            nn.Embedding(num_bins, feature_embed_dim) for _ in range(feature_dim)
        ])
        self.position_encoding = SinusoidalPositionalEncoding(
            self.hidden_dim, max_sequence_length
        )
        self.transformer_blocks = nn.ModuleList([
            TransformerDecoderBlock(self.hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        self.final_ln = nn.LayerNorm(self.hidden_dim)

        # v6.1: Pass phi parameters to GRUFeatureDecoder
        self.feature_decoder = GRUFeatureDecoder(
            context_dim=self.hidden_dim, feature_embed_dim=feature_embed_dim,
            hidden_size=gru_hidden_size, num_layers=gru_num_layers,
            num_bins=num_bins, feature_dim=feature_dim,
            phi_feature_index=phi_feature_index,
            phi_circular_kernel_size=phi_circular_kernel_size
        )

        self.apply(self._init_weights)

    def _register_stats_buffers(self, stats: Dict[str, Any]) -> None:
        bin_centers = torch.stack([torch.from_numpy(c).float() for c in stats['bin_centers']])
        self.register_buffer('bin_centers', bin_centers)
        bin_edges = torch.stack([torch.from_numpy(e).float() for e in stats['bin_edges']])
        self.register_buffer('bin_edges', bin_edges)
        first_particles = torch.from_numpy(stats['first_particles_array']).float()
        self.register_buffer('first_particles_array', first_particles)

        fp_stats = stats['first_particle_stats']
        self.register_buffer('first_particle_mean', torch.from_numpy(fp_stats['mean']).float())
        self.register_buffer('first_particle_std', torch.from_numpy(fp_stats['std']).float())
        self.register_buffer('first_particle_min', torch.from_numpy(fp_stats['min']).float())
        self.register_buffer('first_particle_max', torch.from_numpy(fp_stats['max']).float())

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    @staticmethod
    def create_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        return mask.masked_fill(mask == 1, float('-inf'))

    def _embed_particles(self, particle_bins: torch.Tensor) -> torch.Tensor:
        embeddings = [
            self.feature_embeddings[i](particle_bins[:, :, i])
            for i in range(self.feature_dim)
        ]
        return torch.cat(embeddings, dim=-1)

    def forward(
        self, input_bins: torch.Tensor, target_features: torch.Tensor,
        causal_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = input_bins.size(1)
        device = input_bins.device

        if causal_mask is None:
            causal_mask = self.create_causal_mask(seq_len, device)

        x = self._embed_particles(input_bins)
        x = self.position_encoding(x)

        for block in self.transformer_blocks:
            x = block(x, causal_mask)

        context = self.final_ln(x)

        B, S, H = context.shape
        context_flat = context.view(B * S, H)

        target_features_flat = target_features.reshape(B * S, self.feature_dim)

        feature_logits_flat, stop_logits_flat = self.feature_decoder(
            context_flat, target_features_flat, self.feature_embeddings
        )

        feature_logits = feature_logits_flat.view(B, S, self.feature_dim, self.num_bins)
        stop_logits = stop_logits_flat.view(B, S, 2)

        return feature_logits, stop_logits

    def _create_ordinal_soft_labels(
        self, targets: torch.Tensor, num_bins: int, sigma: float, device: torch.device
    ) -> torch.Tensor:
        """
        Create soft labels with Gaussian distribution centered at true bin.

        This implements distance-aware label smoothing where adjacent bins
        receive higher probability than distant bins, helping the model
        learn smoother distributions and reducing edge artifacts.

        Args:
            targets: Target bin indices (batch_size,)
            num_bins: Total number of bins
            sigma: Standard deviation for Gaussian (controls smoothness)
            device: PyTorch device

        Returns:
            Soft label distribution (batch_size, num_bins)
        """
        # Create bin indices: (1, num_bins)
        bin_indices = torch.arange(num_bins, device=device, dtype=torch.float).unsqueeze(0)

        # Expand targets: (batch_size, 1)
        targets_expanded = targets.unsqueeze(1).float()

        # Compute distances from each bin to the target bin
        distances = bin_indices - targets_expanded  # (batch_size, num_bins)

        # Gaussian weights: closer bins get higher weight
        weights = torch.exp(-0.5 * (distances / sigma) ** 2)

        # Normalize to create valid probability distribution
        soft_labels = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)

        return soft_labels

    def _create_circular_soft_labels(
        self, targets: torch.Tensor, num_bins: int, sigma: float, device: torch.device
    ) -> torch.Tensor:
        """
        Create soft labels with circular (periodic) boundary conditions.

        For periodic variables like phi (azimuthal angle), bin 0 and bin (num_bins-1)
        are adjacent. This method computes the "wrap-around" distance.

        Args:
            targets: Target bin indices (batch_size,)
            num_bins: Total number of bins
            sigma: Standard deviation for Gaussian (controls smoothness)
            device: PyTorch device

        Returns:
            Soft label distribution (batch_size, num_bins)
        """
        # Create bin indices: (1, num_bins)
        bin_indices = torch.arange(num_bins, device=device, dtype=torch.float).unsqueeze(0)

        # Expand targets: (batch_size, 1)
        targets_expanded = targets.unsqueeze(1).float()

        # Compute linear distances
        linear_dist = torch.abs(bin_indices - targets_expanded)  # (batch_size, num_bins)

        # Compute circular (wrap-around) distances
        # The circular distance is min(linear_dist, num_bins - linear_dist)
        circular_dist = torch.min(linear_dist, num_bins - linear_dist)

        # Gaussian weights based on circular distance
        weights = torch.exp(-0.5 * (circular_dist / sigma) ** 2)

        # Normalize to create valid probability distribution
        soft_labels = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)

        return soft_labels

    def compute_loss(
        self,
        feature_logits: torch.Tensor,
        stop_logits: torch.Tensor,
        target_features: torch.Tensor,
        target_stops: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute total loss: ordinal-aware cross entropy + regression-on-bin-centers + stop loss.

        Phi (azimuth) is handled as periodic:
          - circular soft labels for ordinal CE
          - circular mean + wrapped MSE for regression
        """
        B, S, Fea, N = feature_logits.shape
        device = feature_logits.device

        stop_loss_weight = self.stop_loss_weight
        ordinal_sigma = self.ordinal_sigma
        regression_weight = self.regression_weight

        # Initialize accumulators for losses
        total_ordinal_ce = torch.tensor(0.0, device=device)
        total_regression = torch.tensor(0.0, device=device)

        # Process each feature dimension separately
        # This allows using feature-specific bin centers for regression
        for f in range(Fea):
            # Extract logits and targets for this feature
            f_logits = feature_logits[:, :, f, :]  # (B, S, N)
            f_targets = target_features[:, :, f]    # (B, S)

            # Reshape for batch processing
            f_logits_flat = f_logits.reshape(-1, N)  # (B*S, N)
            f_targets_flat = f_targets.reshape(-1)   # (B*S,)

            # 1. Ordinal-aware Cross Entropy with soft labels
            # Use circular soft labels for phi (feature index 3) due to periodic boundary
            # v6.1: Use self.phi_feature_index and self.phi_ordinal_sigma
            if f == self.phi_feature_index:
                # Use smaller sigma for phi to avoid boundary confusion
                phi_sigma = self.phi_ordinal_sigma
                soft_labels = self._create_circular_soft_labels(
                    f_targets_flat, N, phi_sigma, device
                )
            else:
                soft_labels = self._create_ordinal_soft_labels(
                    f_targets_flat, N, ordinal_sigma, device
                )
            log_probs = F.log_softmax(f_logits_flat, dim=-1)
            ordinal_ce = -(soft_labels * log_probs).sum(dim=-1)  # (B*S,)
            ordinal_ce = ordinal_ce.reshape(B, S)
            total_ordinal_ce = total_ordinal_ce + (ordinal_ce * mask).sum()

            # 2. Regression loss using actual bin center values
            probs = F.softmax(f_logits_flat, dim=-1)  # (B*S, N)

            # Get bin centers for this feature
            # bin_centers shape: (Fea, num_bins) after _register_stats_buffers
            bin_centers_f = self.bin_centers[f]  # (num_bins,)
            if bin_centers_f.shape[0] != N:
                # Defensive: keep shapes consistent even if discretizer produced fewer bins.
                if bin_centers_f.shape[0] < N:
                    padding = bin_centers_f[-1].expand(N - bin_centers_f.shape[0])
                    bin_centers_f = torch.cat([bin_centers_f, padding], dim=0)
                else:
                    bin_centers_f = bin_centers_f[:N]

            # Get target bin center values
            f_targets_clamped = f_targets_flat.clamp(0, bin_centers_f.shape[0] - 1)
            target_value = bin_centers_f[f_targets_clamped]  # (B*S,)

            # MSE regression loss
            # For phi (feature index 3), use circular mean and circular MSE
            # v6.1: Use self.phi_feature_index instead of hardcoded value
            if f == self.phi_feature_index:
                # Use circular mean for periodic variable phi
                # Convert to unit circle representation, compute weighted average, then back to angle
                cos_centers = torch.cos(bin_centers_f)  # (N,)
                sin_centers = torch.sin(bin_centers_f)  # (N,)

                # Probability-weighted circular mean
                cos_expected = (probs * cos_centers.unsqueeze(0)).sum(dim=-1)  # (B*S,)
                sin_expected = (probs * sin_centers.unsqueeze(0)).sum(dim=-1)  # (B*S,)
                expected_value = torch.atan2(sin_expected, cos_expected)  # (B*S,)

                # Circular difference: wrap to [-π, π]
                diff = expected_value - target_value
                diff = torch.remainder(diff + math.pi, 2 * math.pi) - math.pi
            else:
                # Standard linear mean for non-periodic features
                expected_value = (probs * bin_centers_f.unsqueeze(0)).sum(dim=-1)  # (B*S,)
                diff = expected_value - target_value 

            reg_loss = diff ** 2
            reg_loss = reg_loss.reshape(B, S)
            total_regression = total_regression + (reg_loss * mask).sum()

        # Normalize by total number of valid predictions
        num_valid = mask.sum() * Fea + 1e-8
        particle_loss = total_ordinal_ce / num_valid
        regression_loss = total_regression / num_valid

        # 3. Stop prediction loss (standard cross entropy)
        stop_logits_flat = stop_logits.reshape(-1, 2)
        stop_targets_flat = target_stops.reshape(-1)
        stop_ce = F.cross_entropy(stop_logits_flat, stop_targets_flat, reduction='none')
        mask_flat = mask.reshape(-1)
        stop_loss = (stop_ce * mask_flat).sum() / (mask_flat.sum() + 1e-8)

        # Total loss: classification + regression + stop
        total_loss = particle_loss + regression_weight * regression_loss + stop_loss_weight * stop_loss

        return {
            'particle_loss': particle_loss,
            'regression_loss': regression_loss,
            'stop_loss': stop_loss,
            'total_loss': total_loss
        }

    def training_step(
        self, particle_bins: torch.Tensor, stop_flags: torch.Tensor, mask: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Execute one training step (teacher forcing on next-particle targets).
        """
        input_bins = particle_bins[:, :-1, :]
        target_features = particle_bins[:, 1:, :]
        target_stops = stop_flags[:, 1:]
        loss_mask = mask[:, 1:]

        causal_mask = self.create_causal_mask(input_bins.size(1), input_bins.device)
        feature_logits, stop_logits = self.forward(input_bins, target_features, causal_mask)

        return self.compute_loss(
            feature_logits, stop_logits, target_features, target_stops, loss_mask
        )


# =============================================================================
# Section 5: Distributed Training
# =============================================================================

class DistributedTrainer:
    """Trainer with DDP support for multi-GPU training."""

    def __init__(
        self,
        model: nn.Module,
        rank: int,
        world_size: int,
        device: torch.device,
        learning_rate: float,
        num_epochs: int,
        use_amp: bool = True,
        gradient_accumulation_steps: int = 1,
        lr_warmup_ratio: float = 0.25,
        lr_min_ratio: float = 0.01
    ):
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.use_amp = use_amp and device.type == 'cuda'
        self.gradient_accumulation_steps = gradient_accumulation_steps

        if world_size > 1:
            ddp_kwargs = {'find_unused_parameters': False}
            if device.type == 'cuda':
                ddp_kwargs['device_ids'] = [device.index]
            self.model = DDP(model, **ddp_kwargs)
        else:
            self.model = model

        self.base_lr = learning_rate * world_size

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.base_lr,
            betas=(0.9, 0.95),
            weight_decay=0.01
        )

        # Custom learning rate schedule (v5.9):
        # - First lr_warmup_ratio of epochs: maintain high LR
        # - Remaining epochs: cosine decay to lr_min_ratio * base_lr
        self.warmup_epochs = int(num_epochs * lr_warmup_ratio)
        self.decay_epochs = num_epochs - self.warmup_epochs
        self.min_lr = self.base_lr * lr_min_ratio

        # Create custom LR lambda function
        def lr_lambda(epoch):
            if epoch < self.warmup_epochs:
                # Maintain high learning rate during warmup phase
                return 1.0
            else:
                # Cosine decay after warmup
                decay_progress = (epoch - self.warmup_epochs) / max(self.decay_epochs, 1)
                # Cosine annealing from 1.0 to lr_min_ratio
                return lr_min_ratio + (1.0 - lr_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * decay_progress))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda=lr_lambda
        )

        self.scaler = GradScaler(enabled=self.use_amp)

        # Log scheduler info
        if is_main_process(rank):
            print("\n[LR Scheduler]")
            print(f"  Base LR: {self.base_lr:.2e}")
            print(f"  High LR phase: epochs 1-{self.warmup_epochs} ({lr_warmup_ratio*100:.0f}%)")
            print(f"  Cosine decay phase: epochs {self.warmup_epochs+1}-{num_epochs}")
            print(f"  Final LR: {self.min_lr:.2e} ({lr_min_ratio*100:.0f}% of base)")
            print()

    def train_epoch(
        self,
        dataloader: DataLoader,
        epoch: int,
    ) -> Dict[str, float]:
        """Train for one epoch with distributed data parallel."""
        self.model.train()

        if hasattr(dataloader.sampler, 'set_epoch'):
            dataloader.sampler.set_epoch(epoch)

        total_losses = {'total': 0.0, 'particle': 0.0, 'regression': 0.0, 'stop': 0.0}
        num_batches = 0

        iterator = tqdm(dataloader, desc=f"Training Epoch {epoch+1}") \
            if is_main_process(self.rank) else dataloader

        self.optimizer.zero_grad()
        steps_since_update = 0

        for batch_idx, (particle_bins, stop_flags, mask) in enumerate(iterator):
            particle_bins = particle_bins.to(self.device, non_blocking=True)
            stop_flags = stop_flags.to(self.device, non_blocking=True)
            mask = mask.to(self.device, non_blocking=True)

            # With DDP + grad accumulation, avoid all-reduce on non-sync steps.
            sync_step = (batch_idx + 1) % self.gradient_accumulation_steps == 0
            ddp_sync_ctx = (
                self.model.no_sync()
                if (self.world_size > 1 and self.gradient_accumulation_steps > 1 and not sync_step)
                else nullcontext()
            )

            with ddp_sync_ctx:
                with autocast(enabled=self.use_amp):
                    if self.world_size > 1:
                        output = self.model.module.training_step(
                            particle_bins, stop_flags, mask
                        )
                    else:
                        output = self.model.training_step(
                            particle_bins, stop_flags, mask
                        )
                    loss = output['total_loss'] / self.gradient_accumulation_steps

                self.scaler.scale(loss).backward()

            steps_since_update += 1
            if steps_since_update == self.gradient_accumulation_steps:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                steps_since_update = 0

            total_losses['total'] += output['total_loss'].item()
            total_losses['particle'] += output['particle_loss'].item()
            total_losses['regression'] += output['regression_loss'].item()
            total_losses['stop'] += output['stop_loss'].item()
            num_batches += 1

            if is_main_process(self.rank) and hasattr(iterator, 'set_postfix'):
                iterator.set_postfix(loss=f"{output['total_loss'].item():.4f}")

        if steps_since_update != 0:
            # Flush gradients for the last (partial) accumulation window.
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()

        self.scheduler.step()

        avg_losses = {k: v / max(num_batches, 1) for k, v in total_losses.items()}

        for key in avg_losses:
            loss_tensor = torch.tensor(avg_losses[key], device=self.device)
            avg_losses[key] = reduce_tensor(loss_tensor, self.world_size).item()

        # Add current learning rate to return dict
        avg_losses['lr'] = self.get_current_lr()

        return avg_losses

    def get_current_lr(self) -> float:
        """Get current learning rate from scheduler."""
        return self.optimizer.param_groups[0]['lr']

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Evaluate on validation set."""
        self.model.eval()
        total_losses = {'total': 0.0, 'particle': 0.0, 'regression': 0.0, 'stop': 0.0}
        num_batches = 0

        iterator = tqdm(dataloader, desc="Evaluating") if is_main_process(self.rank) else dataloader

        for particle_bins, stop_flags, mask in iterator:
            particle_bins = particle_bins.to(self.device, non_blocking=True)
            stop_flags = stop_flags.to(self.device, non_blocking=True)
            mask = mask.to(self.device, non_blocking=True)

            with autocast(enabled=self.use_amp):
                output = self.model.module.training_step(particle_bins, stop_flags, mask) \
                    if self.world_size > 1 else self.model.training_step(particle_bins, stop_flags, mask)

            total_losses['total'] += output['total_loss'].item()
            total_losses['particle'] += output['particle_loss'].item()
            total_losses['regression'] += output['regression_loss'].item()
            total_losses['stop'] += output['stop_loss'].item()
            num_batches += 1

        avg_losses = {k: v / max(num_batches, 1) for k, v in total_losses.items()}

        for key in avg_losses:
            loss_tensor = torch.tensor(avg_losses[key], device=self.device)
            avg_losses[key] = reduce_tensor(loss_tensor, self.world_size).item()

        return avg_losses

    def save_checkpoint(self, path: str, epoch: int, best_val_loss: float):
        """Save model checkpoint (only on rank 0)."""
        if is_main_process(self.rank):
            model_state = self.model.module.state_dict() if self.world_size > 1 \
                else self.model.state_dict()
            torch.save({
                'epoch': epoch,
                'model_state_dict': model_state,
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict(),
                'best_val_loss': best_val_loss,
            }, path)


# =============================================================================
# Section 6: Distributed Generation (with truncated event discarding)
# =============================================================================

@torch.no_grad()
def distributed_generate(
    model: NestedAutoregressiveTransformer,
    num_samples: int,
    batch_size: int,
    max_length: int,
    rank: int,
    world_size: int,
    device: torch.device,
    temperature: float = 1.0,
    noise_scale: float = 0.1,
    logger: Optional[DistributedLogger] = None
) -> Tuple[List[np.ndarray], int]:
    """
    Generate particle events in parallel across multiple GPUs.

    Events that reach max_length while model still predicts continuation
    are completely discarded (not included in any statistics).

    Returns:
        Tuple of (events, num_discarded):
            - events: List of valid generated events (completed normally)
            - num_discarded: Number of events discarded due to reaching max_length
    """
    model.eval()

    # Divide samples among GPUs
    samples_per_gpu = num_samples // world_size
    extra_samples = num_samples % world_size
    if rank < extra_samples:
        local_num_samples = samples_per_gpu + 1
    else:
        local_num_samples = samples_per_gpu

    if logger:
        logger.info(f"Rank {rank}: Generating {local_num_samples} samples...")

    # Bin edges/centers are registered as buffers on the model.
    bin_edges = model.bin_edges

    # Sample seed particles
    num_seeds = model.first_particles_array.shape[0]
    np.random.seed(42 + rank)
    seed_indices = np.random.choice(num_seeds, size=local_num_samples, replace=True)

    generated_events = []
    local_discarded = 0  # Count discarded events on this GPU

    # Process in batches
    desc = f"GPU {rank} Generating" if rank == 0 else None
    iterator = range(0, local_num_samples, batch_size)
    if rank == 0:
        iterator = tqdm(iterator, desc=desc)

    for batch_start in iterator:
        batch_end = min(batch_start + batch_size, local_num_samples)
        batch_indices = seed_indices[batch_start:batch_end]
        curr_batch_size = len(batch_indices)

        # Initialize storage
        batch_bins = torch.zeros(
            curr_batch_size, max_length, model.feature_dim,
            dtype=torch.long, device=device
        )

        # Get seed particles
        seed_particles = model.first_particles_array[batch_indices]
        seed_features = seed_particles[:, :model.feature_dim]
        seed_stops = seed_particles[:, model.feature_dim]
        batch_active = (seed_stops == 1)
        batch_lengths = torch.ones(curr_batch_size, dtype=torch.long, device=device)

        # Add noise to prevent data leakage
        noise_std = model.first_particle_std.unsqueeze(0) * noise_scale
        noise = torch.randn_like(seed_features) * noise_std
        seed_features_noisy = seed_features + noise

        # Clamp to reasonable range
        feature_min = model.first_particle_min.unsqueeze(0)
        feature_max = model.first_particle_max.unsqueeze(0)
        margin = (feature_max - feature_min) * 0.1
        seed_features_noisy = torch.clamp(
            seed_features_noisy,
            feature_min - margin,
            feature_max + margin
        )

        # Discretize seed features
        for f in range(model.feature_dim):
            edges = bin_edges[f]
            vals = seed_features_noisy[:, f]
            bin_idx = torch.searchsorted(edges, vals) - 1
            batch_bins[:, 0, f] = torch.clamp(bin_idx, 0, model.num_bins - 1)

        # Autoregressive generation
        for step in range(1, max_length):
            if not batch_active.any():
                break

            active_mask = batch_active
            curr_input = batch_bins[active_mask, :step, :]

            # Run Transformer
            causal_mask = model.create_causal_mask(step, device)
            x = model._embed_particles(curr_input)
            x = model.position_encoding(x)

            for block in model.transformer_blocks:
                x = block(x, causal_mask)

            context = model.final_ln(x)[:, -1, :]

            # Generate with GRU
            new_bins, stop_decisions = model.feature_decoder.generate_step(
                context, model.feature_embeddings, temperature
            )

            batch_bins[active_mask, step, :] = new_bins
            batch_lengths[active_mask] += 1

            active_indices = torch.nonzero(batch_active).squeeze(1)
            stopping = (stop_decisions == 0)
            batch_active[active_indices[stopping]] = False

        # Convert to physical coordinates
        events_physical = _bins_to_physics_distributed(
            batch_bins, seed_features_noisy,
            bin_edges, model.feature_dim
        )

        events_np = events_physical.cpu().numpy()
        lengths_np = batch_lengths.cpu().numpy()

        # Events still active after loop = truncated (reached max_length)
        batch_truncated = batch_active.cpu().numpy()

        for i in range(curr_batch_size):
            length = lengths_np[i]
            is_truncated = batch_truncated[i]

            if length > 0 and not is_truncated:
                # Only keep non-truncated events
                generated_events.append(events_np[i, :length, :])
            elif is_truncated:
                # Count discarded events
                local_discarded += 1

    # Synchronize before gathering
    synchronize()

    # Gather all events and discard counts to rank 0
    if world_size > 1:
        all_events = gather_objects(generated_events, world_size, rank)
        all_discarded = gather_objects(local_discarded, world_size, rank)
        if is_main_process(rank):
            combined_events = []
            total_discarded = 0
            for gpu_events, gpu_discarded in zip(all_events, all_discarded):
                combined_events.extend(gpu_events)
                total_discarded += gpu_discarded
            return combined_events, total_discarded
        else:
            return [], 0
    else:
        return generated_events, local_discarded


def _bins_to_physics_distributed(
    batch_bins: torch.Tensor,
    seed_features: torch.Tensor,
    bin_edges: torch.Tensor,
    feature_dim: int
) -> torch.Tensor:
    """Convert bins to physical coordinates."""
    device = batch_bins.device
    B, max_len, _ = batch_bins.shape

    continuous = torch.zeros(B, max_len, feature_dim, device=device)
    noise = torch.rand(B, max_len, feature_dim, device=device)

    for f in range(feature_dim):
        f_bins = batch_bins[:, :, f]
        edges = bin_edges[f]
        lower = edges[f_bins]
        upper = edges[torch.clamp(f_bins + 1, max=edges.shape[0] - 1)]
        continuous[:, :, f] = lower + noise[:, :, f] * (upper - lower)

    continuous[:, 0, :] = seed_features

    log_dt = continuous[:, :, 0]
    log_pt = continuous[:, :, 1]
    eta = continuous[:, :, 2]
    phi = continuous[:, :, 3]

    dt = torch.exp(log_dt)
    pt = torch.exp(log_pt)
    time_abs = torch.cumsum(dt, dim=1)

    theta = 2.0 * torch.atan(torch.exp(-eta))
    pz = pt / (torch.tan(theta) + 1e-9)
    px = pt * torch.cos(phi)
    py = pt * torch.sin(phi)
    E = torch.ones_like(dt)

    return torch.stack([time_abs, E, px, py, pz, eta], dim=-1)


# =============================================================================
# Section 6.1: Rapidity Cutoff Utilities
# =============================================================================

def calculate_rapidity(E: np.ndarray, pz: np.ndarray) -> np.ndarray:
    """
    Calculate rapidity from energy and longitudinal momentum.

    Rapidity y = arctanh(pz/E) = 0.5 * ln((E+pz)/(E-pz))

    Note: for massless particles one often uses E = |p| (momentum magnitude).

    Args:
        E: Energy array
        pz: Longitudinal momentum array

    Returns:
        Rapidity array
    """
    # Avoid division by zero and numerical issues
    eps = 1e-10
    E_safe = np.maximum(np.abs(E), eps)

    # Use arctanh formula with clipping to avoid infinity
    ratio = np.clip(pz / E_safe, -1 + eps, 1 - eps)
    rapidity = np.arctanh(ratio)

    return rapidity


def truncate_events_by_rapidity(
    events: List[np.ndarray],
    rapidity_cutoff: float = 0.8
) -> Tuple[List[np.ndarray], int, int]:
    """
    Truncate generated events based on rapidity cutoff.

    For each event, find the first particle where |rapidity| < rapidity_cutoff,
    and truncate the event at that point (INCLUDING that particle).
    The last particle in the truncated event is the one that triggered the cutoff.

    The generated event format is: [time_abs, E, px, py, pz, eta]

    v6.3 fix: do not trust the stored E column for generated events; use
    |p| = sqrt(px^2 + py^2 + pz^2) as the (massless) energy when computing rapidity,
    so the cutoff depends on direction rather than an arbitrary momentum scale.

    Args:
        events: List of generated events, each with shape (n_particles, 6)
        rapidity_cutoff: Rapidity threshold. |y| < this value triggers truncation.

    Returns:
        Tuple of:
            - truncated_events: List of truncated events (non-empty only)
            - num_truncated: Number of events that were truncated
            - num_discarded: Number of events discarded (empty input)
    """
    truncated_events = []
    num_truncated = 0
    num_discarded = 0

    for event in events:
        if len(event) == 0:
            num_discarded += 1
            continue

        # Compute (massless) energy from momentum magnitude for rapidity calculation.
        # Event format: [time_abs, E, px, py, pz, eta]
        px = event[:, 2]
        py = event[:, 3]
        pz = event[:, 4]
        E = np.sqrt(px**2 + py**2 + pz**2)

        # Calculate rapidity for all particles
        rapidity = calculate_rapidity(E, pz)

        # Find first particle where |rapidity| < cutoff
        below_cutoff = np.abs(rapidity) < rapidity_cutoff
        cutoff_indices = np.where(below_cutoff)[0]

        if len(cutoff_indices) > 0:
            # Truncate at first cutoff point (INCLUDE the cutoff particle)
            truncate_idx = cutoff_indices[0]
            num_truncated += 1

            # Keep particles up to and including the cutoff particle
            truncated_event = event[:truncate_idx + 1, :]
            truncated_events.append(truncated_event)
        else:
            # No truncation needed, keep entire event
            truncated_events.append(event)

    return truncated_events, num_truncated, num_discarded


# =============================================================================
# Section 7: Visualization
# =============================================================================

class DistributionAnalyzer:
    """Visualization tools (runs only on main process)."""

    # Paper-facing legend labels (avoid generic "real"/"generated").
    _PAPER_REAL_LABEL = "ngl-resum"
    _PAPER_MODEL_LABEL = "nested-gpt"

    @staticmethod
    def analyze_real_data(data_path: str, save_dir: str) -> Dict[str, float]:
        """Analyze real training data."""
        data = np.loadtxt(data_path, delimiter=',', skiprows=1)

        times = data[:, 1]
        p0 = data[:, 2]
        px, py, pz = data[:, 3], data[:, 4], data[:, 5]

        pt = np.sqrt(px**2 + py**2)
        theta = np.arctan2(pt, pz)
        theta_safe = np.where(theta < 0, theta + np.pi, theta)
        eta = -np.log(np.tan(theta_safe / 2.0 + 1e-8))

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle("Real Data Distributions", fontsize=14)

        axes[0, 0].hist(times, bins=100, alpha=0.7, color='blue')
        axes[0, 0].set_title("Time")
        axes[0, 1].hist(p0, bins=100, alpha=0.7, color='green')
        axes[0, 1].set_title("Energy")
        axes[0, 2].hist(eta, bins=100, alpha=0.7, color='red', range=(-10, 10))
        axes[0, 2].set_title("Pseudorapidity")
        axes[1, 0].hist(pt, bins=100, alpha=0.7, color='purple')
        axes[1, 0].set_title("Transverse Momentum")
        axes[1, 1].hist(pz, bins=100, alpha=0.7, color='orange')
        axes[1, 1].set_title("Longitudinal Momentum")
        axes[1, 2].axis('off')

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "real_data_distribution.png"), dpi=150)
        plt.close()

        return {
            "num_events": len(np.unique(data[:, 0])),
            "num_particles": len(data),
        }

    # -------------------------------------------------------------------------
    # Paper-quality comparison plot (v6.3+: time + rapidity only)
    # -------------------------------------------------------------------------

    @staticmethod
    def _load_real_particles_time_rapidity(
        data_path: str,
        max_particles: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load real CSV and return flattened per-particle arrays for:
          - absolute time
          - rapidity y (computed with E=|p|)

        Only keeps the first max_particles per event (same convention as other
        comparison helpers).
        """
        # Load only the columns we need to reduce memory pressure on large datasets.
        # Expected CSV columns (by usage elsewhere in this file):
        #   0: event_id, 1: time, 3: px, 4: py, 5: pz
        # Note: np.loadtxt returns float dtype; event_id is cast to int below.
        usecols = (0, 1, 3, 4, 5)
        data = np.loadtxt(
            data_path, delimiter=",", skiprows=1, usecols=usecols, dtype=np.float32
        )
        if data.size == 0:
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

        event_ids = data[:, 0].astype(np.int64)
        sort_idx = np.argsort(event_ids, kind='stable')
        data = data[sort_idx]
        event_ids = event_ids[sort_idx]

        # Keep first max_particles particles per event.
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
        rapidity = calculate_rapidity(E, pz).astype(np.float32)

        return times, rapidity

    @staticmethod
    def _load_generated_particles_time_rapidity(
        generated_events: List[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert generated events (list of (n,6) arrays) to flattened arrays of:
          - absolute time
          - rapidity y (computed with E=|p|; generated E column is not trusted)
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
        rapidity = calculate_rapidity(E, pz).astype(np.float32)

        return times, rapidity

    @staticmethod
    def _load_real_events_as_generated_format(
        data_path: str,
        max_particles: int,
    ) -> List[np.ndarray]:
        """
        Load real CSV and return per-event arrays in the same 6-column format used
        for generated events:
          [time_abs, E, px, py, pz, eta]

        Only keeps the first max_particles per event, preserving the original
        within-event order (stable sort by event_id).
        """
        # Expected CSV columns:
        #   0: event_id, 1: time, 3: px, 4: py, 5: pz
        usecols = (0, 1, 3, 4, 5)
        data = np.loadtxt(
            data_path, delimiter=",", skiprows=1, usecols=usecols, dtype=np.float32
        )
        if data.size == 0:
            return []

        event_ids = data[:, 0].astype(np.int64)
        sort_idx = np.argsort(event_ids, kind="stable")
        data = data[sort_idx]
        event_ids = event_ids[sort_idx]

        # Keep the first max_particles particles per event (in this sorted view).
        _, event_counts = np.unique(event_ids, return_counts=True)
        starts = np.repeat(np.cumsum(np.r_[0, event_counts[:-1]]), event_counts)
        within_event_idx = np.arange(len(event_ids), dtype=np.int64) - starts
        valid_mask = within_event_idx < max_particles
        data = data[valid_mask]
        event_ids = event_ids[valid_mask]

        if data.size == 0:
            return []

        _, start_indices, counts = np.unique(event_ids, return_index=True, return_counts=True)
        events: List[np.ndarray] = []
        for start, count in zip(start_indices, counts):
            block = data[start:start + count]
            times = block[:, 1].astype(np.float32)
            px = block[:, 2].astype(np.float32)
            py = block[:, 3].astype(np.float32)
            pz = block[:, 4].astype(np.float32)
            E = np.sqrt(px**2 + py**2 + pz**2).astype(np.float32)

            event = np.zeros((count, 6), dtype=np.float32)
            event[:, 0] = times
            event[:, 1] = E
            event[:, 2] = px
            event[:, 3] = py
            event[:, 4] = pz
            # event[:, 5] (eta) is unused for this paper plot.
            events.append(event)

        return events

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
        gen_time, gen_y = DistributionAnalyzer._load_generated_particles_time_rapidity(
            generated_events
        )

        if real_time.size == 0 or gen_time.size == 0:
            print("[paper-compare] Empty real or generated data; skipping plot.")
            return

        # Use rc_context to avoid affecting training/debug plots.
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
            # Embed text as text in vector formats when possible.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }

        # For line-style overlays we avoid a y-axis that starts at 0, which can visually
        # flatten differences between curves in a way that is easy to misread in print.
        def _set_line_ylim_not_from_zero(ax: plt.Axes, h1: np.ndarray, h2: np.ndarray) -> None:
            pos = np.concatenate([h1[h1 > 0.0], h2[h2 > 0.0]])
            if pos.size == 0:
                return
            # Use a small percentile to keep most of the shape while ensuring ymin > 0.
            y_lo = float(np.percentile(pos, 5))
            y_hi = float(np.max(pos))
            if not np.isfinite(y_lo) or not np.isfinite(y_hi) or y_hi <= 0.0:
                return
            ymin = max(0.5 * y_lo, 0.1 * np.min(pos))
            ymax = 1.05 * y_hi
            if ymin < ymax:
                ax.set_ylim(ymin, ymax)

        # Precompute histogram heights with fixed bin edges. We deliberately plot with
        # ax.step rather than ax.hist(histtype="step") to avoid the vertical "closure"
        # segment at the left boundary (e.g. at t=0) that can be misread as a delta spike.
        time_edges = np.linspace(time_range[0], time_range[1], time_bins + 1, dtype=np.float64)
        rap_edges = np.linspace(rapidity_range[0], rapidity_range[1], rapidity_bins + 1, dtype=np.float64)

        real_time_h, _ = np.histogram(real_time, bins=time_edges, density=True)
        gen_time_h, _ = np.histogram(gen_time, bins=time_edges, density=True)
        real_y_h, _ = np.histogram(real_y, bins=rap_edges, density=True)
        gen_y_h, _ = np.histogram(gen_y, bins=rap_edges, density=True)

        with mpl.rc_context(paper_rc):
            fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)

            # Consistent, paper-friendly colors.
            real_color = "blue"  # colorblind-friendly blue
            gen_color = "orange"  # colorblind-friendly orange/red

            # Left: Time (outline only, without boundary closure artifacts).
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

            # Right: Rapidity (same plotting style as time).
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

            # Save high-quality raster; callers can pass a .pdf path for vector output.
            fig.savefig(save_path, bbox_inches="tight", pad_inches=0.02)
            plt.close(fig)

    @staticmethod
    def compare_distributions_paper_truncated(
        real_data_path: str,
        generated_events: List[np.ndarray],
        save_path: str,
        max_particles: int = 100,
        rapidity_cutoff: float = 0.8,
        time_bins: int = 128,
        time_range: Tuple[float, float] = (0.0, 0.25),
        rapidity_bins: int = 128,
        rapidity_range: Tuple[float, float] = (-10.0, 10.0),
        title: Optional[str] = None,
        real_label: str = _PAPER_REAL_LABEL,
        model_label: str = _PAPER_MODEL_LABEL,
    ) -> None:
        """
        Paper-quality comparison plot for rapidity-truncated events, matching
        the style of compare_distributions_paper.

        Truncation rule: for each event, truncate at the first particle with
        |y| < rapidity_cutoff (including that particle).
        """
        import matplotlib as mpl

        real_events = DistributionAnalyzer._load_real_events_as_generated_format(
            real_data_path, max_particles=max_particles
        )
        if not real_events or not generated_events:
            print("[paper-compare-truncated] Empty real or generated events; skipping plot.")
            return

        trunc_real, _, _ = truncate_events_by_rapidity(real_events, rapidity_cutoff=rapidity_cutoff)
        trunc_gen, _, _ = truncate_events_by_rapidity(generated_events, rapidity_cutoff=rapidity_cutoff)

        # Flatten to per-particle arrays for the paper plot.
        real_time, real_y = DistributionAnalyzer._load_generated_particles_time_rapidity(trunc_real)
        gen_time, gen_y = DistributionAnalyzer._load_generated_particles_time_rapidity(trunc_gen)

        if real_time.size == 0 or gen_time.size == 0:
            print("[paper-compare-truncated] Empty truncated real or generated data; skipping plot.")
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
    def _compute_histogram_with_error_gpu(
        events_data: List[np.ndarray], bins: int, data_range: Tuple[float, float],
        density: bool = True, device: Optional[torch.device] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        GPU-accelerated histogram computation with event-level standard error.

        Uses PyTorch for vectorized batch processing on GPU, achieving significant
        speedup over the naive loop-based implementation.

        Args:
            events_data: List of arrays, each containing feature values for one event's particles
            bins: Number of histogram bins
            data_range: (min, max) range for the histogram
            density: If True, normalize to probability density
            device: PyTorch device (defaults to cuda:0 if available, else cpu)

        Returns:
            bin_centers, heights, errors, bin_edges (all as numpy arrays)
        """
        n_events = len(events_data)
        if n_events == 0:
            bin_edges = np.linspace(data_range[0], data_range[1], bins + 1)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            return bin_centers, np.zeros(bins), np.zeros(bins), bin_edges

        # Determine device
        if device is None:
            device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        # Compute bin edges
        bin_edges = np.linspace(data_range[0], data_range[1], bins + 1)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        bin_width = bin_edges[1] - bin_edges[0]
        bin_edges_tensor = torch.from_numpy(bin_edges).float().to(device)

        # Find max event length for padding
        event_lengths = np.array([len(e) for e in events_data])
        max_len = event_lengths.max()

        # Pad events to same length and create mask
        # Use a value outside the range for padding (will be ignored)
        pad_value = data_range[0] - 1.0
        padded_data = np.full((n_events, max_len), pad_value, dtype=np.float32)
        for i, event in enumerate(events_data):
            if len(event) > 0:
                padded_data[i, :len(event)] = event

        # Transfer to GPU
        data_tensor = torch.from_numpy(padded_data).to(device)  # (n_events, max_len)
        lengths_tensor = torch.from_numpy(event_lengths).to(device)  # (n_events,)

        # Create mask for valid particles
        indices = torch.arange(max_len, device=device).unsqueeze(0)  # (1, max_len)
        mask = indices < lengths_tensor.unsqueeze(1)  # (n_events, max_len)
        # Match numpy/matplotlib semantics: ignore values outside the requested range.
        mask = mask & (data_tensor >= data_range[0]) & (data_tensor <= data_range[1])

        # Find bin indices using bucketize
        # bucketize returns index i such that bin_edges[i-1] <= x < bin_edges[i]
        bin_indices = torch.bucketize(data_tensor, bin_edges_tensor[1:-1])  # (n_events, max_len)

        # Clamp to valid range and apply mask
        bin_indices = bin_indices.clamp(0, bins - 1)

        # Count particles per event per bin using scatter_add
        # Create one-hot-like representation and sum
        event_bin_counts = torch.zeros(n_events, bins, device=device, dtype=torch.float32)

        # Use scatter_add for efficient counting
        # Flatten for scatter operation
        flat_indices = bin_indices.view(-1)  # (n_events * max_len,)
        flat_mask = mask.view(-1).float()  # (n_events * max_len,)

        # Create event indices for 2D scatter
        event_indices = torch.arange(n_events, device=device).unsqueeze(1).expand(-1, max_len).reshape(-1)

        # Scatter add with mask
        combined_indices = event_indices * bins + flat_indices  # Linear index into (n_events, bins)
        event_bin_counts_flat = torch.zeros(n_events * bins, device=device, dtype=torch.float32)
        event_bin_counts_flat.scatter_add_(0, combined_indices, flat_mask)
        event_bin_counts = event_bin_counts_flat.view(n_events, bins)

        # Compute statistics on GPU
        total_counts = event_bin_counts.sum(dim=0)  # (bins,)
        total_in_range = total_counts.sum()

        if density and total_in_range > 0:
            # Normalize to density
            heights = total_counts / (total_in_range * bin_width)

            # Event densities for error calculation
            # Use per-event average particles (total_in_range / n_events) for normalization
            avg_particles_per_event = total_in_range / n_events
            event_densities = event_bin_counts / (avg_particles_per_event * bin_width)

            # Standard error calculation
            if n_events > 1:
                # Compute std with Bessel correction
                mean_density = event_densities.mean(dim=0)
                variance = ((event_densities - mean_density) ** 2).sum(dim=0) / (n_events - 1)
                sample_std = torch.sqrt(variance)
                errors = sample_std / math.sqrt(n_events)
            else:
                errors = torch.zeros(bins, device=device)
        else:
            heights = total_counts.float()
            if n_events > 1:
                mean_counts = event_bin_counts.mean(dim=0)
                variance = ((event_bin_counts - mean_counts) ** 2).sum(dim=0) / (n_events - 1)
                sample_std = torch.sqrt(variance)
                errors = sample_std / math.sqrt(n_events)
            else:
                errors = torch.zeros(bins, device=device)

        # Transfer back to CPU
        return bin_centers, heights.cpu().numpy(), errors.cpu().numpy(), bin_edges

    @staticmethod
    def _compute_histogram_with_error(
        events_data: List[np.ndarray], bins: int, data_range: Tuple[float, float],
        density: bool = True, use_gpu: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute histogram with standard error for each bin using event-level statistics.

        Automatically selects GPU or CPU implementation based on availability and use_gpu flag.

        Args:
            events_data: List of arrays, each containing feature values for one event's particles
            bins: Number of histogram bins
            data_range: (min, max) range for the histogram
            density: If True, normalize to probability density
            use_gpu: If True and GPU available, use GPU acceleration

        Returns:
            bin_centers, heights, errors, bin_edges
        """
        if use_gpu and torch.cuda.is_available():
            return DistributionAnalyzer._compute_histogram_with_error_gpu(
                events_data, bins, data_range, density
            )
        else:
            return DistributionAnalyzer._compute_histogram_with_error_cpu(
                events_data, bins, data_range, density
            )

    @staticmethod
    def _compute_histogram_with_error_cpu(
        events_data: List[np.ndarray], bins: int, data_range: Tuple[float, float], density: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        CPU-optimized histogram computation using vectorized numpy operations.

        Uses numpy's advanced indexing and vectorization for better performance
        than naive loops, while maintaining compatibility when GPU is unavailable.
        """
        n_events = len(events_data)
        if n_events == 0:
            bin_edges = np.linspace(data_range[0], data_range[1], bins + 1)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            return bin_centers, np.zeros(bins), np.zeros(bins), bin_edges

        # Compute bin edges
        bin_edges = np.linspace(data_range[0], data_range[1], bins + 1)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        bin_width = bin_edges[1] - bin_edges[0]

        # Vectorized approach: concatenate all data with event labels
        # Then use numpy bincount for fast histogram computation
        event_lengths = np.array([len(e) for e in events_data])
        total_particles = event_lengths.sum()

        if total_particles == 0:
            return bin_centers, np.zeros(bins), np.zeros(bins), bin_edges

        # Concatenate all particle data
        all_particles = np.concatenate(events_data)

        # Create event labels for each particle
        event_labels = np.repeat(np.arange(n_events), event_lengths)

        # Match numpy/matplotlib semantics: ignore values outside the requested range.
        in_range = (all_particles >= data_range[0]) & (all_particles <= data_range[1])
        all_particles = all_particles[in_range]
        event_labels = event_labels[in_range]
        if len(all_particles) == 0:
            return bin_centers, np.zeros(bins), np.zeros(bins), bin_edges

        # Digitize all particles at once
        bin_indices = np.digitize(all_particles, bin_edges[1:-1])
        bin_indices = np.clip(bin_indices, 0, bins - 1)

        # Create combined index for 2D bincount
        combined_idx = event_labels * bins + bin_indices

        # Count using bincount
        counts_flat = np.bincount(combined_idx, minlength=n_events * bins)
        event_bin_counts = counts_flat.reshape(n_events, bins).astype(np.float64)

        # Compute statistics
        total_counts = event_bin_counts.sum(axis=0)
        total_in_range = total_counts.sum()

        if density and total_in_range > 0:
            heights = total_counts / (total_in_range * bin_width)
            # Use per-event average particles (total_in_range / n_events) for normalization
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
        ax: plt.Axes, real_events: List[np.ndarray], gen_events: List[np.ndarray],
        bins: int, data_range: Tuple[float, float], title: str, xlabel: str,
        errorbar_interval: int = 5, use_log_scale: bool = False
    ) -> float:
        """
        Plot histogram comparison with errorbars using event-level statistics.

        Args:
            ax: Matplotlib axes to plot on
            real_events: List of arrays, each containing feature values for one real event
            gen_events: List of arrays, each containing feature values for one generated event
            bins: Number of histogram bins
            data_range: (min, max) range for the histogram
            title: Plot title
            xlabel: X-axis label
            errorbar_interval: Show errorbar every N bins
            use_log_scale: Use logarithmic y-axis

        Returns:
            max_error: Maximum standard error across all bins (in density units)
        """
        # Compute histograms once (avoid re-histogramming huge flattened arrays).
        bin_centers, real_heights, _, bin_edges = DistributionAnalyzer._compute_histogram_with_error(
            real_events, bins, data_range
        )
        _, gen_heights, gen_errors, _ = DistributionAnalyzer._compute_histogram_with_error(
            gen_events, bins, data_range
        )

        bin_width = (bin_edges[1] - bin_edges[0]) if len(bin_edges) > 1 else 1.0

        ax.bar(
            bin_centers, real_heights, width=bin_width, alpha=0.5, label=DistributionAnalyzer._PAPER_REAL_LABEL,
            color='blue', align='center'
        )
        ax.bar(
            bin_centers, gen_heights, width=bin_width, alpha=0.5, label=DistributionAnalyzer._PAPER_MODEL_LABEL,
            color='orange', align='center'
        )

        max_error = float(np.max(gen_errors)) if len(gen_errors) > 0 else 0.0

        # Add errorbars at specified intervals
        errorbar_indices = np.arange(errorbar_interval // 2, bins, errorbar_interval)
        valid_mask = gen_heights[errorbar_indices] > 0
        eb_centers = bin_centers[errorbar_indices][valid_mask]
        eb_heights = gen_heights[errorbar_indices][valid_mask]
        eb_errors = gen_errors[errorbar_indices][valid_mask]

        if len(eb_centers) > 0:
            ax.errorbar(eb_centers, eb_heights, yerr=eb_errors, fmt='none',
                       ecolor='red', elinewidth=1.5, capsize=3, capthick=1.5,
                       label=f"{DistributionAnalyzer._PAPER_MODEL_LABEL} $\\pm 1$ SE", alpha=0.8)

        ax.set_xlabel(xlabel)
        ax.set_ylabel('Density')
        ax.legend(frameon=False, loc='best', fontsize=8)

        if use_log_scale:
            ax.set_yscale('log')

        return max_error

    @staticmethod
    def _load_real_events_for_comparison(
        data_path: str, max_particles: int
    ) -> Tuple[
        List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray], int, int
    ]:
        """
        Load a CSV dataset and return per-event feature lists for plotting.

        Returns:
          (events_times, events_pt, events_eta, events_phi, events_lengths, n_events, n_particles)
        """
        data = np.loadtxt(data_path, delimiter=',', skiprows=1)
        if data.size == 0:
            return [], [], [], [], [], 0, 0

        event_ids = data[:, 0].astype(np.int64)
        sort_idx = np.argsort(event_ids, kind='stable')
        data = data[sort_idx]
        event_ids = event_ids[sort_idx]

        # Keep the first max_particles particles per event (in this sorted view).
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
        """
        Convert generated events into per-event feature lists for plotting.

        Returns:
          (events_times, events_pt, events_eta, events_phi, events_lengths,
           times_all, eta_all, n_events, n_particles)
        """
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
        real_data_path: str, generated_events: List[np.ndarray],
        save_path: str, max_particles: int = 100,
        errorbar_interval: int = 1, num_discarded: int = 0
    ) -> None:
        """
        Compare generated vs real distributions and save a summary figure.

        Standard errors are computed from event-level variability.
        """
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
        ) = DistributionAnalyzer._load_real_events_for_comparison(real_data_path, max_particles)

        print(
            f"[compare] Real data processed: {n_real_events} events, {n_real_particles} particles "
            f"({time.time() - start_time:.2f}s)"
        )

        if not generated_events:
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

        # =====================================================================
        # Step 2.5: Sample same number of events from real data for SE comparison
        # =====================================================================
        step25_start = time.time()
        print(f"[compare] Sampling {n_gen_events} events from real data for SE comparison...")

        # Check if we have enough real events
        if n_gen_events > n_real_events:
            print(f"[compare] Warning: Generated events ({n_gen_events}) > Real events ({n_real_events})")
            print(f"[compare] Using all {n_real_events} real events for comparison")
            sample_size = n_real_events
            sampled_indices = np.arange(n_real_events)
        else:
            sample_size = n_gen_events
            # Random sampling without replacement
            np.random.seed(42)  # For reproducibility
            sampled_indices = np.random.choice(n_real_events, size=sample_size, replace=False)

        # Extract sampled events for each feature
        sampled_real_events_times = [real_events_times[i] for i in sampled_indices]
        sampled_real_events_pt = [real_events_pt[i] for i in sampled_indices]
        sampled_real_events_eta = [real_events_eta[i] for i in sampled_indices]
        sampled_real_events_phi = [real_events_phi[i] for i in sampled_indices]
        sampled_real_events_lengths = [real_events_lengths[i] for i in sampled_indices]

        print(
            f"[compare] Sampled {sample_size} real events for SE comparison "
            f"({time.time() - step25_start:.2f}s)"
        )

        # =====================================================================
        # Step 3: Create figure and compute histograms
        # =====================================================================
        step3_start = time.time()
        print("[compare] Computing histograms and creating plots...")

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        epoch_info = os.path.basename(save_path).split('_')[-1].split('.')[0]

        # Collect max standard errors for each subplot
        max_errors = {}

        # Plot 1: Time Distribution
        max_errors['Time'] = DistributionAnalyzer._plot_histogram_with_errorbar(
            axes[0, 0], real_events_times, gen_events_times,
            bins=100, data_range=(0, 0.25),
            title="Time Distribution", xlabel=r"$t$",
            errorbar_interval=errorbar_interval
        )

        # Plot 2: Multiplicity (Event Length)
        max_errors['Multiplicity'] = DistributionAnalyzer._plot_histogram_with_errorbar(
            axes[0, 1], real_events_lengths, gen_events_lengths,
            bins=100, data_range=(0, 100),
            title="Multiplicity (Event Length)", xlabel=r"$N$",
            errorbar_interval=errorbar_interval, use_log_scale=True
        )

        # Plot 3: Pseudorapidity (Eta)
        max_errors['Eta'] = DistributionAnalyzer._plot_histogram_with_errorbar(
            axes[0, 2], real_events_eta, gen_events_eta,
            bins=100, data_range=(-10, 10),
            title="Pseudorapidity (η)", xlabel=r"$\eta$",
            errorbar_interval=errorbar_interval
        )

        # Plot 4: Transverse Momentum (pT)
        max_errors['pT'] = DistributionAnalyzer._plot_histogram_with_errorbar(
            axes[1, 0], real_events_pt, gen_events_pt,
            bins=100, data_range=(0, 1.0),
            title="Transverse Momentum (pT)", xlabel=r"$p_T$ [GeV]",
            errorbar_interval=errorbar_interval, use_log_scale=True
        )

        # Plot 5: Azimuthal Angle (Phi)
        max_errors['Phi'] = DistributionAnalyzer._plot_histogram_with_errorbar(
            axes[1, 1], real_events_phi, gen_events_phi,
            bins=100, data_range=(-np.pi, np.pi),
            title="Azimuthal Angle (φ)", xlabel=r"$\phi$ [rad]",
            errorbar_interval=errorbar_interval
        )

        print(f"[compare] Histograms computed ({time.time() - step3_start:.2f}s)")

        # =====================================================================
        # Step 3.5: Compute SE for sampled real data and compare with generated
        # =====================================================================
        step35_start = time.time()
        print("[compare] Computing standard errors for sampled real data...")

        # Define histogram parameters for each feature (same as used in plotting)
        feature_configs = {
            'Time': {'events': sampled_real_events_times, 'bins': 100, 'range': (0, 0.25)},
            'Multiplicity': {'events': sampled_real_events_lengths, 'bins': 100, 'range': (0, 100)},
            'Eta': {'events': sampled_real_events_eta, 'bins': 100, 'range': (-10, 10)},
            'pT': {'events': sampled_real_events_pt, 'bins': 100, 'range': (0, 1.0)},
            'Phi': {'events': sampled_real_events_phi, 'bins': 100, 'range': (-np.pi, np.pi)},
        }

        # Compute max SE for sampled real data
        sampled_real_max_errors = {}
        for name, config in feature_configs.items():
            _, _, errors, _ = DistributionAnalyzer._compute_histogram_with_error(
                config['events'], config['bins'], config['range'], density=True
            )
            sampled_real_max_errors[name] = np.max(errors) if len(errors) > 0 else 0.0

        print(f"[compare] Sampled real data SE computed ({time.time() - step35_start:.2f}s)")

        # Print comparison of max standard errors
        print(f"\n{'='*70}")
        print(f"[compare] Standard Error Comparison (Epoch {epoch_info})")
        print(f"  Valid generated events: {n_gen_events}")
        print(f"  Sampled real events:    {sample_size}")
        print(f"{'='*70}")
        print(f"  {'Feature':<12s} | {'Generated SE':>14s} | {'Real (sampled) SE':>18s} | {'Ratio (Gen/Real)':>16s}")
        print(f"  {'-'*12}-+-{'-'*14}-+-{'-'*18}-+-{'-'*16}")
        for name in ['Time', 'Multiplicity', 'Eta', 'pT', 'Phi']:
            gen_se = max_errors[name]
            real_se = sampled_real_max_errors[name]
            ratio = gen_se / real_se if real_se > 0 else float('inf')
            print(f"  {name:<12s} | {gen_se:>14.6e} | {real_se:>18.6e} | {ratio:>16.4f}")
        print(f"{'='*70}\n")

        # Persist the table so it can be reused for paper tables/plots without re-running generation.
        try:
            import csv

            out_dir = os.path.dirname(os.path.abspath(save_path)) or os.getcwd()
            se_csv_path = os.path.join(out_dir, "standard_error_comparison.csv")
            write_header = not os.path.exists(se_csv_path)

            with open(se_csv_path, "a", newline="") as f:
                writer = csv.writer(f)
                if write_header:
                    writer.writerow(
                        [
                            "epoch",
                            "valid_generated_events",
                            "generated_particles",
                            "sampled_real_events",
                            "real_events_total",
                            "real_particles_total",
                            "discarded_events",
                            "feature",
                            "generated_max_se",
                            "real_sampled_max_se",
                            "ratio_gen_over_real",
                        ]
                    )
                for name in ["Time", "Multiplicity", "Eta", "pT", "Phi"]:
                    gen_se = float(max_errors[name])
                    real_se = float(sampled_real_max_errors[name])
                    ratio = gen_se / real_se if real_se > 0 else float("inf")
                    writer.writerow(
                        [
                            epoch_info,
                            int(n_gen_events),
                            int(n_gen_particles),
                            int(sample_size),
                            int(n_real_events),
                            int(n_real_particles),
                            int(num_discarded),
                            name,
                            gen_se,
                            real_se,
                            ratio,
                        ]
                    )
        except Exception as e:
            print(f"[compare] Warning: failed to write standard_error_comparison.csv ({e})")

        # Plot 6: 2D Distribution (Time vs Eta)
        if len(gen_times_all) > 0:
            h = axes[1, 2].hist2d(
                gen_times_all, gen_eta_all, bins=100, cmap='viridis',
                range=[[0, 0.25], [-10, 10]]
            )
            plt.colorbar(h[3], ax=axes[1, 2])
        axes[1, 2].set_xlabel(r"$t$")
        axes[1, 2].set_ylabel(r"$\eta$")

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

        total_time = time.time() - start_time
        print(f"[compare] Total post-processing time: {total_time:.2f}s")

    @staticmethod
    def compare_distributions_truncated(
        truncated_real_data_path: str,
        truncated_generated_events: List[np.ndarray],
        save_path: str,
        max_particles: int = 100,
        errorbar_interval: int = 1,
        num_truncated: int = 0,
        num_discarded: int = 0,
        rapidity_cutoff: float = 0.8
    ) -> None:
        """
        Compare truncated generated vs truncated real distributions.

        This function is similar to compare_distributions but specifically for
        comparing events that have been truncated by rapidity cutoff.

        Args:
            truncated_real_data_path: Path to truncated real data (emission_data.txt)
            truncated_generated_events: List of truncated generated events
            save_path: Path to save the comparison plot
            max_particles: Maximum particles per event to consider
            errorbar_interval: Interval for error bar display
            num_truncated: Number of events that were truncated
            num_discarded: Number of events discarded (truncated to zero)
            rapidity_cutoff: Rapidity threshold used for truncation
        """
        import time
        start_time = time.time()

        print(f"\n[compare-truncated] === Truncated Distribution Comparison (|y| < {rapidity_cutoff}) ===")

        # =====================================================================
        # Step 1: Load and process truncated real data
        # =====================================================================
        print("[compare-truncated] Loading truncated real data...")

        if not os.path.exists(truncated_real_data_path):
            print(f"[compare-truncated] Warning: Truncated data file not found: {truncated_real_data_path}")
            print("[compare-truncated] Skipping truncated comparison.")
            return

        (
            real_events_times,
            real_events_pt,
            real_events_eta,
            real_events_phi,
            real_events_lengths,
            n_real_events,
            n_real_particles,
        ) = DistributionAnalyzer._load_real_events_for_comparison(truncated_real_data_path, max_particles)

        print(
            f"[compare-truncated] Truncated real data: {n_real_events} events, {n_real_particles} particles "
            f"({time.time() - start_time:.2f}s)"
        )

        if not truncated_generated_events:
            print("[compare-truncated] No truncated generated events to compare.")
            return

        # =====================================================================
        # Step 2: Process truncated generated data
        # =====================================================================
        step2_start = time.time()
        print("[compare-truncated] Processing truncated generated data...")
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
        ) = DistributionAnalyzer._load_generated_events_for_comparison(truncated_generated_events)

        print(
            f"[compare-truncated] Truncated generated data: {n_gen_events} events, {n_gen_particles} particles "
            f"({time.time() - step2_start:.2f}s)"
        )

        # =====================================================================
        # Step 3: Create comparison figure
        # =====================================================================
        print("[compare-truncated] Creating truncated comparison plots...")

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        epoch_info = os.path.basename(save_path).split('_')[-1].split('.')[0]

        max_errors = {}

        # Plot 1: Time Distribution
        max_errors['Time'] = DistributionAnalyzer._plot_histogram_with_errorbar(
            axes[0, 0], real_events_times, gen_events_times,
            bins=100, data_range=(0, 0.25),
            title="Time Distribution (Truncated)", xlabel=r"$t$",
            errorbar_interval=errorbar_interval
        )

        # Plot 2: Multiplicity (Event Length)
        max_errors['Multiplicity'] = DistributionAnalyzer._plot_histogram_with_errorbar(
            axes[0, 1], real_events_lengths, gen_events_lengths,
            bins=100, data_range=(0, 100),
            title="Multiplicity (Truncated)", xlabel=r"$N$",
            errorbar_interval=errorbar_interval, use_log_scale=True
        )

        # Plot 3: Pseudorapidity (Eta)
        max_errors['Eta'] = DistributionAnalyzer._plot_histogram_with_errorbar(
            axes[0, 2], real_events_eta, gen_events_eta,
            bins=100, data_range=(-10, 10),
            title="Pseudorapidity η (Truncated)", xlabel=r"$\eta$",
            errorbar_interval=errorbar_interval
        )

        # Plot 4: Transverse Momentum (pT)
        max_errors['pT'] = DistributionAnalyzer._plot_histogram_with_errorbar(
            axes[1, 0], real_events_pt, gen_events_pt,
            bins=100, data_range=(0, 1.0),
            title="Transverse Momentum pT (Truncated)", xlabel=r"$p_T$ [GeV]",
            errorbar_interval=errorbar_interval, use_log_scale=True
        )

        # Plot 5: Azimuthal Angle (Phi)
        max_errors['Phi'] = DistributionAnalyzer._plot_histogram_with_errorbar(
            axes[1, 1], real_events_phi, gen_events_phi,
            bins=100, data_range=(-np.pi, np.pi),
            title="Azimuthal Angle φ (Truncated)", xlabel=r"$\phi$ [rad]",
            errorbar_interval=errorbar_interval
        )

        # Plot 6: 2D Distribution (Time vs Eta)
        if len(gen_times_all) > 0:
            h = axes[1, 2].hist2d(
                gen_times_all, gen_eta_all, bins=100, cmap='viridis',
                range=[[0, 0.25], [-10, 10]]
            )
            plt.colorbar(h[3], ax=axes[1, 2])
        axes[1, 2].set_xlabel(r"$t$")
        axes[1, 2].set_ylabel(r"$\eta$")

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

        # Print summary
        print(f"\n{'='*70}")
        print(f"[compare-truncated] Truncated Comparison Summary (Epoch {epoch_info})")
        print(f"  Rapidity cutoff: |y| < {rapidity_cutoff}")
        print(f"  Truncated real events:      {n_real_events}")
        print(f"  Truncated generated events: {n_gen_events}")
        print(f"  Events truncated:           {num_truncated}")
        print(f"  Events discarded:           {num_discarded}")
        print(f"{'='*70}")
        print(f"  {'Feature':<12s} | {'Max SE':>14s}")
        print(f"  {'-'*12}-+-{'-'*14}")
        for name in ['Time', 'Multiplicity', 'Eta', 'pT', 'Phi']:
            print(f"  {name:<12s} | {max_errors[name]:>14.6e}")
        print(f"{'='*70}\n")

        total_time = time.time() - start_time
        print(f"[compare-truncated] Truncated comparison completed in {total_time:.2f}s")

    @staticmethod
    def plot_training_curves(
        train_losses: List[float], val_losses: List[float], save_dir: str
    ) -> None:
        """Plot training curves."""
        plt.figure(figsize=(10, 6))
        epochs = range(1, len(train_losses) + 1)

        plt.plot(epochs, train_losses, label='Training Loss', linewidth=2)
        plt.plot(epochs, val_losses, label='Validation Loss', linestyle='--', linewidth=2)

        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.xscale('log')
        plt.yscale('log')
        plt.title('Training Progress (v6.3)')
        plt.legend()
        plt.grid(True, which='both', linestyle='--', alpha=0.3)

        plt.savefig(os.path.join(save_dir, 'loss_curve.png'), dpi=150)
        plt.close()


# =============================================================================
# Section 8: Main Execution
# =============================================================================

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Nested Autoregressive Transformer (v6.3) for particle shower event generation."
    )
    # torchrun may pass --local-rank; we don't need it because we read LOCAL_RANK
    # from environment, but accepting it avoids "unknown arg" noise.
    parser.add_argument("--local_rank", "--local-rank", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--generate_only",
        "--generate-only",
        action="store_true",
        help="Skip training: load the latest best_model.pth and generate events + paper-quality comparison plot.",
    )
    parser.add_argument(
        "--checkpoint",
        "--model_path",
        "--model-path",
        type=str,
        default=None,
        help="Path to a checkpoint (.pth). If omitted, the newest best_model.pth is auto-detected.",
    )
    return parser


def _iter_files_with_depth(root: str, filename: str, max_depth: int) -> List[str]:
    """Return candidate file paths matching filename under root (depth-limited)."""
    matches: List[str] = []
    if not root or not os.path.isdir(root):
        return matches

    stack: List[Tuple[str, int]] = [(root, 0)]
    while stack:
        path, depth = stack.pop()
        try:
            with os.scandir(path) as it:
                for entry in it:
                    if entry.is_file(follow_symlinks=False) and entry.name == filename:
                        matches.append(entry.path)
                    elif entry.is_dir(follow_symlinks=False) and depth < max_depth:
                        stack.append((entry.path, depth + 1))
        except (PermissionError, FileNotFoundError):
            continue
    return matches


def _find_latest_best_model_path(
    primary_dir: str,
    filename: str = "best_model.pth",
    fallback_dir: Optional[str] = None,
    max_depth: int = 4,
) -> str:
    """
    Find the newest checkpoint by mtime.

    Search order:
      1) primary_dir (depth-limited)
      2) fallback_dir (depth-limited; defaults to cwd)
    """
    candidates: List[str] = []

    # Quick path: primary_dir/best_model.pth
    direct = os.path.join(primary_dir, filename) if primary_dir else ""
    if direct and os.path.isfile(direct):
        candidates.append(direct)

    # Depth-limited search.
    candidates.extend(_iter_files_with_depth(primary_dir, filename, max_depth=max_depth))

    if fallback_dir is None:
        fallback_dir = os.getcwd()
    if fallback_dir and os.path.isdir(fallback_dir):
        candidates.extend(_iter_files_with_depth(fallback_dir, filename, max_depth=max_depth))

    # De-duplicate while preserving candidates.
    seen = set()
    uniq: List[str] = []
    for p in candidates:
        if p not in seen:
            seen.add(p)
            uniq.append(p)

    if not uniq:
        raise FileNotFoundError(
            f"Could not find {filename}. Searched primary_dir={primary_dir!r} and fallback_dir={fallback_dir!r} (max_depth={max_depth})."
        )

    return max(uniq, key=lambda p: os.path.getmtime(p))


def _dataset_stats_from_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """
    Reconstruct the dataset_stats dict required by NestedAutoregressiveTransformer
    from a saved model state_dict (which includes registered buffers).
    """
    required = [
        "bin_centers",
        "bin_edges",
        "first_particles_array",
        "first_particle_mean",
        "first_particle_std",
        "first_particle_min",
        "first_particle_max",
    ]
    missing = [k for k in required if k not in state_dict]
    if missing:
        raise KeyError(f"Checkpoint state_dict is missing required buffers: {missing}")

    bin_centers = state_dict["bin_centers"].detach().cpu().numpy()
    bin_edges = state_dict["bin_edges"].detach().cpu().numpy()
    first_particles_array = state_dict["first_particles_array"].detach().cpu().numpy()

    fp_stats = {
        "mean": state_dict["first_particle_mean"].detach().cpu().numpy(),
        "std": state_dict["first_particle_std"].detach().cpu().numpy(),
        "min": state_dict["first_particle_min"].detach().cpu().numpy(),
        "max": state_dict["first_particle_max"].detach().cpu().numpy(),
    }

    # _register_stats_buffers expects per-feature lists for bin_edges/bin_centers.
    bin_centers_list = [bin_centers[i] for i in range(bin_centers.shape[0])]
    bin_edges_list = [bin_edges[i] for i in range(bin_edges.shape[0])]

    return {
        "bin_edges": bin_edges_list,
        "bin_centers": bin_centers_list,
        "first_particles_array": first_particles_array,
        "first_particle_stats": fp_stats,
    }


def main(args: Optional[argparse.Namespace] = None):
    """Main entrypoint: train (default) or generate-only (via CLI flag)."""
    # Initialize distributed training
    rank, world_size, device = setup_distributed()
    logger = DistributedLogger(__name__, rank)
    use_amp = CONFIG.use_amp and device.type == 'cuda'

    logger.info("=" * 70)
    logger.info("Nested Autoregressive Transformer v6.3 - Rapidity Cutoff Comparison")
    logger.info("=" * 70)
    logger.info(f"World size: {world_size} GPUs")
    logger.info(f"Device: {device}")
    logger.info(f"Mixed Precision: {use_amp}")
    logger.info(f"Global batch size: {CONFIG.batch_size}")
    logger.info(f"Ordinal sigma: {CONFIG.ordinal_loss_sigma}")
    logger.info(f"Regression weight: {CONFIG.regression_loss_weight}")
    logger.info(f"Num bins: {CONFIG.num_bins}")
    logger.info(f"Phi circular kernel size: {CONFIG.phi_circular_kernel_size}")
    logger.info(f"Phi ordinal sigma: {CONFIG.phi_ordinal_sigma}")
    logger.info(f"Rapidity cutoff: |y| < {CONFIG.rapidity_cutoff}")
    logger.info(f"Truncated data path: {CONFIG.truncated_data_path}")

    if args is None:
        parser = _build_arg_parser()
        args, unknown = parser.parse_known_args()
        if unknown and is_main_process(rank):
            logger.warning(f"Ignoring unknown CLI args: {unknown}")

    # Resolve common "works on my machine" path issues early and consistently on all ranks.
    if not os.path.exists(CONFIG.data_path):
        candidate = os.path.join(os.getcwd(), os.path.basename(CONFIG.data_path))
        if os.path.exists(candidate):
            logger.warning(f"Data path not found ({CONFIG.data_path}); falling back to {candidate}")
            CONFIG.data_path = candidate
        else:
            raise FileNotFoundError(f"Training data file not found: {CONFIG.data_path}")

    # ---------------------------------------------------------------------
    # Generate-only mode: load best_model.pth and generate + paper plot.
    # ---------------------------------------------------------------------
    if args.generate_only:
        # Find checkpoint path before touching output_dir (output_dir might be readable but not writable).
        ckpt_path = args.checkpoint
        if ckpt_path and os.path.isdir(ckpt_path):
            # User provided a directory; auto-pick the newest best_model.pth within it.
            ckpt_path = _find_latest_best_model_path(
                primary_dir=ckpt_path,
                filename="best_model.pth",
                fallback_dir=None,
                max_depth=6,
            )
        if ckpt_path is None:
            ckpt_path = _find_latest_best_model_path(
                primary_dir=CONFIG.output_dir,
                filename="best_model.pth",
                fallback_dir=os.getcwd(),
                max_depth=4,
            )

        if is_main_process(rank):
            logger.info(f"[generate-only] Loading checkpoint: {ckpt_path}")
        synchronize()

        checkpoint = torch.load(ckpt_path, map_location="cpu")
        state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
        dataset_stats = _dataset_stats_from_state_dict(state_dict)

        # Set random seeds
        torch.manual_seed(42 + rank)
        np.random.seed(42 + rank)

        logger.info("\n[generate-only] Initializing model...")
        model = NestedAutoregressiveTransformer(
            dataset_stats=dataset_stats,
            num_bins=CONFIG.num_bins,
            feature_dim=CONFIG.feature_dim,
            feature_embed_dim=CONFIG.feature_embed_dim,
            num_heads=CONFIG.num_heads,
            num_layers=CONFIG.num_layers,
            gru_hidden_size=CONFIG.gru_hidden_size,
            gru_num_layers=CONFIG.gru_num_layers,
            max_sequence_length=CONFIG.max_particles_per_event,
            dropout=CONFIG.dropout,
            ordinal_sigma=CONFIG.ordinal_loss_sigma,
            regression_weight=CONFIG.regression_loss_weight,
            stop_loss_weight=CONFIG.stop_loss_weight,
            phi_feature_index=CONFIG.phi_feature_index,
            phi_circular_kernel_size=CONFIG.phi_circular_kernel_size,
            phi_ordinal_sigma=CONFIG.phi_ordinal_sigma,
        )

        # Load weights.
        model.load_state_dict(state_dict, strict=True)
        model = model.to(device)

        # Generation.
        num_samples = int(CONFIG.num_samples)
        gen_batch_size = int(CONFIG.gen_batch_size)
        noise_scale = float(CONFIG.noise_scale)
        temperature = 1.0

        logger.info(f"\n[generate-only] Generating {num_samples} events (temperature={temperature}, noise_scale={noise_scale})...")
        generated, num_discarded = distributed_generate(
            model=model,
            num_samples=num_samples,
            batch_size=gen_batch_size,
            max_length=CONFIG.max_particles_per_event,
            rank=rank,
            world_size=world_size,
            device=device,
            temperature=temperature,
            noise_scale=noise_scale,
            logger=logger,
        )

        # Plot on rank 0 only.
        if is_main_process(rank):
            paper_plot_path = os.path.join(os.getcwd(), "comparison_paper.png")
            paper_trunc_plot_path = os.path.join(os.getcwd(), "comparison_paper_truncated.png")

            logger.info(f"[generate-only] Valid generated events: {len(generated)} (discarded: {num_discarded})")
            logger.info(f"[generate-only] Saving paper plot to: {paper_plot_path}")

            DistributionAnalyzer.compare_distributions_paper(
                real_data_path=CONFIG.data_path,
                generated_events=generated,
                save_path=paper_plot_path,
                max_particles=CONFIG.max_particles_per_event,
                title=None,
            )

            logger.info(
                f"[generate-only] Saving rapidity-truncated paper plot (|y| < {CONFIG.rapidity_cutoff}) to: "
                f"{paper_trunc_plot_path}"
            )
            DistributionAnalyzer.compare_distributions_paper_truncated(
                real_data_path=CONFIG.data_path,
                generated_events=generated,
                save_path=paper_trunc_plot_path,
                max_particles=CONFIG.max_particles_per_event,
                rapidity_cutoff=CONFIG.rapidity_cutoff,
                title=None,
            )

        cleanup_distributed()
        return

    # Create output directory
    if is_main_process(rank):
        try:
            os.makedirs(CONFIG.output_dir, exist_ok=True)
        except OSError as e:
            fallback = os.path.join(os.getcwd(), "nested_gpt_v6_3")
            logger.warning(f"Cannot create output_dir={CONFIG.output_dir} ({e}); falling back to {fallback}")
            CONFIG.output_dir = fallback
            os.makedirs(CONFIG.output_dir, exist_ok=True)
    synchronize()

    # Set random seeds
    torch.manual_seed(42 + rank)
    np.random.seed(42 + rank)

    # === 1. Data Loading ===
    logger.info("\n[Step 1/5] Loading and preprocessing data...")

    dataset = ParticleShowerDataset(
        data_path=CONFIG.data_path,
        max_particles=CONFIG.max_particles_per_event,
        num_bins=CONFIG.num_bins,
        logger=logger
    )

    if is_main_process(rank):
        DistributionAnalyzer.analyze_real_data(CONFIG.data_path, CONFIG.output_dir)

    # Train/validation split
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)

    # Create distributed samplers
    train_sampler = DistributedSampler(
        train_dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True
    )
    val_sampler = DistributedSampler(
        val_dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False
    )

    per_gpu_batch_size = CONFIG.batch_size // world_size

    train_loader = DataLoader(
        train_dataset, batch_size=per_gpu_batch_size, sampler=train_sampler,
        num_workers=4, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=per_gpu_batch_size, sampler=val_sampler,
        num_workers=4, pin_memory=True
    )

    logger.info(f"Train: {train_size} events, Val: {val_size} events")

    # === 2. Model Initialization ===
    logger.info("\n[Step 2/5] Initializing model...")

    model = NestedAutoregressiveTransformer(
        dataset_stats=dataset.dataset_stats,
        num_bins=CONFIG.num_bins,
        feature_dim=CONFIG.feature_dim,
        feature_embed_dim=CONFIG.feature_embed_dim,
        num_heads=CONFIG.num_heads,
        num_layers=CONFIG.num_layers,
        gru_hidden_size=CONFIG.gru_hidden_size,
        gru_num_layers=CONFIG.gru_num_layers,
        max_sequence_length=CONFIG.max_particles_per_event,
        dropout=CONFIG.dropout,
        # v6.0: Loss function parameters
        ordinal_sigma=CONFIG.ordinal_loss_sigma,
        regression_weight=CONFIG.regression_loss_weight,
        stop_loss_weight=CONFIG.stop_loss_weight,
        # v6.1: Circular output layer parameters for phi
        phi_feature_index=CONFIG.phi_feature_index,
        phi_circular_kernel_size=CONFIG.phi_circular_kernel_size,
        phi_ordinal_sigma=CONFIG.phi_ordinal_sigma
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {num_params:,}")

    # === 3. Trainer Setup ===
    logger.info("\n[Step 3/5] Setting up distributed trainer...")

    trainer = DistributedTrainer(
        model=model,
        rank=rank,
        world_size=world_size,
        device=device,
        learning_rate=CONFIG.lr,
        num_epochs=CONFIG.epochs,
        use_amp=use_amp,
        gradient_accumulation_steps=CONFIG.gradient_accumulation_steps,
        lr_warmup_ratio=CONFIG.lr_warmup_ratio,
        lr_min_ratio=CONFIG.lr_min_ratio
    )

    best_val_loss = float('inf')
    train_history = []
    val_history = []

    # === 4. Training Loop ===
    logger.info(f"\n[Step 4/5] Starting training for {CONFIG.epochs} epochs...")

    for epoch in range(CONFIG.epochs):
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Epoch {epoch + 1}/{CONFIG.epochs}")
        logger.info('=' * 60)

        # Train
        train_losses = trainer.train_epoch(train_loader, epoch)
        logger.info(f"Train - Total: {train_losses['total']:.4f}, "
                   f"Particle: {train_losses['particle']:.4f}, "
                   f"Reg: {train_losses['regression']:.4f}, "
                   f"Stop: {train_losses['stop']:.4f}, "
                   f"LR: {train_losses['lr']:.2e}")
        train_history.append(train_losses['total'])

        # Validate
        val_losses = trainer.evaluate(val_loader)
        logger.info(f"Val   - Total: {val_losses['total']:.4f}, "
                   f"Particle: {val_losses['particle']:.4f}, "
                   f"Reg: {val_losses['regression']:.4f}, "
                   f"Stop: {val_losses['stop']:.4f}")
        val_history.append(val_losses['total'])

        # Plot training curves
        if is_main_process(rank):
            DistributionAnalyzer.plot_training_curves(
                train_history, val_history, CONFIG.output_dir
            )

        # Save best model
        if val_losses['total'] < best_val_loss:
            best_val_loss = val_losses['total']
            trainer.save_checkpoint(
                os.path.join(CONFIG.output_dir, "best_model.pth"),
                epoch, best_val_loss
            )
            logger.info(f"Saved best model (val_loss={best_val_loss:.4f})")

        # Periodic generation and evaluation
        if (epoch + 1) % 1 == 0 or (epoch + 1) == CONFIG.epochs:
            logger.info("\n[Step 5/5] Distributed generation...")

            # Generate samples (events reaching max_length are discarded)
            generated, num_discarded = distributed_generate(
                model=model,
                num_samples=CONFIG.num_samples,
                batch_size=CONFIG.gen_batch_size,
                max_length=CONFIG.max_particles_per_event,
                rank=rank,
                world_size=world_size,
                device=device,
                noise_scale=CONFIG.noise_scale,
                logger=logger
            )

            # Analyze on rank 0
            if is_main_process(rank) and generated:
                lengths = [len(e) for e in generated]
                logger.info(f"Generated {len(generated)} valid events")
                logger.info(f"Discarded {num_discarded} events (reached max_length)")
                logger.info(f"Event lengths: {np.mean(lengths):.1f} +/- {np.std(lengths):.1f}")

                # === Original comparison (no rapidity cutoff) ===
                DistributionAnalyzer.compare_distributions(
                    CONFIG.data_path,
                    generated,
                    os.path.join(CONFIG.output_dir, f"comparison_epoch_{epoch + 1}.png"),
                    CONFIG.max_particles_per_event,
                    num_discarded=num_discarded
                )

                # === Truncated comparison (with rapidity cutoff) ===
                # Apply rapidity cutoff to the same valid events (both comparisons discard events > max_length)
                logger.info(f"\n[rapidity] Applying rapidity cutoff |y| < {CONFIG.rapidity_cutoff} to {len(generated)} valid events...")

                # Apply rapidity cutoff to generated events
                truncated_generated, num_rap_truncated, num_rap_discarded = truncate_events_by_rapidity(
                    generated,
                    rapidity_cutoff=CONFIG.rapidity_cutoff
                )

                if truncated_generated:
                    truncated_lengths = [len(e) for e in truncated_generated]
                    logger.info("[rapidity] After rapidity cutoff:")
                    logger.info(f"  - Input events: {len(generated)}")
                    logger.info(f"  - Output events: {len(truncated_generated)}")
                    logger.info(f"  - Events truncated by rapidity: {num_rap_truncated}")
                    logger.info(f"  - Events discarded (empty): {num_rap_discarded}")
                    logger.info(f"  - Truncated lengths: {np.mean(truncated_lengths):.1f} +/- {np.std(truncated_lengths):.1f}")

                    # Generate truncated comparison plot
                    DistributionAnalyzer.compare_distributions_truncated(
                        CONFIG.truncated_data_path,
                        truncated_generated,
                        os.path.join(CONFIG.output_dir, f"comparison_truncated_epoch_{epoch + 1}.png"),
                        CONFIG.max_particles_per_event,
                        num_truncated=num_rap_truncated,
                        num_discarded=num_rap_discarded,
                        rapidity_cutoff=CONFIG.rapidity_cutoff
                    )
                else:
                    logger.info("[rapidity] No events remained after rapidity cutoff, skipping truncated comparison.")

        # Synchronize at end of epoch
        synchronize()

    # Cleanup
    logger.info("\n" + "=" * 60)
    logger.info("Training completed successfully!")
    logger.info(f"Results saved to: {CONFIG.output_dir}")
    logger.info("=" * 60)

    cleanup_distributed()


if __name__ == "__main__":
    main()
