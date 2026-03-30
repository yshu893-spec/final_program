from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim


def bpr_loss(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> torch.Tensor:
    return -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-8).mean()


class LocalBaselineModel(nn.Module):
    def __init__(self, item_weights: torch.Tensor, user_vector: torch.Tensor):
        super().__init__()
        self.item_emb = nn.Embedding.from_pretrained(item_weights.clone(), freeze=False)
        self.user_vec = nn.Parameter(user_vector.clone())

    def score(self, items: torch.Tensor) -> torch.Tensor:
        item_vecs = self.item_emb(items)
        return (item_vecs * self.user_vec.unsqueeze(0)).sum(dim=1)


class LocalCoLRModel(nn.Module):
    def __init__(self, base_item_weights: torch.Tensor, user_vector: torch.Tensor, b_matrix: torch.Tensor):
        super().__init__()
        self.rank = b_matrix.shape[0]
        self.embedding_dim = b_matrix.shape[1]
        self.register_buffer("base_item_weights", base_item_weights.clone())
        self.register_buffer("b_matrix", b_matrix.clone())
        self.low_rank_a = nn.Embedding(base_item_weights.shape[0], self.rank)
        nn.init.zeros_(self.low_rank_a.weight)
        self.user_vec = nn.Parameter(user_vector.clone())
        grad_scale = math.sqrt(self.rank / self.embedding_dim)
        self.low_rank_a.weight.register_hook(lambda grad: grad * grad_scale)

    def score(self, items: torch.Tensor) -> torch.Tensor:
        base = self.base_item_weights[items]
        delta = self.low_rank_a(items) @ self.b_matrix
        item_vecs = base + delta
        return (item_vecs * self.user_vec.unsqueeze(0)).sum(dim=1)


def train_local_baseline(
    global_item_weights: torch.Tensor,
    user_vector: torch.Tensor,
    train_items: List[int],
    n_items: int,
    lr: float,
    epochs: int,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    model = LocalBaselineModel(global_item_weights, user_vector)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    rng = random.Random(seed)
    train_set = set(train_items)
    losses: List[float] = []

    touched_items = set(train_items)
    for epoch in range(epochs):
        neg_items = _sample_training_negatives(train_set, n_items, len(train_items), rng)
        touched_items.update(neg_items)
        pos_tensor = torch.tensor(train_items, dtype=torch.long)
        neg_tensor = torch.tensor(neg_items, dtype=torch.long)
        pos_scores = model.score(pos_tensor)
        neg_scores = model.score(neg_tensor)
        loss = bpr_loss(pos_scores, neg_scores)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    interaction_mask = torch.zeros(n_items, dtype=torch.float32)
    interaction_mask[list(touched_items)] = 1.0
    return (
        model.item_emb.weight.detach().clone(),
        model.user_vec.detach().clone(),
        interaction_mask,
        float(sum(losses) / max(len(losses), 1)),
    )


def train_local_colr(
    global_item_weights: torch.Tensor,
    user_vector: torch.Tensor,
    b_matrix: torch.Tensor,
    train_items: List[int],
    n_items: int,
    lr: float,
    epochs: int,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    model = LocalCoLRModel(global_item_weights, user_vector, b_matrix)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    rng = random.Random(seed)
    train_set = set(train_items)
    losses: List[float] = []

    touched_items = set(train_items)
    for epoch in range(epochs):
        neg_items = _sample_training_negatives(train_set, n_items, len(train_items), rng)
        touched_items.update(neg_items)
        pos_tensor = torch.tensor(train_items, dtype=torch.long)
        neg_tensor = torch.tensor(neg_items, dtype=torch.long)
        pos_scores = model.score(pos_tensor)
        neg_scores = model.score(neg_tensor)
        loss = bpr_loss(pos_scores, neg_scores)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    interaction_mask = torch.zeros(n_items, dtype=torch.float32)
    interaction_mask[list(touched_items)] = 1.0
    return (
        model.low_rank_a.weight.detach().clone(),
        model.user_vec.detach().clone(),
        interaction_mask,
        float(sum(losses) / max(len(losses), 1)),
    )


def aggregate_dense_item_weights(
    global_item_weights: torch.Tensor,
    client_item_weights: List[torch.Tensor],
    client_masks: List[torch.Tensor],
) -> torch.Tensor:
    new_global = global_item_weights.clone()
    stacked_masks = torch.stack(client_masks, dim=0)
    counts = stacked_masks.sum(dim=0)
    visited = counts > 0
    if visited.any():
        stacked_weights = torch.stack(client_item_weights, dim=0)
        weighted_sum = (stacked_weights * stacked_masks.unsqueeze(-1)).sum(dim=0)
        new_global[visited] = weighted_sum[visited] / counts[visited].unsqueeze(-1)
    return new_global


def aggregate_colr_updates(
    global_item_weights: torch.Tensor,
    client_a_matrices: List[torch.Tensor],
    client_masks: List[torch.Tensor],
    b_matrix: torch.Tensor,
) -> torch.Tensor:
    stacked_masks = torch.stack(client_masks, dim=0)
    counts = stacked_masks.sum(dim=0)
    visited = counts > 0
    if not visited.any():
        return global_item_weights.clone()

    stacked_a = torch.stack(client_a_matrices, dim=0)
    weighted_sum = (stacked_a * stacked_masks.unsqueeze(-1)).sum(dim=0)
    avg_a = torch.zeros_like(weighted_sum)
    avg_a[visited] = weighted_sum[visited] / counts[visited].unsqueeze(-1)
    delta_item_weights = avg_a @ b_matrix
    return global_item_weights + delta_item_weights


def initialize_projection_matrix(
    strategy: str,
    rank: int,
    embedding_dim: int,
    item_features: torch.Tensor | None,
    seed: int,
) -> torch.Tensor:
    if rank > embedding_dim:
        raise ValueError("rank cannot be larger than embedding_dim")

    generator = torch.Generator().manual_seed(seed)
    if strategy == "orthogonal":
        noise = torch.randn(rank, embedding_dim, generator=generator)
        u_mat, _, vh_mat = torch.linalg.svd(noise, full_matrices=False)
        return (u_mat @ vh_mat) * math.sqrt(embedding_dim / rank)

    if strategy == "random":
        return torch.randn(rank, embedding_dim, generator=generator) * math.sqrt(1.0 / rank)

    if strategy == "genre_svd":
        if item_features is None or item_features.numel() == 0:
            raise ValueError("genre_svd strategy requires item side features")
        if item_features.sum() == 0:
            noise = torch.randn(rank, embedding_dim, generator=generator)
            u_mat, _, vh_mat = torch.linalg.svd(noise, full_matrices=False)
            return (u_mat @ vh_mat) * math.sqrt(embedding_dim / rank)

        feature_dim = item_features.shape[1]
        random_projection = torch.randn(feature_dim, embedding_dim, generator=generator)
        projected = item_features @ random_projection
        centered = projected - projected.mean(dim=0, keepdim=True)
        _, _, vh_mat = torch.linalg.svd(centered, full_matrices=False)
        return vh_mat[:rank] * math.sqrt(embedding_dim / rank)

    raise ValueError("unknown projection init strategy: %s" % strategy)


def _sample_training_negatives(
    user_seen: set,
    n_items: int,
    sample_size: int,
    rng: random.Random,
) -> List[int]:
    negatives: List[int] = []
    while len(negatives) < sample_size:
        candidate = rng.randrange(n_items)
        if candidate in user_seen:
            continue
        negatives.append(candidate)
    return negatives


@dataclass
class CommunicationStats:
    downlink_bytes: int
    uplink_bytes: int

    @property
    def total_bytes(self) -> int:
        return self.downlink_bytes + self.uplink_bytes


def estimate_round_communication(
    method: str,
    n_items: int,
    embedding_dim: int,
    rank: int,
    clients_per_round: int,
) -> CommunicationStats:
    float_bytes = 4
    mask_bytes = n_items * 4

    if method == "baseline":
        dense_matrix_bytes = n_items * embedding_dim * float_bytes
        return CommunicationStats(
            downlink_bytes=clients_per_round * dense_matrix_bytes,
            uplink_bytes=clients_per_round * (dense_matrix_bytes + mask_bytes),
        )

    if method in {"colr", "colr_genre"}:
        a_matrix_bytes = n_items * rank * float_bytes
        b_matrix_bytes = rank * embedding_dim * float_bytes
        return CommunicationStats(
            downlink_bytes=clients_per_round * b_matrix_bytes,
            uplink_bytes=clients_per_round * (a_matrix_bytes + mask_bytes),
        )

    raise ValueError("unknown method: %s" % method)
