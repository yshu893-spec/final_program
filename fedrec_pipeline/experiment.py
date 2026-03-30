from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List
import json
import math
import random

import matplotlib.pyplot as plt
import torch

from .data_utils import DatasetBundle, load_movielens_100k, sample_negatives
from .models import (
    aggregate_colr_updates,
    aggregate_dense_item_weights,
    estimate_round_communication,
    initialize_projection_matrix,
    train_local_baseline,
    train_local_colr,
)


@dataclass
class ExperimentConfig:
    data_root: str = "data/ml-100k"
    embedding_dim: int = 32
    rank: int = 8
    rounds: int = 10
    clients_per_round: int = 50
    local_epochs: int = 2
    lr: float = 0.01
    top_k: int = 10
    num_eval_negatives: int = 99
    seed: int = 2026
    output_dir: str = "outputs"
    methods: List[str] | None = None


def run_multiple_experiments(config: ExperimentConfig) -> Dict[str, Dict]:
    methods = config.methods or ["baseline", "colr", "colr_genre"]
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_movielens_100k(config.data_root)
    results: Dict[str, Dict] = {}
    for method in methods:
        results[method] = run_experiment(config, dataset, method)

    summary_path = output_dir / "comparison_summary.json"
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    _plot_results(results, output_dir / "comparison_curves.png")
    return results


def run_experiment(
    config: ExperimentConfig,
    dataset: DatasetBundle | None = None,
    method: str = "baseline",
) -> Dict:
    dataset = dataset or load_movielens_100k(config.data_root)
    rng = random.Random(config.seed)
    torch.manual_seed(config.seed)

    n_users = max(dataset.user_train.keys()) + 1
    user_vectors = torch.randn(n_users, config.embedding_dim) * 0.01
    global_item_weights = torch.randn(dataset.n_items, config.embedding_dim) * 0.01
    round_logs: List[Dict] = []

    result_dir = Path(config.output_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    for round_idx in range(config.rounds):
        selected_users = rng.sample(list(dataset.user_train.keys()), config.clients_per_round)
        avg_losses: List[float] = []
        client_masks: List[torch.Tensor] = []

        if method == "baseline":
            client_item_weights: List[torch.Tensor] = []
            for user_id in selected_users:
                local_items, local_user_vec, interaction_mask, avg_loss = train_local_baseline(
                    global_item_weights=global_item_weights,
                    user_vector=user_vectors[user_id],
                    train_items=sorted(dataset.user_train[user_id]),
                    n_items=dataset.n_items,
                    lr=config.lr,
                    epochs=config.local_epochs,
                    seed=config.seed + round_idx * 1000 + user_id,
                )
                user_vectors[user_id] = local_user_vec
                client_item_weights.append(local_items)
                client_masks.append(interaction_mask)
                avg_losses.append(avg_loss)
            global_item_weights = aggregate_dense_item_weights(global_item_weights, client_item_weights, client_masks)
        else:
            init_strategy = "orthogonal" if method == "colr" else "genre_svd"
            b_matrix = initialize_projection_matrix(
                strategy=init_strategy,
                rank=config.rank,
                embedding_dim=config.embedding_dim,
                item_features=dataset.item_features,
                seed=config.seed + round_idx,
            )
            client_a_matrices: List[torch.Tensor] = []
            for user_id in selected_users:
                local_a, local_user_vec, interaction_mask, avg_loss = train_local_colr(
                    global_item_weights=global_item_weights,
                    user_vector=user_vectors[user_id],
                    b_matrix=b_matrix,
                    train_items=sorted(dataset.user_train[user_id]),
                    n_items=dataset.n_items,
                    lr=config.lr,
                    epochs=config.local_epochs,
                    seed=config.seed + round_idx * 1000 + user_id,
                )
                user_vectors[user_id] = local_user_vec
                client_a_matrices.append(local_a)
                client_masks.append(interaction_mask)
                avg_losses.append(avg_loss)
            global_item_weights = aggregate_colr_updates(global_item_weights, client_a_matrices, client_masks, b_matrix)

        hr_score, ndcg_score = evaluate(
            user_vectors=user_vectors,
            item_weights=global_item_weights,
            user_train=dataset.user_train,
            user_test=dataset.user_test,
            n_items=dataset.n_items,
            top_k=config.top_k,
            num_eval_negatives=config.num_eval_negatives,
            seed=config.seed + round_idx,
        )
        comm = estimate_round_communication(
            method=method,
            n_items=dataset.n_items,
            embedding_dim=config.embedding_dim,
            rank=config.rank,
            clients_per_round=config.clients_per_round,
        )
        round_logs.append(
            {
                "round": round_idx + 1,
                "loss": float(sum(avg_losses) / max(len(avg_losses), 1)),
                "hr": hr_score,
                "ndcg": ndcg_score,
                "downlink_mb": _bytes_to_mb(comm.downlink_bytes),
                "uplink_mb": _bytes_to_mb(comm.uplink_bytes),
                "total_mb": _bytes_to_mb(comm.total_bytes),
            }
        )

    final_result = {
        "method": method,
        "config": asdict(config),
        "final_hr": round_logs[-1]["hr"],
        "final_ndcg": round_logs[-1]["ndcg"],
        "total_downlink_mb": float(sum(log["downlink_mb"] for log in round_logs)),
        "total_uplink_mb": float(sum(log["uplink_mb"] for log in round_logs)),
        "total_communication_mb": float(sum(log["total_mb"] for log in round_logs)),
        "sample_recommendations_user_0": recommend_top_k(
            user_id=0,
            user_vectors=user_vectors,
            item_weights=global_item_weights,
            user_train=dataset.user_train,
            top_k=config.top_k,
        ),
        "round_logs": round_logs,
    }
    output_path = result_dir / ("%s_results.json" % method)
    output_path.write_text(json.dumps(final_result, indent=2, ensure_ascii=False), encoding="utf-8")
    return final_result


def recommend_top_k(
    user_id: int,
    user_vectors: torch.Tensor,
    item_weights: torch.Tensor,
    user_train: Dict[int, set],
    top_k: int,
) -> List[int]:
    user_vector = user_vectors[user_id]
    scores = item_weights @ user_vector
    seen_items = user_train[user_id]
    scores[list(seen_items)] = -1e9
    _, top_indices = torch.topk(scores, top_k)
    return top_indices.tolist()


def evaluate(
    user_vectors: torch.Tensor,
    item_weights: torch.Tensor,
    user_train: Dict[int, set],
    user_test: Dict[int, int],
    n_items: int,
    top_k: int,
    num_eval_negatives: int,
    seed: int,
) -> tuple[float, float]:
    hits = 0.0
    ndcg_total = 0.0

    for user_id, test_item in user_test.items():
        rng = random.Random(seed + user_id)
        negatives = sample_negatives(
            user_seen=user_train[user_id],
            n_items=n_items,
            sample_size=num_eval_negatives,
            rng=rng,
            extra_blocked={test_item},
        )
        candidates = negatives + [test_item]
        candidate_tensor = torch.tensor(candidates, dtype=torch.long)
        scores = item_weights[candidate_tensor] @ user_vectors[user_id]
        _, top_indices = torch.topk(scores, top_k)
        ranked_items = [candidates[idx] for idx in top_indices.tolist()]

        if test_item in ranked_items:
            hits += 1.0
            rank_index = ranked_items.index(test_item) + 1
            ndcg_total += 1.0 / math.log2(rank_index + 1.0)

    total_users = max(len(user_test), 1)
    return hits / total_users, ndcg_total / total_users


def _plot_results(results: Dict[str, Dict], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    titles = [("hr", "HR@10"), ("ndcg", "NDCG@10"), ("total_mb", "Per-round Communication (MB)")]

    for method, result in results.items():
        rounds = [entry["round"] for entry in result["round_logs"]]
        axes[0].plot(rounds, [entry["hr"] for entry in result["round_logs"]], marker="o", label=method)
        axes[1].plot(rounds, [entry["ndcg"] for entry in result["round_logs"]], marker="o", label=method)
        axes[2].plot(rounds, [entry["total_mb"] for entry in result["round_logs"]], marker="o", label=method)

    for axis, (_, title) in zip(axes, titles):
        axis.set_title(title)
        axis.set_xlabel("Round")
        axis.grid(True, linestyle="--", alpha=0.3)
        axis.legend()

    axes[0].set_ylabel("Score")
    axes[1].set_ylabel("Score")
    axes[2].set_ylabel("MB")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _bytes_to_mb(value: int) -> float:
    return round(value / (1024 * 1024), 4)
