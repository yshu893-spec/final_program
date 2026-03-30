from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set
import random

import pandas as pd
import torch


@dataclass
class DatasetBundle:
    n_users: int
    n_items: int
    user_train: Dict[int, Set[int]]
    user_test: Dict[int, int]
    item_features: torch.Tensor
    user_id_map: Dict[int, int]
    item_id_map: Dict[int, int]


def load_movielens_100k(data_root: str | Path) -> DatasetBundle:
    data_root = Path(data_root)
    rating_path = data_root / "u.data"
    item_path = data_root / "u.item"

    ratings = pd.read_csv(
        rating_path,
        sep="\t",
        header=None,
        names=["user_id", "item_id", "rating", "timestamp"],
    )
    ratings = ratings.sort_values("timestamp").reset_index(drop=True)

    user_ids = sorted(ratings["user_id"].unique().tolist())
    item_ids = sorted(ratings["item_id"].unique().tolist())
    user_id_map = {raw_id: idx for idx, raw_id in enumerate(user_ids)}
    item_id_map = {raw_id: idx for idx, raw_id in enumerate(item_ids)}

    ratings["user_idx"] = ratings["user_id"].map(user_id_map)
    ratings["item_idx"] = ratings["item_id"].map(item_id_map)

    user_train: Dict[int, Set[int]] = {}
    user_test: Dict[int, int] = {}
    for user_idx, frame in ratings.groupby("user_idx", sort=False):
        items = frame["item_idx"].tolist()
        if len(items) < 2:
            continue
        user_test[user_idx] = items[-1]
        user_train[user_idx] = set(items[:-1])

    item_features = _load_item_genres(item_path, item_id_map, len(item_ids))
    return DatasetBundle(
        n_users=len(user_train),
        n_items=len(item_ids),
        user_train=user_train,
        user_test=user_test,
        item_features=item_features,
        user_id_map=user_id_map,
        item_id_map=item_id_map,
    )


def _load_item_genres(item_path: Path, item_id_map: Dict[int, int], n_items: int) -> torch.Tensor:
    genre_start_col = 5
    item_df = pd.read_csv(
        item_path,
        sep="|",
        header=None,
        encoding="latin-1",
    )
    genre_values = torch.zeros((n_items, item_df.shape[1] - genre_start_col), dtype=torch.float32)
    for row in item_df.itertuples(index=False):
        raw_item_id = int(row[0])
        if raw_item_id not in item_id_map:
            continue
        mapped_idx = item_id_map[raw_item_id]
        genre_slice = list(row[genre_start_col:])
        genre_values[mapped_idx] = torch.tensor(genre_slice, dtype=torch.float32)
    return genre_values


def sample_negatives(
    user_seen: Set[int],
    n_items: int,
    sample_size: int,
    rng: random.Random,
    extra_blocked: Set[int] | None = None,
) -> List[int]:
    blocked = set(user_seen)
    if extra_blocked is not None:
        blocked.update(extra_blocked)

    negatives: List[int] = []
    negative_set = set()
    while len(negatives) < sample_size:
        candidate = rng.randrange(n_items)
        if candidate in blocked or candidate in negative_set:
            continue
        negative_set.add(candidate)
        negatives.append(candidate)
    return negatives
