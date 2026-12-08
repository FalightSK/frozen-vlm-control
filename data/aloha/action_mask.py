"""Valid action-step masks for edge-padded ALOHA chunks."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path


def build_action_valid_masks(episode_ids, horizon: int) -> np.ndarray:
    """Return (N,H) booleans: true for same-episode rows, false for edge padding."""
    episode_ids = np.asarray(episode_ids)
    if episode_ids.ndim != 1 or not len(episode_ids) or horizon < 1:
        raise ValueError("episode_ids must be non-empty 1D data and horizon must be positive")
    starts = np.arange(len(episode_ids))[:, None]
    offsets = np.arange(horizon)[None, :]
    positions = starts + offsets
    in_range = positions < len(episode_ids)
    positions = np.minimum(positions, len(episode_ids) - 1)
    return in_range & (episode_ids[positions] == episode_ids[:, None])


def episode_ids_for_training_dataset(dataset, config, expected_rows: int) -> np.ndarray:
    """Use cache/online metadata first; read source parquet for legacy caches.

    Return the full source IDs when available so prefix caches can still mark
    action targets that cross the cache boundary as valid.
    """
    episode_ids = getattr(dataset, "episode_ids", None)
    if episode_ids is None:
        import pandas as pd

        root = Path(getattr(config, "dataset_root", "") or config.dataset_path)
        shards = sorted((root / "data/chunk-000").glob("file-*.parquet"))
        if not shards:
            raise FileNotFoundError(f"No ALOHA parquet shards under {root / 'data/chunk-000'}")
        frame = pd.concat([pd.read_parquet(path) for path in shards], ignore_index=True)
        frame = frame.sort_values("index").reset_index(drop=True)
        episode_ids = frame["episode_index"].to_numpy(dtype=np.int64)
    episode_ids = np.asarray(episode_ids, dtype=np.int64)
    if len(episode_ids) < expected_rows:
        raise ValueError(
            f"ALOHA episode metadata has {len(episode_ids)} rows; dataset needs {expected_rows}")
    return episode_ids


class AlohaActionMaskDataset(Dataset):
    """Add an action-validity mask without changing or rebuilding feature caches."""

    def __init__(self, dataset, action_valid_masks: np.ndarray) -> None:
        if len(dataset) != len(action_valid_masks):
            raise ValueError("Action mask rows must match the dataset length")
        self.dataset = dataset
        self.action_valid_masks = torch.from_numpy(
            np.asarray(action_valid_masks, dtype=np.bool_))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = dict(self.dataset[index])
        item["action_valid_mask"] = self.action_valid_masks[index]
        return item

    def __getattr__(self, name):
        # Preserve metadata access used by split/provenance checks.
        try:
            dataset = object.__getattribute__(self, "dataset")
        except AttributeError:
            raise AttributeError(name) from None
        return getattr(dataset, name)
