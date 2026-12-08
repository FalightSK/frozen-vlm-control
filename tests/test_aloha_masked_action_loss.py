"""Focused checks for opt-in valid-action flow loss and trainer wiring."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from configs.base_config import BaseVLAConfig
from data.aloha.action_mask import (
    AlohaActionMaskDataset, build_action_valid_masks)
from models.flow_matching import DiTFlowDecoder, _valid_element_mse
from scripts import train as trainer


class _TinyCache(Dataset):
    def __init__(self):
        self.episode_ids = np.array([0, 0, 1, 1], dtype=np.int64)
        self.rows = [
            {"embedding": torch.tensor([float(i), 1.0]),
             "state": torch.tensor([0.2]),
             "actions": torch.tensor([[0.1], [0.2]])}
            for i in range(4)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class _TinyTrainHead(nn.Module):
    def __init__(self, _cfg):
        super().__init__()
        self.adapter = nn.Linear(2, 2)
        self.decoder = nn.Linear(3, 2)

    def forward(self, embedding, state, actions, _img_mask=None, action_valid_mask=None):
        prediction = self.decoder(torch.cat((self.adapter(embedding), state), dim=-1))
        prediction = prediction.reshape_as(actions)
        squared_error = (prediction - actions).square()
        if action_valid_mask is None:
            return squared_error.mean()
        return squared_error.masked_select(action_valid_mask.unsqueeze(-1)).mean()

    def sample(self, embedding, state, num_steps=1, img_mask=None):
        return self.decoder(torch.cat((self.adapter(embedding), state), dim=-1))


class AlohaMaskedActionLossTests(unittest.TestCase):
    def test_episode_edge_masks_only_repeated_padding(self):
        ids = np.array([4, 4, 7, 7, 7], dtype=np.int64)
        actual = build_action_valid_masks(ids, 4)
        expected = np.array([
            [1, 1, 0, 0],
            [1, 0, 0, 0],
            [1, 1, 1, 0],
            [1, 1, 0, 0],
            [1, 0, 0, 0],
        ], dtype=bool)
        np.testing.assert_array_equal(actual, expected)

    def test_prefix_cache_keeps_cross_boundary_targets_valid(self):
        full_ids = np.array([0, 0, 0, 0], dtype=np.int64)
        prefix_masks = build_action_valid_masks(full_ids, 3)[:2]
        np.testing.assert_array_equal(prefix_masks, [[True, True, True], [True, True, True]])

    def test_online_collate_carries_optional_masks(self):
        from scripts.online_encoder import raw_collate

        row = {"image": object(), "state": torch.zeros(1),
               "actions": torch.zeros(2, 1), "task_text": "task", "idx": 0,
               "action_valid_mask": torch.tensor([True, False])}
        batch = raw_collate([row])
        self.assertTrue(torch.equal(batch["action_valid_mask"], torch.tensor([[True, False]])))
        row.pop("action_valid_mask")
        self.assertNotIn("action_valid_mask", raw_collate([row]))

    def test_masked_mse_averages_valid_elements_and_zeroes_pad_gradients(self):
        prediction = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        target = torch.zeros_like(prediction)
        valid = torch.tensor([[True, False], [True, True]])
        loss = _valid_element_mse(prediction, target, valid)
        self.assertAlmostEqual(loss.item(), (1.0 + 9.0 + 16.0) / 3.0, places=6)
        loss.backward()
        self.assertEqual(prediction.grad[0, 1].item(), 0.0)

    def test_all_valid_mask_matches_default_loss_gradients_and_rng(self):
        torch.manual_seed(91)
        decoder = DiTFlowDecoder(action_dim=2, action_horizon=3, cond_dim=4,
                                 hidden_dim=8, num_layers=1, n_heads=2,
                                 cross_attn_dim=8, dropout=0.0)
        actions = torch.randn(2, 3, 2)
        cond = torch.randn(2, 4)
        vlm_tokens = torch.randn(2, 2, 8)

        def run(masked):
            decoder.zero_grad(set_to_none=True)
            torch.manual_seed(717)
            if masked:
                loss = decoder.compute_masked_loss(
                    actions, cond, torch.ones(2, 3, dtype=torch.bool), vlm_tokens)
            else:
                loss = decoder.compute_loss(actions, cond, vlm_tokens)
            loss.backward()
            grads = [p.grad.detach().clone() for p in decoder.parameters()]
            next_random = torch.rand(())
            return loss.detach(), grads, next_random

        baseline = run(False)
        all_valid = run(True)
        self.assertTrue(torch.equal(baseline[0], all_valid[0]))
        self.assertTrue(torch.equal(baseline[2], all_valid[2]))
        for left, right in zip(baseline[1], all_valid[1]):
            self.assertTrue(torch.equal(left, right))

    def test_trainer_one_update_uses_cached_episode_metadata_and_mask(self):
        cfg = BaseVLAConfig(batch_size=2, num_epochs=1, min_epochs=1,
                            warmup_steps=0, early_stop_patience=30,
                            learning_rate=0.01, save_every=1, device="cpu",
                            action_horizon=2, action_dim=1, state_dim=1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache.pt"
            cache.touch()
            output = root / "run"
            with patch.object(trainer, "get_config", side_effect=lambda *_: deepcopy(cfg)), \
                 patch.object(trainer, "_get_embedding_dataset", return_value=_TinyCache()), \
                 patch.object(trainer, "VLATrainModel", _TinyTrainHead):
                trainer.main([
                    "--dataset", "aloha", "--exp", "exp05", "--seed", "3",
                    "--cache", str(cache), "--output-dir", str(output), "--workers", "0",
                    "--mask-padded-action-loss", "--steps-per-epoch", "1", "--max-steps", "1",
                    "--warmup-steps", "0", "--lr-decay-steps", "2",
                ])
            checkpoint = torch.load(output / "checkpoints/last.pt",
                                    map_location="cpu", weights_only=False)
            self.assertEqual(checkpoint["global_step"], 1)
            self.assertTrue(checkpoint["cfg"].mask_padded_action_loss)
            self.assertEqual(checkpoint["lr_schedule_steps"], 2)
            history = [json.loads(line) for line in
                       (output / "history.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertTrue(np.isfinite(history[-1]["train_loss"]))


if __name__ == "__main__":
    unittest.main()
