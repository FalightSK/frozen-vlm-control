# Released ACT checkpoint reproduction

See the [results and interpretation](../../../../docs/analysis/ALOHA.md#released-lerobot-act-reference). This evaluation used released weights. The project did not retrain ACT.

1. Check out [LeRobot commit 3c0a209](https://github.com/huggingface/lerobot/tree/3c0a209f9fac4d2a57617e686a7f2a2309144ba2) in a separate environment. See [the run manifest](run_manifest.json) for the simulator pins, GPU, PyTorch versions, and parser deviation.
2. Fetch the [LeRobot checkpoint](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human/tree/ba73b2766f1371cdc133ca4efb97eb090d744625) and [converted original checkpoint](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human/tree/57b06c959f625b9098b4a70f3d937ea47d594568) separately. Their bundled `eval_info.json` files are the published references.
3. In separate runtime directories, use the matching [LeRobot config](lerobot_runtime_config.json) or [original ACT config](original_runtime_config.json) as `config.json`. For LeRobot, copy the original weights. For original ACT, load the weights with `safetensors.torch.load_file`, rename `model.encoder_robot_and_latent_pos_embed.weight` to `model.encoder_1d_feature_pos_embed.weight`, and save the derived file as `model.safetensors`. Preserve tensor values.
4. From the pinned LeRobot checkout, run the following command for each runtime checkpoint. Set `policy_dir` to the runtime checkpoint directory and `output_dir` to a fresh output directory for each run.

```bash
python lerobot/scripts/eval.py --policy.path="$policy_dir" \
  --output_dir="$output_dir" --env.type=aloha --env.task=AlohaTransferCube-v0 \
  --eval.n_episodes=500 --eval.batch_size=50 --device=cuda --use_amp=false --seed=1000
```

[Per-seed comparison](comparison_500_per_seed.csv) · [Aggregate comparison](comparison_500.json) · [Parser check](first50_repeatability.json) · [LeRobot conversion hashes](checkpoint_compatibility_manifest.json) · [Original ACT conversion hashes](original_checkpoint_compatibility_manifest.json)
