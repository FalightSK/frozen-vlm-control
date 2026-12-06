"""Capture native ALOHA action-head predictions and intermediate activations."""

def inspect_action_head_query(head, cfg, tokens, image_mask, valid_mask, state,
                              noise_seed: int, noise_draw_index: int, device: str,
                              explicit_x0=None, sample_with_x0=None):
    """Capture one native 16-action head query and its intermediate activations."""
    import numpy as np
    import torch
    from experiment_protocol import seed_everything

    x = tokens.unsqueeze(0).to(device)
    if explicit_x0 is None:
        x = x.float()
    image = image_mask.unsqueeze(0).to(device).bool()
    valid = valid_mask.unsqueeze(0).to(device).bool()
    groups = {"image": image, "nonimage_valid": valid & ~image, "padding": ~valid}
    image_cpu, valid_cpu = image[0].cpu(), valid[0].cpu()
    cache = {"cross": {}, "readout_attention": None, "blocks": {}}
    hooks = []

    def save_output(key):
        def hook(_module, _inputs, output):
            value = output[0] if isinstance(output, tuple) else output
            cache[key] = value.detach().float().cpu()
        return hook

    hooks.extend((
        head.adapter.lora.register_forward_hook(save_output("lora")),
        head.adapter.spatial.register_forward_hook(save_output("spatial")),
        head.adapter.readout.register_forward_hook(save_output("context")),
        head.decoder.cond_proj.register_forward_pre_hook(
            lambda _module, inputs: cache.__setitem__("condition", inputs[0].detach().float().cpu())),
        head.adapter.readout.attn.register_forward_hook(
            lambda _module, _inputs, output: cache.__setitem__(
                "readout_attention", output[1].detach().float().cpu()
                if isinstance(output, tuple) and output[1] is not None else None)),
    ))
    for block_index, block in enumerate(head.decoder.blocks):
        hooks.append(block.register_forward_hook(
            lambda _module, _inputs, output, i=block_index:
            cache["blocks"].setdefault(i, []).append(output.detach().float().cpu().numpy())))
        if not getattr(block, "has_cross", False):
            continue

        def capture_cross(_module, inputs, output, i=block_index):
            weights = output[1] if isinstance(output, tuple) and len(output) > 1 else None
            cache["cross"].setdefault(i, []).append({
                "query_rms": float(inputs[0].detach().float().square().mean().sqrt().cpu()),
                "key_rms": float(inputs[1].detach().float().square().mean().sqrt().cpu()),
                "output_rms": float(output[0].detach().float().square().mean().sqrt().cpu()),
                "weights": weights.detach().float().cpu() if weights is not None else None,
            })
        hooks.append(block.cross_attn.register_forward_hook(capture_cross))

    try:
        normalized_state = (np.asarray(state, dtype=np.float32) - np.asarray(cfg.state_mean, dtype=np.float32)) / (
            np.asarray(cfg.state_std, dtype=np.float32) + 1e-8)
        state_tensor = torch.from_numpy(normalized_state).unsqueeze(0).to(device)
        with torch.no_grad():
            if explicit_x0 is None:
                seed_everything(int(noise_seed))
                noise_shape = (1, int(cfg.action_horizon), int(cfg.action_dim))
                for _ in range(int(noise_draw_index)):
                    torch.randn(noise_shape, device=device, dtype=x.dtype)
                raw_chunk = head.sample(x, state_tensor, num_steps=cfg.num_flow_steps, img_mask=image)
            else:
                if sample_with_x0 is None:
                    raise ValueError("An explicit saved x0 requires the native sample_with_x0 helper")
                x0 = torch.as_tensor(explicit_x0, dtype=torch.float32, device=device).reshape(
                    1, int(cfg.action_horizon), int(cfg.action_dim))
                sampled, randn_calls = sample_with_x0(head, x, state_tensor, image,
                                                     int(cfg.num_flow_steps), x0)
                if randn_calls != 1:
                    raise RuntimeError(f"Native sampler consumed explicit x0 {randn_calls} times")
                raw_chunk = sampled[0]
    finally:
        for hook in hooks:
            hook.remove()

    raw_chunk = raw_chunk.reshape(cfg.action_horizon, cfg.action_dim).detach().float().cpu().numpy()
    action_targets = raw_chunk * np.asarray(cfg.action_std, dtype=np.float32) + np.asarray(cfg.action_mean, dtype=np.float32)
    feature_metrics = {}
    for name, tensor in (("vlm", tokens.unsqueeze(0)), ("lora", cache["lora"]), ("spatial", cache["spatial"])):
        row = tensor[0].detach().float()
        for group, mask in groups.items():
            mask = mask[0].bool().cpu()
            feature_metrics[f"{name}_{group}_rms"] = float(row[mask].square().mean().sqrt()) if bool(mask.any()) else float("nan")
    context = cache["context"].reshape(-1).numpy()
    condition = cache["condition"].reshape(-1).numpy()
    feature_metrics["context_l2"] = float(np.linalg.norm(context))
    feature_metrics["condition_l2"] = float(np.linalg.norm(condition))
    feature_metrics["context_rms"] = float(np.sqrt(np.mean(context.astype(np.float64) ** 2)))
    feature_metrics["condition_rms"] = float(np.sqrt(np.mean(condition.astype(np.float64) ** 2)))
    attention_rows = []
    if cache["readout_attention"] is not None:
        weights = cache["readout_attention"][0].reshape(-1, image_mask.numel()).mean(0)
        total = max(float(weights.sum()), 1e-12)
        attention_rows.append({"where": "adapter_readout", "block": "readout", "flow_step": "all",
                               "image_mass": float(weights[image_cpu].sum() / total),
                               "nonimage_valid_mass": float(weights[valid_cpu & ~image_cpu].sum() / total),
                               "padding_mass": float(weights[~valid_cpu].sum() / total),
                               "query_rms": float("nan"), "key_rms": float("nan"), "output_rms": float("nan")})
    for block_index, calls in sorted(cache["cross"].items()):
        for flow_index, call in enumerate(calls):
            weights = call["weights"]
            if weights is None:
                continue
            weights = weights[0].reshape(-1, image_mask.numel()).mean(0)
            total = max(float(weights.sum()), 1e-12)
            attention_rows.append({"where": "decoder_cross_attention", "block": block_index,
                                   "flow_step": flow_index,
                                   "image_mass": float(weights[image_cpu].sum() / total),
                                   "nonimage_valid_mass": float(weights[valid_cpu & ~image_cpu].sum() / total),
                                   "padding_mass": float(weights[~valid_cpu].sum() / total),
                                   "query_rms": call["query_rms"], "key_rms": call["key_rms"],
                                   "output_rms": call["output_rms"]})
    details = {"features": {"vlm": tokens.detach().float().cpu().numpy(),
                             "lora": cache["lora"].numpy(), "spatial": cache["spatial"].numpy(),
                             "context": context, "condition": condition,
                             "readout_attn": (cache["readout_attention"].numpy()
                                              if cache["readout_attention"] is not None else np.zeros(0, np.float32))},
               "decoder_blocks": {index: np.stack(values, axis=0)
                                  for index, values in cache["blocks"].items()}}
    return feature_metrics, action_targets, {"details": details, "attention": attention_rows, "raw_chunk": raw_chunk}
