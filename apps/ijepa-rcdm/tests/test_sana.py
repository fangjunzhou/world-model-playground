from pathlib import Path

import pytest


def test_sana_checkpoint_flow_step_and_sampling(tmp_path: Path) -> None:
    pytest.importorskip("ijepa_rcdm")
    import torch
    from diffusers import (
        AutoencoderDC,
        DPMSolverMultistepScheduler,
        SanaTransformer2DModel,
    )
    from ijepa_rcdm.sana import (
        encode_sana_crops,
        flow_matching_loss,
        load_sana_rcdm,
        sample_sana_rgb,
    )

    torch.manual_seed(4)
    transformer = SanaTransformer2DModel(
        in_channels=4,
        out_channels=4,
        num_attention_heads=2,
        attention_head_dim=8,
        num_layers=1,
        num_cross_attention_heads=2,
        cross_attention_head_dim=8,
        cross_attention_dim=16,
        caption_channels=12,
        sample_size=4,
    )
    vae = AutoencoderDC(
        latent_channels=4,
        encoder_block_out_channels=(8, 16),
        decoder_block_out_channels=(8, 16),
        encoder_layers_per_block=(1, 1),
        decoder_layers_per_block=(1, 1),
        scaling_factor=0.5,
    )
    transformer.save_pretrained(tmp_path / "transformer")
    vae.save_pretrained(tmp_path / "vae")
    DPMSolverMultistepScheduler(
        num_train_timesteps=12,
        use_flow_sigmas=True,
        flow_shift=3.0,
        prediction_type="flow_prediction",
    ).save_pretrained(tmp_path / "scheduler")

    model, vae, scheduler = load_sana_rcdm(str(tmp_path), crop_patches=2)
    assert not any(weight.requires_grad for weight in vae.parameters())
    assert scheduler.config.shift == 3.0
    block = model.transformer.transformer_blocks[0]
    frozen = block.attn1.to_q.weight
    trained = block.attn2.to_k.weight
    frozen_before, trained_before = frozen.detach().clone(), trained.detach().clone()
    optimizer = torch.optim.AdamW(
        [weight for weight in model.parameters() if weight.requires_grad], lr=1e-3
    )
    model.transformer.enable_gradient_checkpointing()
    pixels = torch.randint(0, 256, (2, 3, 4, 4), dtype=torch.uint8)
    features = torch.randn(2, 4, 1280)
    latents = encode_sana_crops(model, vae, pixels)
    assert latents.shape == (2, 4, 4, 4)
    loss = flow_matching_loss(model, scheduler, latents, features)
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert frozen.grad is None
    torch.testing.assert_close(frozen, frozen_before, atol=0, rtol=0)
    assert not torch.equal(trained, trained_before)
    assert model.feature_proj.weight.grad is not None

    restored, _, _ = load_sana_rcdm(str(tmp_path), crop_patches=2)
    restored.load_trainable_state_dict(model.trainable_state_dict())
    generator = torch.Generator().manual_seed(18)
    rgb = sample_sana_rgb(
        restored, vae, scheduler, features, steps=2, generator=generator
    )
    assert rgb.shape == (2, 3, 8, 8)
    assert torch.all((0 <= rgb) & (rgb <= 1))
    expected = sample_sana_rgb(
        model,
        vae,
        scheduler,
        features,
        steps=2,
        condition_scale=1.0,
        generator=generator.manual_seed(18),
    )
    torch.testing.assert_close(rgb, expected)

    preview_schedule = type(scheduler).from_config(scheduler.config)
    preview_schedule.set_timesteps(1)
    step = preview_schedule.timesteps[0]
    noise = torch.randn(latents.shape, generator=generator.manual_seed(18))
    with torch.inference_mode():
        conditioned = restored(noise, step.expand(len(features)), features)
        unconditioned = restored(noise, step.expand(len(features)), None)
        zero_conditioned = restored(
            noise, step.expand(len(features)), torch.zeros_like(features)
        )
        assert not torch.allclose(unconditioned, zero_conditioned)
        for scale, velocity in (
            (0.0, unconditioned),
            (2.0, 2 * conditioned - unconditioned),
        ):
            preview_schedule.set_timesteps(1)
            denoised = preview_schedule.step(velocity, step, noise).prev_sample
            decoded = vae.decode(denoised / vae.config.scaling_factor).sample
            expected = (decoded / 2 + 0.5).clamp(0, 1)
            samples = sample_sana_rgb(
                restored,
                vae,
                scheduler,
                features,
                steps=1,
                condition_scale=scale,
                generator=generator.manual_seed(18),
            )
            torch.testing.assert_close(samples, expected)

    for scale in (-1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="finite and nonnegative"):
            sample_sana_rgb(restored, vae, scheduler, features, condition_scale=scale)
