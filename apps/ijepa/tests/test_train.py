from random import Random

import pytest


def test_train_step_updates_online_models_and_ema() -> None:
    pytest.importorskip("ijepa")
    import torch
    from ijepa.ema import EMA
    from ijepa.model import ViTEncoder, ViTPredictor
    from ijepa.train import prediction_loss, train_step

    encoder = ViTEncoder(
        image_size=16, patch_size=8, embed_dim=16, depth=1, num_heads=2
    )
    predictor = ViTPredictor(
        encoder.num_patches, embed_dim=16, predictor_embed_dim=8, depth=1, num_heads=2
    )
    ema = EMA(encoder, momentum=0.5)
    optimizer = torch.optim.AdamW(
        [*encoder.parameters(), *predictor.parameters()], lr=1e-3
    )
    images = torch.randn(2, 3, 16, 16)
    context_indices = torch.tensor([[0], [3]])
    target_indices = torch.tensor([[[1, 2], [2, 3]], [[0, 1], [1, 2]]])
    initial_target = [param.detach().clone() for param in ema.target.parameters()]
    initial_encoder_weight = encoder.patch_embed.weight.detach().clone()
    initial_mask_token = predictor.mask_token.detach().clone()

    with torch.no_grad():
        context = encoder(images, context_indices)
        targets = ema.target(images)
        batch = torch.arange(2)[:, None]
        expected = torch.stack(
            [
                (predictor(context, context_indices, block) - targets[batch, block])
                .square()
                .sum(dim=-1)
                for block in target_indices.unbind(dim=1)
            ]
        ).mean()
        val_loss = prediction_loss(
            ema, predictor, images, context_indices, target_indices, training=False
        )
    torch.testing.assert_close(val_loss, expected)
    assert not val_loss.requires_grad
    assert not encoder.training and not predictor.training

    loss = train_step(
        ema, predictor, optimizer, images, context_indices, target_indices
    )

    torch.testing.assert_close(loss, expected)
    assert not loss.requires_grad
    assert encoder.training and predictor.training
    assert not torch.equal(encoder.patch_embed.weight, initial_encoder_weight)
    assert not torch.equal(predictor.mask_token, initial_mask_token)
    assert not ema.target.training
    for initial, online, target in zip(
        initial_target, encoder.parameters(), ema.target.parameters(), strict=True
    ):
        torch.testing.assert_close(target, initial.lerp(online.detach(), 0.5))
        assert not target.requires_grad and target.grad is None

    with pytest.raises(ValueError, match="must be disjoint"):
        train_step(
            ema, predictor, optimizer, images, context_indices, context_indices[:, None]
        )


@pytest.mark.parametrize("context_size", [None, 6])
def test_sample_masks_excludes_target_blocks_from_context(
    context_size: int | None,
) -> None:
    pytest.importorskip("ijepa")
    from ijepa.train import sample_masks

    contexts, targets = sample_masks(
        8, 2, (3, 4), Random(42), context_size=context_size
    )
    assert targets.shape == (2, 4, 12)
    assert contexts.size(0) == 2 and contexts.size(1) > 0
    assert not (contexts[:, :, None, None] == targets[:, None]).any()
    if context_size is not None:
        for coordinates in (contexts // 8, contexts % 8):
            span = coordinates.amax(dim=1) - coordinates.amin(dim=1)
            assert (span < context_size).all()
