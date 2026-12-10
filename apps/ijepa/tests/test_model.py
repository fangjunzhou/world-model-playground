import pytest


@pytest.mark.parametrize(
    ("grid_size", "cycles"),
    [
        (16, (0.25, 0.5, 1.0, 2.0, 4.0, 7.5)),
        (17, (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)),
        (2, (0.25, 0.5)),
        (1, (0.0,)),
    ],
)
def test_patch_positions_clamp_to_the_sampling_limit(
    grid_size: int, cycles: tuple[float, ...]
) -> None:
    pytest.importorskip("ijepa")
    import torch
    from ijepa.model import _patch_positions

    positions = _patch_positions(grid_size, 768).reshape(grid_size, grid_size, 4, 192)
    phases = torch.linspace(0, 2 * torch.pi, grid_size, dtype=torch.float64)
    frequencies = torch.full((192,), cycles[-1], dtype=torch.float64)
    frequencies[: len(cycles)] = torch.tensor(cycles, dtype=torch.float64)
    angles = phases[:, None] * frequencies
    expected = torch.stack((angles.sin(), angles.cos()), dim=1).float()

    torch.testing.assert_close(
        positions[..., :2, :], expected.expand(grid_size, -1, -1, -1)
    )
    torch.testing.assert_close(
        positions[..., 2:, :], expected[:, None].expand(-1, grid_size, -1, -1)
    )


def test_vit_encoder_respects_visible_patch_indices() -> None:
    pytest.importorskip("ijepa")
    import torch
    from ijepa.model import ViTEncoder

    encoder = ViTEncoder(
        image_size=16, patch_size=8, embed_dim=16, depth=2, num_heads=2
    )
    images = torch.randn(2, 3, 16, 16)
    patch_indices = torch.tensor([[2, 0], [3, 1]])
    changed = images.clone()
    changed[0, :, :, 8:] += 10
    changed[1, :, :, :8] += 10

    assert encoder(images).shape == (2, 4, 16)
    context = encoder(images, patch_indices)
    assert context.shape == (2, 2, 16)
    torch.testing.assert_close(context, encoder(changed, patch_indices))
    torch.testing.assert_close(context.flip(1), encoder(images, patch_indices.flip(1)))

    context[..., 0].mean().backward()
    grad = encoder.patch_embed.weight.grad
    assert grad is not None and grad.isfinite().all()


def test_vit_predictor_predicts_in_target_patch_order() -> None:
    pytest.importorskip("ijepa")
    import torch
    from ijepa.model import ViTEncoder, ViTPredictor

    encoder = ViTEncoder(
        image_size=24, patch_size=8, embed_dim=16, depth=1, num_heads=2
    )
    predictor = ViTPredictor(
        encoder.num_patches, embed_dim=16, predictor_embed_dim=8, depth=1, num_heads=2
    )
    images = torch.randn(2, 3, 24, 24)
    context_indices = torch.tensor([[0], [1]])
    target_indices = torch.tensor([[1, 4], [0, 3]])
    context = encoder(images, context_indices)
    with torch.no_grad():
        targets = encoder(images)[torch.arange(2)[:, None], target_indices]

    predictions = predictor(context, context_indices, target_indices)
    assert predictions.shape == targets.shape == (2, 2, 16)
    assert not torch.allclose(predictions[:, 0], predictions[:, 1])
    torch.testing.assert_close(
        predictions.flip(1), predictor(context, context_indices, target_indices.flip(1))
    )

    (predictions - targets).square().mean().backward()
    grad = predictor.mask_token.grad
    assert grad is not None and grad.isfinite().all()
    assert encoder.patch_embed.weight.grad is not None
