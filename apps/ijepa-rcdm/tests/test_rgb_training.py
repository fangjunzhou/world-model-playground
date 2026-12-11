import pytest


def test_decoder_checkpoint_keeps_explicit_transformer_size() -> None:
    pytest.importorskip("ijepa_rcdm")
    import torch
    from ijepa_rcdm.models import RGBDecoder

    decoder = RGBDecoder(8, 4, 8, decoder_embed_dim=16, depth=2, num_heads=4)
    restored = RGBDecoder.from_checkpoint(
        {"decoder": decoder.state_dict(), "decoder_config": decoder.config}
    )
    assert restored.config == decoder.config
    features = torch.randn(1, 4, 8)
    torch.testing.assert_close(restored(features), decoder(features))


def test_decoder_restores_row_major_patches() -> None:
    pytest.importorskip("ijepa_rcdm")
    import torch
    from ijepa_rcdm.models import RGBDecoder
    from torch.nn.functional import unfold

    decoder = RGBDecoder(8, 4, 8, decoder_embed_dim=8, depth=1, num_heads=2)
    features = torch.randn(2, 4, 8)
    patches = []
    with decoder.output_proj.register_forward_hook(
        lambda _module, _inputs, output: patches.append(output.sigmoid())
    ):
        pixels = decoder(features)

    assert pixels.shape == (2, 3, 8, 8)
    assert torch.all((pixels >= 0) & (pixels <= 1))
    expected = patches[0].reshape(2, 4, 4, 4, 3).permute(0, 1, 4, 2, 3).flatten(2)
    actual = unfold(pixels, kernel_size=4, stride=4).transpose(1, 2)
    torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError, match="features must have shape"):
        decoder(features[:, :3])


def test_train_step_updates_only_decoder() -> None:
    pytest.importorskip("ijepa_rcdm")
    import torch
    from ijepa.data import ImageNetNormalize
    from ijepa.model import ViTEncoder
    from ijepa_rcdm.models import RGBDecoder
    from ijepa_rcdm.train import reconstruction_loss, train_step

    torch.manual_seed(42)
    encoder = ViTEncoder(8, 4, embed_dim=8, depth=1, num_heads=2)
    decoder = RGBDecoder(8, 4, 8, decoder_embed_dim=8, depth=1, num_heads=2)
    normalize = ImageNetNormalize()
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=1e-2)
    images = torch.randint(0, 256, (2, 3, 8, 8), dtype=torch.uint8)
    encoder_before = [parameter.detach().clone() for parameter in encoder.parameters()]

    loss = train_step(encoder, decoder, normalize, optimizer, images)
    with torch.no_grad():
        after = reconstruction_loss(encoder, decoder, normalize, images, training=False)

    assert not loss.requires_grad and after < loss
    assert not encoder.training and not decoder.training
    for parameter, before in zip(encoder.parameters(), encoder_before, strict=True):
        assert parameter.grad is None
        torch.testing.assert_close(parameter, before, rtol=0, atol=0)


def test_crop_features_and_pixels_share_patch_coordinates() -> None:
    pytest.importorskip("ijepa_rcdm")
    import torch
    from ijepa.data import ImageNetNormalize
    from ijepa.model import ViTEncoder
    from ijepa_rcdm.train import encode_rgb_crops

    encoder = ViTEncoder(8, 2, embed_dim=8, depth=1, num_heads=2).eval()
    normalize = ImageNetNormalize()
    images = torch.arange(2 * 3 * 8 * 8).reshape(2, 3, 8, 8).to(torch.uint8)
    features, pixels = encode_rgb_crops(
        encoder,
        normalize,
        images,
        crop_patches=2,
        generator=torch.Generator().manual_seed(42),
    )
    with torch.no_grad():
        full_features = encoder(normalize(images)).reshape(2, 4, 4, 8)
    positions = torch.randint(3, (2, 2), generator=torch.Generator().manual_seed(42))
    for index, (top, left) in enumerate(positions.tolist()):
        expected = full_features[index, top : top + 2, left : left + 2].flatten(0, 1)
        torch.testing.assert_close(features[index], expected)
        torch.testing.assert_close(
            pixels[index],
            images[index, :, 2 * top : 2 * top + 4, 2 * left : 2 * left + 4],
        )


def test_predicted_crop_uses_only_visible_pixels() -> None:
    pytest.importorskip("ijepa_rcdm")
    import torch
    from ijepa.data import ImageNetNormalize
    from ijepa.model import ViTEncoder, ViTPredictor
    from ijepa_rcdm.train import encode_rgb_crops

    encoder = ViTEncoder(8, 2, embed_dim=8, depth=1, num_heads=2)
    predictor = ViTPredictor(
        encoder.num_patches, embed_dim=8, predictor_embed_dim=8, depth=1, num_heads=2
    )
    normalize = ImageNetNormalize()
    images = torch.zeros(2, 3, 8, 8, dtype=torch.uint8)
    top_left = torch.randint(3, (2, 2), generator=torch.Generator().manual_seed(42))
    changed = images.clone()
    for image, (top, left) in zip(changed, top_left.tolist(), strict=True):
        image[:, 2 * top : 2 * top + 4, 2 * left : 2 * left + 4] = 255

    features, pixels = encode_rgb_crops(
        encoder,
        normalize,
        images,
        crop_patches=2,
        generator=torch.Generator().manual_seed(42),
        predictor=predictor,
    )
    changed_features, changed_pixels = encode_rgb_crops(
        encoder,
        normalize,
        changed,
        crop_patches=2,
        generator=torch.Generator().manual_seed(42),
        predictor=predictor,
    )
    torch.testing.assert_close(features, changed_features)
    assert torch.equal(changed_pixels, 255 - pixels)
    assert not features.requires_grad
