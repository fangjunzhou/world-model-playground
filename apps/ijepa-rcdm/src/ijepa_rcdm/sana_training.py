"""Shared ImageNet training workflow for Sana RCDM."""

from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from ijepa.data import ImageNetNormalize, accumulation_batches
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from .data import make_imagenet_datasets
from .models import (
    ENCODER_CHECKPOINT,
    IMAGE_SIZE,
    PATCH_SIZE,
    load_ijepa_context_and_predictor,
)
from .sana import (
    SANA_CHECKPOINT,
    SANA_REVISION,
    encode_sana_crops,
    flow_matching_loss,
    load_sana_rcdm,
)
from .train import encode_rgb_crops


@dataclass(frozen=True)
class SanaTrainingConfig:
    """Settings shared by the Sana RCDM command and training notebook."""

    sana_checkpoint: str = SANA_CHECKPOINT
    encoder_checkpoint: Path | None = None
    subset_size: int = 1024
    validation_size: int = 32
    crop_patches: int = 7
    epochs: int = 3
    batch_size: int = 8
    microbatch_size: int = 1
    num_workers: int = 4
    lr: float = 1e-4
    seed: int = 42

    def __post_init__(self) -> None:
        if not 0 < self.microbatch_size <= self.batch_size <= self.subset_size:
            raise ValueError("Microbatch and batch sizes must fit the training subset.")
        if not 0 < self.crop_patches < IMAGE_SIZE // PATCH_SIZE:
            raise ValueError("The crop must leave visible context patches.")
        if self.epochs <= 0 or self.validation_size <= 0 or self.num_workers < 0:
            raise ValueError(
                "Epochs and validation size must be positive, and workers nonnegative."
            )
        if not isfinite(self.lr) or self.lr <= 0:
            raise ValueError("The learning rate must be finite and positive.")
        if (
            self.encoder_checkpoint is not None
            and not self.encoder_checkpoint.is_file()
        ):
            raise ValueError(
                f"Encoder checkpoint does not exist: {self.encoder_checkpoint}"
            )


def train_sana_rcdm(
    workspace: Path, config: SanaTrainingConfig, device: torch.device
) -> Path:
    """Fine-tune Sana on a fixed ImageNet subset and return the saved checkpoint path."""
    torch.manual_seed(config.seed)
    pin_memory = device.type == "cuda"
    use_bfloat16 = False
    if pin_memory:
        with torch.cuda.device(device):
            use_bfloat16 = torch.cuda.is_bf16_supported()

    train_data, validation_data = make_imagenet_datasets(
        config.subset_size,
        config.validation_size,
        microbatch_size=config.microbatch_size,
        seed=config.seed,
    )
    encoder_path = config.encoder_checkpoint or (
        workspace / ".cache/rcdm" / ENCODER_CHECKPOINT
    )
    encoder, predictor = load_ijepa_context_and_predictor(
        encoder_path, device, download=config.encoder_checkpoint is None
    )
    normalize = ImageNetNormalize().to(device)

    source = Path(config.sana_checkpoint)
    sana_checkpoint = (
        str(source.resolve()) if source.is_dir() else config.sana_checkpoint
    )
    revision = SANA_REVISION if sana_checkpoint == SANA_CHECKPOINT else None
    model, vae, scheduler = load_sana_rcdm(
        sana_checkpoint, crop_patches=config.crop_patches, revision=revision
    )
    model.to(device).train()
    vae.to(device)
    model.transformer.enable_gradient_checkpointing()
    trainable = [weight for weight in model.parameters() if weight.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.lr)
    print(
        f"Fine-tuning {sum(weight.numel() for weight in trainable):,} parameters on {device}."
    )

    loader_options = {
        "batch_size": None,
        "num_workers": config.num_workers,
        "multiprocessing_context": "spawn" if config.num_workers else None,
        "prefetch_factor": 2 if config.num_workers else None,
        "pin_memory": pin_memory,
    }
    train_loader = DataLoader(
        train_data, persistent_workers=config.num_workers > 0, **loader_options
    )
    validation_loader = DataLoader(validation_data, **loader_options)

    def batch_loss(
        images: torch.Tensor,
        crop_generator: torch.Generator,
        noise_generator: torch.Generator,
    ) -> torch.Tensor:
        images = images.to(device, non_blocking=pin_memory)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
            features, pixels = encode_rgb_crops(
                encoder,
                normalize,
                images,
                crop_patches=config.crop_patches,
                generator=crop_generator,
                predictor=predictor,
            )
            latents = encode_sana_crops(model, vae, pixels)
            loss = flow_matching_loss(
                model, scheduler, latents, features, generator=noise_generator
            )
        if not torch.isfinite(loss):
            raise FloatingPointError("Sana flow matching loss must be finite.")
        return loss

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        crop_generator = torch.Generator().manual_seed(config.seed + 1)
        noise_generator = torch.Generator(device=device).manual_seed(config.seed + 1)
        total = torch.zeros((), device=device)
        seen = 0
        for images, _, _ in validation_loader:
            total += batch_loss(images, crop_generator, noise_generator) * len(images)
            seen += len(images)
        if seen != config.validation_size:
            raise RuntimeError(
                f"Validation yielded {seen:,} of {config.validation_size:,} images."
            )
        return total.item() / seen

    train_crops = torch.Generator().manual_seed(config.seed)
    train_noise = torch.Generator(device=device).manual_seed(config.seed)
    steps_per_epoch = config.subset_size // config.batch_size
    run_name = datetime.now(UTC).strftime("sana-rcdm-%Y%m%d-%H%M%S-%f")
    run_dir = workspace / ".cache/tensorboard" / run_name
    print(f"TensorBoard run: {run_dir}")
    step = 0
    with (
        SummaryWriter(log_dir=str(run_dir)) as writer,
        tqdm(
            total=config.epochs * steps_per_epoch, desc="Training", unit="step"
        ) as progress,
    ):
        for epoch in range(config.epochs):
            model.train()
            train_data.set_epoch(epoch)
            epoch_end = (epoch + 1) * steps_per_epoch
            optimizer.zero_grad(set_to_none=True)
            batch_total = torch.zeros((), device=device)
            with closing(
                accumulation_batches(train_loader, config.batch_size)
            ) as batches:
                for (images, _, _), step_complete in batches:
                    loss = batch_loss(images, train_crops, train_noise) * (
                        len(images) / config.batch_size
                    )
                    loss.backward()
                    batch_total += loss.detach()
                    if not step_complete:
                        continue
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    writer.add_scalar("train/loss", batch_total.item(), step)
                    progress.update()
                    if step == epoch_end:
                        break
                    batch_total.zero_()
            if step != epoch_end:
                raise RuntimeError(
                    "The ImageNet training subset ended before the epoch completed."
                )
            val_loss = evaluate()
            writer.add_scalar("val/loss", val_loss, step)
            progress.write(
                f"Epoch {epoch + 1}/{config.epochs} validation flow MSE: {val_loss:.4f}"
            )

    artifacts = workspace / "apps/ijepa-rcdm/artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    checkpoint = artifacts / f"{run_name}.pt"
    with TemporaryDirectory(dir=artifacts) as staging:
        pending = Path(staging) / checkpoint.name
        torch.save(
            {
                "sana_checkpoint": sana_checkpoint,
                "sana_revision": revision,
                "encoder_checkpoint": str(encoder_path),
                "crop_patches": config.crop_patches,
                "trainable": model.trainable_state_dict(),
                "step": step,
            },
            pending,
        )
        pending.replace(checkpoint)
    return checkpoint
