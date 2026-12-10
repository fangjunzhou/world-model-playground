"""Pretrain I-JEPA and evaluate masked prediction on ImageNet-1k."""

import argparse
from contextlib import closing
from datetime import UTC, datetime
from itertools import chain
from math import cos, pi
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import HfApi
from ijepa.data import (
    ImageNetBatches,
    ImageNetNormalize,
    MaskedBatch,
    accumulation_batches,
    plan_image_subset,
)
from ijepa.ema import EMA
from ijepa.model import ViTEncoder, ViTPredictor
from ijepa.train import prediction_loss
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

DATASET_ID = "ILSVRC/imagenet-1k"
IMAGE_SIZE = 224
PATCH_SIZE = 14
START_LR, PEAK_LR, FINAL_LR = 1e-4, 1e-3, 1e-6
START_WEIGHT_DECAY, FINAL_WEIGHT_DECAY = 0.04, 0.4
START_MOMENTUM, FINAL_MOMENTUM = 0.996, 1.0
ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"


def _make_datasets(args: argparse.Namespace) -> tuple[ImageNetBatches, ImageNetBatches]:
    hub = HfApi(token=True)
    revision = hub.dataset_info(DATASET_ID).sha
    files = hub.list_repo_files(DATASET_ID, repo_type="dataset", revision=revision)

    def load_split(split: str, prefixes: tuple[str, ...], size: int) -> ImageNetBatches:
        shards = [
            f"hf://datasets/{DATASET_ID}@{revision}/{name}"
            for name in files
            if name.startswith(prefixes) and name.endswith(".parquet")
        ]
        if not shards:
            raise RuntimeError(f"No ImageNet-1k {split} shards were found.")
        subset = plan_image_subset(shards, size, args.seed)
        print(
            f"Selected {size:,} {split} images from {len(subset)} shards at {revision}"
        )
        return ImageNetBatches(
            subset,
            microbatch_size=args.microbatch_size,
            image_size=IMAGE_SIZE,
            patch_size=PATCH_SIZE,
            seed=args.seed,
            crop_scale=(0.3, 1.0),
            context_scale=(0.85, 1.0),
            target_scale=(0.15, 0.2),
            target_aspect_ratio=(0.75, 1.5),
        )

    return (
        load_split("train", ("data/train-",), args.subset_size),
        load_split(
            "validation", ("data/validation-", "data/val-"), args.validation_size
        ),
    )


def _scheduled_values(
    step: int, steps: int, warmup_steps: int
) -> tuple[float, float, float]:
    if step < warmup_steps:
        lr = START_LR + (PEAK_LR - START_LR) * step / warmup_steps
    else:
        decay = (step - warmup_steps) / max(1, steps - 1 - warmup_steps)
        lr = FINAL_LR + (PEAK_LR - FINAL_LR) * (1 + cos(pi * decay)) / 2
    progress = step / max(1, steps - 1)
    weight_decay = (
        START_WEIGHT_DECAY + (FINAL_WEIGHT_DECAY - START_WEIGHT_DECAY) * progress
    )
    momentum = START_MOMENTUM + (FINAL_MOMENTUM - START_MOMENTUM) * progress
    return lr, weight_decay, momentum


def _save_checkpoint(
    ema: EMA[ViTEncoder],
    predictor: ViTPredictor,
    optimizer: torch.optim.Optimizer,
    step: int,
    run_name: str,
) -> Path:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = ARTIFACTS_DIR / f"{run_name}.pt"
    with TemporaryDirectory(dir=ARTIFACTS_DIR) as temporary_dir:
        temporary_path = Path(temporary_dir) / checkpoint.name
        torch.save(
            {
                "encoder": ema.online.state_dict(),
                "predictor": predictor.state_dict(),
                "target_encoder": ema.target.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
            },
            temporary_path,
        )
        temporary_path.replace(checkpoint)
    return checkpoint


def _train(args: argparse.Namespace, device: torch.device) -> Path:
    pin_memory = device.type == "cuda"
    use_bfloat16 = False
    if pin_memory:
        with torch.cuda.device(device):
            use_bfloat16 = torch.cuda.is_bf16_supported()
    torch.manual_seed(args.seed)
    steps_per_epoch = args.subset_size // args.batch_size
    steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch
    print(f"Training on {device} for {steps:,} optimizer steps")

    dataset, validation_dataset = _make_datasets(args)
    normalize = ImageNetNormalize().to(device)
    encoder = ViTEncoder(
        image_size=IMAGE_SIZE,
        patch_size=PATCH_SIZE,
        embed_dim=1280,
        depth=32,
        num_heads=16,
    ).to(device)
    predictor = ViTPredictor(
        encoder.num_patches,
        embed_dim=1280,
        predictor_embed_dim=384,
        depth=12,
        num_heads=16,
    ).to(device)
    ema = EMA(encoder, momentum=START_MOMENTUM)
    parameters = list(chain(encoder.parameters(), predictor.parameters()))
    optimizer = torch.optim.AdamW(
        [
            {"params": [param for param in parameters if param.ndim > 1]},
            {
                "params": [param for param in parameters if param.ndim == 1],
                "weight_decay": 0.0,
            },
        ],
        lr=START_LR,
        weight_decay=START_WEIGHT_DECAY,
    )

    def microbatch_loss(batch: MaskedBatch, *, training: bool = True) -> torch.Tensor:
        images, context, targets = (
            tensor.to(device, non_blocking=pin_memory) for tensor in batch
        )
        images = normalize(images)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
            return prediction_loss(
                ema, predictor, images, context, targets, training=training
            )

    loader_options = {
        "batch_size": None,
        "num_workers": args.num_workers,
        "multiprocessing_context": "spawn" if args.num_workers else None,
        "prefetch_factor": 2 if args.num_workers else None,
        "pin_memory": pin_memory,
    }
    loader = DataLoader(
        dataset, persistent_workers=args.num_workers > 0, **loader_options
    )
    validation_loader = DataLoader(validation_dataset, **loader_options)

    @torch.no_grad()
    def evaluate(epoch: int) -> float:
        total_loss = torch.zeros((), device=device)
        seen = 0
        with tqdm(
            total=args.validation_size,
            desc=f"Validation {epoch}/{args.epochs}",
            unit="image",
            leave=False,
        ) as progress:
            for batch in validation_loader:
                count = len(batch[0])
                total_loss += microbatch_loss(batch, training=False) * count
                seen += count
                progress.update(count)
        if seen != args.validation_size:
            raise RuntimeError(
                f"Validation yielded {seen:,} of {args.validation_size:,} images."
            )
        return total_loss.item() / seen

    run_name = datetime.now(UTC).strftime("ijepa-%Y%m%d-%H%M%S-%f")
    run_dir = Path(".cache/tensorboard") / run_name
    print(f"TensorBoard run: {run_dir}")
    step = 0
    with (
        SummaryWriter(log_dir=str(run_dir), flush_secs=5) as writer,
        tqdm(total=steps, desc="Training", unit="step") as progress,
    ):
        for epoch in range(args.epochs):
            dataset.set_epoch(epoch)
            epoch_end = (epoch + 1) * steps_per_epoch
            optimizer.zero_grad(set_to_none=True)
            batch_loss = torch.zeros((), device=device)
            with closing(accumulation_batches(loader, args.batch_size)) as batches:
                for batch, step_complete in batches:
                    loss = microbatch_loss(batch) * (len(batch[0]) / args.batch_size)
                    loss.backward()
                    batch_loss += loss.detach()
                    if not step_complete:
                        continue

                    lr, weight_decay, momentum = _scheduled_values(
                        step, steps, warmup_steps
                    )
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                    optimizer.param_groups[0]["weight_decay"] = weight_decay
                    optimizer.step()
                    ema.update(momentum=momentum)
                    optimizer.zero_grad(set_to_none=True)

                    loss_value = batch_loss.item()
                    step += 1
                    writer.add_scalar("train/loss", loss_value, step)
                    writer.add_scalar("train/learning_rate", lr, step)
                    writer.add_scalar("train/weight_decay", weight_decay, step)
                    writer.add_scalar("train/ema_momentum", momentum, step)
                    progress.set_postfix(
                        epoch=epoch + 1, loss=f"{loss_value:.3f}", refresh=False
                    )
                    progress.update()
                    if step == epoch_end:
                        break
                    batch_loss.zero_()
            if step != epoch_end:
                raise RuntimeError(
                    f"The ImageNet subset ended before epoch {epoch + 1} was complete."
                )
            val_loss = evaluate(epoch + 1)
            writer.add_scalar("val/loss", val_loss, step)
            progress.set_postfix(
                epoch=epoch + 1, loss=f"{loss_value:.3f}", val_loss=f"{val_loss:.3f}"
            )

    del loader
    return _save_checkpoint(ema, predictor, optimizer, step, run_name)


def main() -> None:
    """Run the ImageNet-1k training and validation workflow from the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--device",
        help="Torch device such as cpu or cuda:1. Auto-selects when omitted.",
    )
    parser.add_argument(
        "--subset-size", type=int, default=81_920, help="Training images per subset"
    )
    parser.add_argument(
        "--validation-size",
        type=int,
        default=50_000,
        help="Validation images per epoch",
    )
    parser.add_argument("--epochs", type=int, default=16, help="Training epochs")
    parser.add_argument(
        "--batch-size", type=int, default=2048, help="Images per optimizer step"
    )
    parser.add_argument(
        "--microbatch-size", type=int, default=128, help="Maximum images per microbatch"
    )
    parser.add_argument(
        "--num-workers", type=int, default=4, help="Data loader workers"
    )
    parser.add_argument(
        "--warmup-epochs", type=int, default=0, help="Learning-rate warmup epochs"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Model initialization and data seed"
    )
    args = parser.parse_args()

    if not 0 < args.microbatch_size <= args.batch_size <= args.subset_size:
        parser.error("Microbatch and batch sizes must fit the training subset.")
    if args.validation_size <= 0:
        parser.error("--validation-size must be positive.")
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative.")
    if not 0 <= args.warmup_epochs < args.epochs:
        parser.error("Warmup must be shorter than training.")

    device_name = args.device
    if device_name is None:
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
        if device_name == "cuda" and torch.cuda.device_count() > 3:
            device_name = "cuda:3"
    try:
        device = torch.device(device_name)
    except RuntimeError as error:
        parser.error(str(error))
    checkpoint = _train(args, device)
    print(f"Saved checkpoint to {checkpoint}")


if __name__ == "__main__":
    main()
