"""Train an RGB decoder on frozen I-JEPA features from ImageNet-1k."""

import argparse
from contextlib import closing
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from ijepa.data import ImageNetNormalize, accumulation_batches
from ijepa_rcdm.data import make_imagenet_datasets
from ijepa_rcdm.models import ENCODER_CHECKPOINT, RGBDecoder, load_ijepa_target_encoder
from ijepa_rcdm.train import reconstruction_loss
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"
DEFAULT_ENCODER = (
    Path(__file__).resolve().parents[3] / ".cache/rcdm" / ENCODER_CHECKPOINT
)


def _train(args: argparse.Namespace, device: torch.device) -> Path:
    pin_memory = device.type == "cuda"
    use_bfloat16 = False
    if pin_memory:
        with torch.cuda.device(device):
            use_bfloat16 = torch.cuda.is_bf16_supported()
    torch.manual_seed(args.seed)

    dataset, validation_dataset = make_imagenet_datasets(
        args.subset_size,
        args.validation_size,
        microbatch_size=args.microbatch_size,
        seed=args.seed,
        crop_scale=(0.3, 1.0),
    )
    encoder_path = args.encoder_checkpoint or DEFAULT_ENCODER
    encoder = load_ijepa_target_encoder(
        encoder_path, device, download=args.encoder_checkpoint is None
    )
    decoder = RGBDecoder().to(device)
    normalize = ImageNetNormalize().to(device)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=args.lr)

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

    def microbatch_loss(images: torch.Tensor, *, training: bool = True) -> torch.Tensor:
        images = images.to(device, non_blocking=pin_memory)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
            return reconstruction_loss(
                encoder, decoder, normalize, images, training=training
            )

    @torch.no_grad()
    def evaluate() -> float:
        total_loss = torch.zeros((), device=device)
        seen = 0
        for images, _, _ in validation_loader:
            count = len(images)
            total_loss += microbatch_loss(images, training=False) * count
            seen += count
        if seen != args.validation_size:
            raise RuntimeError(
                f"Validation yielded {seen:,} of {args.validation_size:,} images."
            )
        return total_loss.item() / seen

    steps_per_epoch = args.subset_size // args.batch_size
    steps = args.epochs * steps_per_epoch
    run_name = datetime.now(UTC).strftime("ijepa-rgb-%Y%m%d-%H%M%S-%f")
    run_dir = Path(".cache/tensorboard") / run_name
    print(f"Training on {device} for {steps:,} steps. TensorBoard run: {run_dir}")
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
                for (images, _, _), step_complete in batches:
                    loss = microbatch_loss(images) * (len(images) / args.batch_size)
                    loss.backward()
                    batch_loss += loss.detach()
                    if not step_complete:
                        continue

                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    loss_value = batch_loss.item()
                    writer.add_scalar("train/loss", loss_value, step)
                    progress.set_postfix(loss=f"{loss_value:.4f}", refresh=False)
                    progress.update()
                    if step == epoch_end:
                        break
                    batch_loss.zero_()
            if step != epoch_end:
                raise RuntimeError(
                    f"The ImageNet subset ended before epoch {epoch + 1} was complete."
                )
            val_loss = evaluate()
            writer.add_scalar("val/loss", val_loss, step)
            progress.write(
                f"Epoch {epoch + 1}/{args.epochs} validation L1: {val_loss:.4f}"
            )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = ARTIFACTS_DIR / f"{run_name}.pt"
    with TemporaryDirectory(dir=ARTIFACTS_DIR) as temporary_dir:
        temporary_path = Path(temporary_dir) / checkpoint.name
        torch.save(
            {
                "decoder": decoder.state_dict(),
                "decoder_config": decoder.config,
                "encoder_checkpoint": str(encoder_path),
                "optimizer": optimizer.state_dict(),
                "step": step,
            },
            temporary_path,
        )
        temporary_path.replace(checkpoint)
    return checkpoint


def main() -> None:
    """Run the ImageNet-1k RGB reconstruction workflow."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--device", help="Torch device such as cpu or cuda:1")
    parser.add_argument(
        "--encoder-checkpoint", type=Path, help="Local official ViT-H/14 checkpoint"
    )
    parser.add_argument(
        "--subset-size", type=int, default=4096, help="Training images per subset"
    )
    parser.add_argument(
        "--validation-size", type=int, default=512, help="Validation images per epoch"
    )
    parser.add_argument(
        "--epochs", type=int, default=5, help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size", type=int, default=64, help="Images per optimizer step"
    )
    parser.add_argument(
        "--microbatch-size", type=int, default=8, help="Maximum images per microbatch"
    )
    parser.add_argument(
        "--num-workers", type=int, default=4, help="Data loader workers"
    )
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Model and data seed")
    args = parser.parse_args()

    if not 0 < args.microbatch_size <= args.batch_size <= args.subset_size:
        parser.error("Microbatch and batch sizes must fit the training subset.")
    if args.epochs <= 0 or args.validation_size <= 0 or args.num_workers < 0:
        parser.error(
            "Epochs and validation size must be positive, and workers nonnegative."
        )
    if not isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive.")
    if args.encoder_checkpoint is not None and not args.encoder_checkpoint.is_file():
        parser.error(f"Encoder checkpoint does not exist: {args.encoder_checkpoint}")

    try:
        device = torch.device(
            args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
    except RuntimeError as error:
        parser.error(str(error))
    checkpoint = _train(args, device)
    print(f"Saved checkpoint to {checkpoint}")


if __name__ == "__main__":
    main()
