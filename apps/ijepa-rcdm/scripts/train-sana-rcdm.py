"""Fine-tune Sana's conditioning layers on I-JEPA predictions of ImageNet crops."""

import argparse
from pathlib import Path

import torch
from ijepa_rcdm.sana_training import SanaTrainingConfig, train_sana_rcdm

WORKSPACE = Path(__file__).resolve().parents[3]


def main() -> None:
    """Run Sana RCDM fine-tuning."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    defaults = SanaTrainingConfig()
    parser.add_argument(
        "--sana-checkpoint",
        default=defaults.sana_checkpoint,
        help="Sana repo ID or directory",
    )
    parser.add_argument(
        "--encoder-checkpoint", type=Path, help="Local Meta I-JEPA checkpoint"
    )
    parser.add_argument("--device", help="Torch device such as cuda:0")
    parser.add_argument(
        "--subset-size",
        type=int,
        default=defaults.subset_size,
        help="Training images per subset",
    )
    parser.add_argument(
        "--validation-size",
        type=int,
        default=defaults.validation_size,
        help="Validation images per epoch",
    )
    parser.add_argument(
        "--crop-patches",
        type=int,
        default=defaults.crop_patches,
        help="Side length in I-JEPA patches",
    )
    parser.add_argument(
        "--epochs", type=int, default=defaults.epochs, help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=defaults.batch_size,
        help="Images per optimizer step",
    )
    parser.add_argument(
        "--microbatch-size",
        type=int,
        default=defaults.microbatch_size,
        help="Images per forward pass",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=defaults.num_workers,
        help="Data loader workers",
    )
    parser.add_argument(
        "--lr", type=float, default=defaults.lr, help="AdamW learning rate"
    )
    parser.add_argument(
        "--seed", type=int, default=defaults.seed, help="Model and data seed"
    )
    options = vars(parser.parse_args())
    requested_device = options.pop("device")
    try:
        device = torch.device(
            requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        config = SanaTrainingConfig(**options)
    except (RuntimeError, ValueError) as error:
        parser.error(str(error))
    checkpoint = train_sana_rcdm(WORKSPACE, config, device)
    print(f"Saved Sana conditioning weights to {checkpoint}")


if __name__ == "__main__":
    main()
