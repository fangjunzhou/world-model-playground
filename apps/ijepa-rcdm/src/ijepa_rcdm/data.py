"""ImageNet subsets for reconstruction training."""

from huggingface_hub import HfApi
from ijepa.data import ImageNetBatches, plan_image_subset

from .models import IMAGE_SIZE, PATCH_SIZE

DATASET_ID = "ILSVRC/imagenet-1k"


def make_imagenet_datasets(
    subset_size: int,
    validation_size: int,
    *,
    microbatch_size: int,
    seed: int,
    crop_scale: tuple[float, float] | None = None,
) -> tuple[ImageNetBatches, ImageNetBatches]:
    """Plan fixed training and validation subsets of ImageNet-1k.

    By default, resize the entire source image to the I-JEPA input size.
    """
    subsets = _make_imagenet_splits(
        {"train": subset_size, "validation": validation_size},
        microbatch_size=microbatch_size,
        seed=seed,
        crop_scale=crop_scale,
    )
    return subsets["train"], subsets["validation"]


def make_imagenet_validation_dataset(
    validation_size: int, *, microbatch_size: int, seed: int
) -> ImageNetBatches:
    """Plan a held-out ImageNet subset with full-image resizing."""
    return _make_imagenet_splits(
        {"validation": validation_size},
        microbatch_size=microbatch_size,
        seed=seed,
        crop_scale=None,
    )["validation"]


def _make_imagenet_splits(
    sizes: dict[str, int],
    *,
    microbatch_size: int,
    seed: int,
    crop_scale: tuple[float, float] | None,
) -> dict[str, ImageNetBatches]:
    hub = HfApi(token=True)
    revision = hub.dataset_info(DATASET_ID).sha
    files = hub.list_repo_files(DATASET_ID, repo_type="dataset", revision=revision)

    subsets = {}
    for split, size in sizes.items():
        prefixes = (
            ("data/train-",) if split == "train" else ("data/validation-", "data/val-")
        )
        shards = [
            f"hf://datasets/{DATASET_ID}@{revision}/{name}"
            for name in files
            if name.startswith(prefixes) and name.endswith(".parquet")
        ]
        if not shards:
            raise RuntimeError(f"No ImageNet-1k {split} shards were found.")
        subset = plan_image_subset(shards, size, seed)
        print(
            f"Selected {size:,} {split} images from {len(subset)} shards at {revision}"
        )
        # shortcut: the shared stream also samples masks, split out RGB loading if it limits throughput.
        subsets[split] = ImageNetBatches(
            subset,
            microbatch_size=microbatch_size,
            image_size=IMAGE_SIZE,
            patch_size=PATCH_SIZE,
            seed=seed,
            crop_scale=crop_scale,
            context_scale=(0.85, 1.0),
            target_scale=(0.15, 0.2),
            target_aspect_ratio=(0.75, 1.5),
        )

    return subsets
