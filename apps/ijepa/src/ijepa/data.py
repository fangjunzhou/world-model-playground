"""Stream and prepare ImageNet images and patch masks for I-JEPA."""

from collections.abc import Iterable, Iterator, Sequence
from contextlib import closing
from io import BytesIO
from math import exp, log, sqrt
from random import Random

import numpy as np
import torch
from fsspec import open as open_file
from PIL import Image
from pyarrow.parquet import ParquetFile
from torch import Tensor, nn
from torch.utils.data import IterableDataset, get_worker_info

type ShardRows = tuple[str, int]
type MaskedBatch = tuple[Tensor, Tensor, Tensor]


def plan_image_subset(
    paths: Sequence[str], subset_size: int, seed: int
) -> list[ShardRows]:
    """Select seeded Parquet shard prefixes using footer row counts.

    :param paths: Local paths or Hugging Face URLs pinned to a dataset revision.
    :param subset_size: Number of images to select.
    :param seed: Seed for the order of the shards.
    :return: Shard paths paired with the number of selected rows from each.
    """
    if subset_size <= 0:
        raise ValueError("subset_size must be positive.")
    ordered_paths = sorted(paths)
    Random(seed).shuffle(ordered_paths)
    min_shards = min(16, len(ordered_paths), subset_size)
    sources = []
    available = 0
    for path in ordered_paths:
        with (
            open_file(path, "rb", token=True) as stream,
            closing(ParquetFile(stream)) as shard,
        ):
            row_count = shard.metadata.num_rows
        if row_count:
            sources.append((path, row_count))
            available += row_count
        if len(sources) >= min_shards and available >= subset_size:
            break
    if available < subset_size:
        raise ValueError(
            f"The Parquet shards have {available:,} rows for a subset of {subset_size:,} images."
        )

    subset = []
    remaining = subset_size
    for index, (path, row_count) in enumerate(sources):
        available -= row_count
        quota, extra = divmod(remaining, len(sources) - index)
        # Take extra rows here if the later shards cannot fill the subset.
        count = min(row_count, max(quota + bool(extra), remaining - available))
        subset.append((path, count))
        remaining -= count
    return subset


def sample_masks(
    grid_size: int,
    batch_size: int,
    block_size: tuple[int, int],
    rng: Random,
    *,
    context_size: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Sample four target blocks per image and exclude them from the context.

    :param grid_size: Number of patches along either side of an image.
    :param batch_size: Number of images in the batch.
    :param block_size: Target block height and width in patches.
    :param rng: Random generator used to place target blocks.
    :param context_size: Side length of a randomly placed square context block.
        Defaults to the entire grid before excluding targets.
    :return: Row-major context and target patch indices.
    """
    block_height, block_width = block_size
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if not (0 < block_height <= grid_size and 0 < block_width <= grid_size):
        raise ValueError("Target block height and width must fit the patch grid.")
    if context_size is not None and not 0 < context_size <= grid_size:
        raise ValueError("The context block must fit the patch grid.")

    grid = torch.arange(grid_size**2).reshape(grid_size, grid_size)
    contexts = []
    targets = []
    for _ in range(batch_size):
        visible = torch.ones_like(grid, dtype=torch.bool)
        if context_size is not None:
            top = rng.randrange(grid_size - context_size + 1)
            left = rng.randrange(grid_size - context_size + 1)
            visible.fill_(False)
            visible[top : top + context_size, left : left + context_size] = True
        blocks = []
        for _ in range(4):
            top = rng.randrange(grid_size - block_height + 1)
            left = rng.randrange(grid_size - block_width + 1)
            rows = slice(top, top + block_height)
            columns = slice(left, left + block_width)
            blocks.append(grid[rows, columns].flatten())
            visible[rows, columns] = False
        contexts.append(grid[visible])
        targets.append(torch.stack(blocks))

    # Attention batches need the same number of context tokens in each image.
    context_count = min(indices.numel() for indices in contexts)
    if context_count == 0:
        raise ValueError("Target blocks cover an entire image. Use smaller blocks.")
    return torch.stack([indices[:context_count] for indices in contexts]), torch.stack(
        targets
    )


def _resized_crop(
    image: Image.Image, image_size: int, crop_scale: tuple[float, float], rng: Random
) -> Image.Image:
    width, height = image.size
    for _ in range(10):
        area = width * height * rng.uniform(*crop_scale)
        aspect = exp(rng.uniform(log(3 / 4), log(4 / 3)))
        crop_width = round(sqrt(area * aspect))
        crop_height = round(sqrt(area / aspect))
        if 0 < crop_width <= width and 0 < crop_height <= height:
            left = rng.randrange(width - crop_width + 1)
            top = rng.randrange(height - crop_height + 1)
            break
    else:
        crop_width = min(width, round(height * 4 / 3))
        crop_height = min(height, round(width / (3 / 4)))
        left = (width - crop_width) // 2
        top = (height - crop_height) // 2
    box = (left, top, left + crop_width, top + crop_height)
    return image.resize((image_size, image_size), Image.Resampling.BILINEAR, box=box)


class ImageNetBatches(IterableDataset[MaskedBatch]):
    """Decode and mask CPU microbatches from a fixed Parquet subset.

    :param subset: Shard paths and prefix row counts from :func:`plan_image_subset`.
    :param microbatch_size: Maximum number of images yielded together.
    :param image_size: Square crop width and height in pixels.
    :param patch_size: Patch width and height in pixels.
    :param seed: Seed for shuffling, cropping, and masking.
    :param crop_scale: Range of fractions of the original area to crop. Use
        ``None`` to resize each full image.
    :param context_scale: Range of fractions of the patch grid in the context block.
    :param target_scale: Range of fractions of the patch grid in each target block.
    :param target_aspect_ratio: Range of height-to-width ratios for target blocks.
    """

    def __init__(
        self,
        subset: Sequence[ShardRows],
        *,
        microbatch_size: int,
        image_size: int,
        patch_size: int,
        seed: int,
        crop_scale: tuple[float, float] | None,
        context_scale: tuple[float, float],
        target_scale: tuple[float, float],
        target_aspect_ratio: tuple[float, float],
    ) -> None:
        if microbatch_size <= 0:
            raise ValueError("microbatch_size must be positive.")
        if image_size <= 0 or patch_size <= 0 or image_size % patch_size:
            raise ValueError("image_size must be a positive multiple of patch_size.")
        self._subset = tuple(subset)
        self._microbatch_size = microbatch_size
        self._image_size = image_size
        self._grid_size = image_size // patch_size
        self._seed = seed
        self._crop_scale = crop_scale
        self._context_scale = context_scale
        self._target_scale = target_scale
        self._target_aspect_ratio = target_aspect_ratio
        self._epoch = torch.zeros((), dtype=torch.long).share_memory_()

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch before iterating, including in persistent workers."""
        self._epoch.fill_(epoch)

    def __iter__(self) -> Iterator[MaskedBatch]:
        epoch = int(self._epoch.item())
        shards = list(self._subset)
        Random(self._seed + epoch).shuffle(shards)
        worker = get_worker_info()
        if worker is not None:
            shards = shards[worker.id :: worker.num_workers]
        for path, remaining in shards:
            rng = Random(f"{self._seed}:{epoch}:{path}")
            with (
                open_file(path, "rb", token=True) as stream,
                closing(ParquetFile(stream)) as shard,
            ):
                groups = shard.iter_batches(
                    batch_size=min(self._microbatch_size, remaining),
                    columns=["image"],
                    use_threads=False,
                )
                for group in groups:
                    rows = group.column("image").slice(0, remaining).to_pylist()
                    rng.shuffle(rows)
                    yield self._prepare_batch([row["bytes"] for row in rows], rng)
                    remaining -= len(rows)
                    if not remaining:
                        break
            if remaining:
                raise RuntimeError(
                    f"Parquet shard {path} is missing {remaining:,} rows."
                )

    def _prepare_batch(self, rows: list[bytes], rng: Random) -> MaskedBatch:
        pixels = []
        for row in rows:
            with Image.open(BytesIO(row)) as source:
                image = source.convert("RGB")
                if self._crop_scale is None:
                    size = (self._image_size, self._image_size)
                    image = image.resize(size, Image.Resampling.BILINEAR)
                else:
                    image = _resized_crop(
                        image, self._image_size, self._crop_scale, rng
                    )
                pixels.append(np.asarray(image))
        images = torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2)
        grid_size = self._grid_size
        area = int(grid_size**2 * rng.uniform(*self._target_scale))
        aspect = rng.uniform(*self._target_aspect_ratio)
        target_size = (round(sqrt(area * aspect)), round(sqrt(area / aspect)))
        context_size = round(grid_size * sqrt(rng.uniform(*self._context_scale)))
        context, targets = sample_masks(
            grid_size, len(rows), target_size, rng, context_size=context_size
        )
        return images, context, targets


class ImageNetNormalize(nn.Module):
    """Convert uint8 RGB microbatches to normalized float32 ImageNet inputs."""

    mean: Tensor
    std: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1))

    def forward(self, images: Tensor) -> Tensor:
        """Normalize a channel-first image batch on the buffer device."""
        return (
            images.to(dtype=torch.float32, copy=True)
            .div_(255)
            .sub_(self.mean)
            .div_(self.std)
        )


def accumulation_batches(
    batches: Iterable[MaskedBatch], batch_size: int
) -> Iterator[tuple[MaskedBatch, bool]]:
    """Split microbatches where an effective batch ends and flag that boundary."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    remaining = batch_size
    for images, context, targets in batches:
        start = 0
        while start < len(images):
            count = min(remaining, len(images) - start)
            end = start + count
            remaining -= count
            yield (
                (images[start:end], context[start:end], targets[start:end]),
                remaining == 0,
            )
            if not remaining:
                remaining = batch_size
            start = end
