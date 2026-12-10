# I-JEPA

## Install

Install `ijepa` from `apps/ijepa/` alongside the root package in the shared
environment. Run the commands in this guide from the repository root.

```sh
uv sync --locked --all-packages
```

Launch JupyterLab from the [optional Nix shell](getting-started.md#optional-nix-shell)
to use the repository-local Hugging Face caches.

## I-JEPA notebook

```sh
uv run --locked --package ijepa jupyter lab apps/ijepa/notebooks/ijepa.ipynb
```

The notebook starts with a visualization of the fixed 2D sine-cosine patch
embeddings and diagrams of the encoder, predictor, and shared transformer
block. A single-image walkthrough masks the center and visualizes the untrained
predictor's embeddings. The pretraining example runs on synthetic images by
default. Set `use_imagenet = True` to fetch a training batch after signing in to
Hugging Face with ImageNet-1k access.

## ImageNet training notebook

Request access to the [ImageNet-1k dataset](https://huggingface.co/datasets/ILSVRC/imagenet-1k),
then authenticate and open the notebook from the repository root.

```sh
uv run --locked --package ijepa hf auth login
uv run --locked --package ijepa jupyter lab apps/ijepa/notebooks/train.ipynb
```

The first code cell selects CUDA when available and CPU otherwise. Edit
`device` there to choose a specific device such as `torch.device("cuda:1")`.

Set `subset_size` to choose the number of ImageNet-1k training images. The
data cell selects a fixed subset using Parquet row counts. During training,
four workers stream separate shards and decode, crop, and mask CPU microbatches.
They prefetch two microbatches each and stay active across epochs. The notebook
uses pinned memory for CUDA transfers and accumulates gradients across worker
boundaries. Each epoch uses `subset_size // batch_size` optimizer steps.
Set `num_workers` in the configuration cell to tune prefetching. A value of `0`
loads data in the notebook process.

The notebook uses the paper's 224-pixel ViT-H/14 setup with a 12-layer predictor
of width 384. Set `epochs` for the training duration and `microbatch_size` for
the notebook's device. Gradient accumulation preserves the effective batch
size. The original run distributed 128 images per GPU across 16 A100 GPUs. [I-JEPA paper](https://arxiv.org/pdf/2301.08243) · [Training configuration](https://github.com/facebookresearch/ijepa/blob/main/configs/in1k_vith14_ep300.yaml)

With `warmup_epochs` above zero, AdamW warms up the learning rate from `1e-4`
to `1e-3` before decaying it to `1e-6` on a cosine schedule. Appendix A uses 15
warmup epochs. Weight decay and EMA momentum increase linearly from `0.04` to
`0.4` and from `0.996` to `1.0`, respectively. Each image uses one square context
block and four rectangular targets. [Appendix A](https://arxiv.org/pdf/2301.08243#page=12)

After training, run **Save checkpoint** to write a timestamped `.pt` file to
`apps/ijepa/artifacts/`. It contains the online encoder, predictor, EMA target
encoder, optimizer state, and completed step count. Git ignores the directory.

Open the TensorBoard cell before training to watch `train/loss` in the Scalars
tab, alongside learning rate, weight decay, and EMA momentum. At the end of
each epoch, `val/loss` reports the mean squared L2 prediction loss on the
held-out validation split at the current optimizer step. The validation pass
uses the same crops and masks each epoch and defaults to all 50,000 images.
Set `validation_size` to evaluate a fixed subset. Each run writes its events
under `.cache/tensorboard/` relative to the notebook kernel's working directory.

Use **Open TensorBoard** if the inline view is blank. For a remote kernel,
forward the port printed by the cell before opening the link. In VS Code Remote
SSH, use **Forward a Port** in the **Ports** view.

## ImageNet training script

After authenticating with Hugging Face, run the script from the repository root.

```sh
uv run --locked --package ijepa python apps/ijepa/scripts/train.py
```

The script uses the notebook's model, training subset, validation split, and
schedule. It prefers `cuda:3` when at least four GPUs are visible. With fewer
GPUs, it selects the current CUDA device or CPU. Override the choice with
`--device`, or run with `--help` to see the data, batch, and epoch settings.

The completed run saves a checkpoint in `apps/ijepa/artifacts/`. To view the
training and validation loss, start TensorBoard in another terminal.

```sh
uv run --locked --package ijepa tensorboard --logdir .cache/tensorboard
```

## ImageNet exploration notebook

Use this notebook for ImageNet-1k label statistics and the validation gallery.
It requires a Hugging Face account with ImageNet-1k access.

```sh
uv run --locked --package ijepa jupyter lab apps/ijepa/notebooks/image-net.ipynb
```

## Encode and predict image patches

`ViTEncoder` accepts a batch of channel-first images at the configured square
resolution. It returns one feature vector per patch in row-major order. Pass
the visible patch indices for each image to encode an I-JEPA context.
`ViTPredictor` takes that context, its patch indices, and the patch indices for
one target block per image. It returns a prediction for each target patch in
the encoder's feature space. Reuse the context for each additional block.

Start Python with `uv run --locked --package ijepa python` to try the example.

```python
import torch
from ijepa.model import ViTEncoder, ViTPredictor

encoder = ViTEncoder(image_size=32, patch_size=8, embed_dim=64, depth=2, num_heads=4)
images = torch.randn(2, 3, 32, 32)
patches = encoder(images)  # (2, 16, 64)
visible = torch.tensor([[0, 1, 4], [1, 2, 5]])
context = encoder(images, patch_indices=visible)  # (2, 3, 64)

predictor = ViTPredictor(
    encoder.num_patches, embed_dim=64, predictor_embed_dim=32, depth=2, num_heads=4
)
target_indices = torch.tensor([[2, 3], [9, 10]])
predicted = predictor(context, visible, target_indices)  # (2, 2, 64)
```

## Train on a batch

Create the EMA target after placing the online encoder on the training device.
Pass the training step disjoint context and target patches. Target indices have
shape `(batch, target_blocks, target_patches)`. The step updates the online
encoder and predictor, then averages the target encoder with the updated weights.

Using the tensors and models above, add a block dimension to train with one
target block per image.

```python
from itertools import chain

from ijepa.ema import EMA
from ijepa.train import train_step

ema = EMA(encoder, momentum=0.996)
optimizer = torch.optim.AdamW(
    chain(encoder.parameters(), predictor.parameters()), lr=1e-3
)
loss = train_step(ema, predictor, optimizer, images, visible, target_indices[:, None])
```

## Run the tests

```sh
uv run --locked --all-packages pytest
```
