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

The I-JEPA RCDM gallery uses the same ImageNet access. It displays sampled
validation crops alongside patch-feature maps from Meta's ViT-H/14 target
encoder. The notebook fits one PCA per gallery and caches the 10.4 GB checkpoint
under `.cache/rcdm/`.

```sh
uv run --locked --package ijepa-rcdm jupyter lab apps/ijepa-rcdm/notebooks/image-net.ipynb
```

## Train an RGB decoder

Open the crop decoder notebook after authenticating with Hugging Face for
ImageNet-1k.

```sh
uv run --locked --package ijepa-rcdm jupyter lab apps/ijepa-rcdm/notebooks/train-rgb-decoder.ipynb
```

Set `subset_size` and `validation_size` in the notebook to choose the ImageNet
subsets. The notebook resizes each full image to 224 × 224, encodes all patches
with the frozen ViT-H/14 target encoder, then samples a patch-aligned square.
The decoder receives the selected tokens in row-major order and learns to
reconstruct the matching RGB crop. The default 7 × 7 token crops correspond to
98 × 98 pixels. The decoder uses eight Transformer blocks with width 768 and
12 attention heads. The notebook shows held-out reconstructions and saves the
decoder configuration with its weights.

After authenticating with Hugging Face for ImageNet-1k, run the decoder training
script from the repository root for full-image reconstruction.

```sh
uv run --locked --package ijepa-rcdm python apps/ijepa-rcdm/scripts/train-rgb-decoder.py
```

The script freezes Meta's ViT-H/14 target encoder and trains a transformer to
reconstruct the same 224 × 224 RGB crop from its 256 patch embeddings. The
decoder predicts pixels in `[0, 1]` and minimizes mean absolute pixel error.
The script shares the gallery's cached encoder checkpoint. Use
`--encoder-checkpoint` to point to another copy of the official checkpoint.

Use `--help` to see the subset, epoch, device, and batch settings. Reduce
`--microbatch-size` for a smaller GPU. Gradient accumulation preserves the
effective `--batch-size`. The script logs `train/loss` and `val/loss` under
`.cache/tensorboard/` and saves the decoder and optimizer states to
`apps/ijepa-rcdm/artifacts/`. Use
`ijepa_rcdm.models.RGBDecoder.from_checkpoint(checkpoint)` to restore either
the new decoder or an earlier checkpoint.

## Decode a masked face

```sh
uv run --locked --package ijepa-rcdm jupyter lab apps/ijepa-rcdm/notebooks/decode-masked-face.ipynb
```

The notebook opens the most recently saved RGB crop decoder. It masks a face
with a patch-aligned square, predicts the hidden features from visible context,
and pastes the decoded RGB crop into the image. A separate cell decodes the
same patch positions from the unmasked image's I-JEPA target-encoder features
and compares both reconstructions against the original crop.

## Complete a masked face with Sana RCDM

```sh
uv run --locked --package ijepa-rcdm jupyter lab apps/ijepa-rcdm/notebooks/decode-masked-face-rcdm.ipynb
```

Set `image_path` to your portrait and `mask_path` to a grayscale mask of the
same size. White pixels are replaced and black pixels are preserved. The mask
must fit in one patch-aligned square at the checkpoint's crop size. Leave
`mask_path` as `None` to use the square centered on `face_center`.

The notebook samples four completions from predicted features and four from
ground-truth features. Each pair starts from the same noise. By default it
opens the most recently saved `sana-rcdm-*.pt` checkpoint in
`apps/ijepa-rcdm/artifacts/` and runs 50 denoising steps per sample. Use
`sana_checkpoint` to choose another checkpoint and `condition_scale` to adjust
guidance.

## Fine-tune Sana on I-JEPA features

After authenticating for ImageNet-1k, open the Sana training notebook from the
repository root. After saving the checkpoint, the notebook plots the training
and validation flow loss and samples RGB crops for held-out ImageNet images.

```sh
uv sync --locked --all-packages
uv run --locked --package ijepa-rcdm jupyter lab apps/ijepa-rcdm/notebooks/train-sana-rcdm.ipynb
```

The command-line script uses the same training workflow.

```sh
uv run --locked --package ijepa-rcdm python apps/ijepa-rcdm/scripts/train-sana-rcdm.py
```

Training starts from Sana-600M at 512 pixels. The frozen I-JEPA context
encoder sees the patches outside a random square, and the predictor supplies
the row-major crop tokens. A trainable projection passes them into Sana's
cross-attention. The DC-AE encodes the matching RGB crop at Sana's native
resolution. Training updates the projection and Sana's caption and
cross-attention layers with the checkpoint's shifted flow-matching objective.
[Sana checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_600M_512px_diffusers)

Use `--help` to adjust the ImageNet subsets, effective batch size, and device.
TensorBoard records training and validation flow MSE under
`.cache/tensorboard/`. The script saves the updated layers and base checkpoint
reference under `apps/ijepa-rcdm/artifacts/`.

To sample from the saved weights, set `checkpoint_path` to your training output
and run this with `predicted_features` from the
[Sana RCDM face notebook](#complete-a-masked-face-with-sana-rcdm). The notebook
crop and checkpoint crop must match.

At each guided denoising step, Sana predicts the velocity twice using the same
noisy latent and timestep. The conditioned pass sees I-JEPA tokens. The
unconditioned pass masks out cross-attention conditioning entirely. The sampler
uses `v_uncond + condition_scale * (v_cond - v_uncond)` for the scheduler update.
`condition_scale=1.0` uses only the conditioned pass and `0.0` uses only the
unconditioned pass. The current checkpoints were fine-tuned with I-JEPA features
on every example, so the unconditioned path is an inference-time baseline.

```python
import torch
from ijepa_rcdm.sana import load_sana_rcdm, sample_sana_rgb

checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
model, vae, scheduler = load_sana_rcdm(
    checkpoint["sana_checkpoint"],
    crop_patches=checkpoint["crop_patches"],
    revision=checkpoint["sana_revision"],
)
model.load_trainable_state_dict(checkpoint["trainable"])
device = predicted_features.device
crops = sample_sana_rgb(
    model.to(device), vae.to(device), scheduler, predicted_features, condition_scale=2.0
)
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
