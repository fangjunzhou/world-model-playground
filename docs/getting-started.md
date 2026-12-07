# Getting started

Use Python 3.12, selected by `.python-version`, and uv. Run the commands below
from the repository root.

## Optional Nix shell

With Nix flakes enabled, run `nix develop` to enter the development shell. If
you use nix-direnv, `direnv allow` loads the same shell.

The shell puts Hugging Face caches under `.cache/huggingface/` in the repository
root. Launch JupyterLab from this shell to use those cache paths.

## Install and run

```sh
uv sync --locked
uv run --locked python -m world_model_playground
```

`uv sync` creates `.venv` and installs the package in editable mode. The starter
module prints `Hello World!`.

## Workspace projects

Install `ijepa` from `apps/ijepa/` alongside the root package in the shared
environment.

```sh
uv sync --locked --all-packages
```

## Format, lint, and test

```sh
uv run --locked ruff format --check .
uv run --locked ruff check .
uv run --locked pytest
```

Run `uv run --locked ruff format .` to apply formatting.
