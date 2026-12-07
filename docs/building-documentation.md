# Build the documentation

## Preview locally

From the repository root, run the live preview.

```sh
uv run --locked docs
```

Open <http://127.0.0.1:8000>. Sphinx rebuilds when guides or package source
change. Pass `--port` to choose another port.

## Build static HTML

```sh
uv run --locked sphinx-build -W -b html docs docs/_build/html
```

Open `docs/_build/html/index.html`. Each build regenerates the
[API reference](api-reference.md) under `docs/_generated/api/` from the Python
package and its docstrings.
