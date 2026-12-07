"""Run the starter module or launch the documentation preview."""

import os
import sys


def main() -> None:
    """Run the starter module."""
    print("Hello World!")


def docs() -> None:
    """Run the live documentation server and forward its CLI arguments."""
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "sphinx_autobuild",
            "-W",
            "--watch",
            "src/world_model_playground",
            "--ignore",
            "docs/_generated",
            "--ignore",
            "**/__pycache__/*",
            "docs",
            "docs/_build/html",
            *sys.argv[1:],
        ],
    )


if __name__ == "__main__":
    main()
