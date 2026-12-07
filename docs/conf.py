"""Configure the World Model Playground documentation site."""

from pathlib import Path

from sphinx.application import Sphinx
from sphinx.ext import apidoc

project = "World Model Playground"
html_theme = "furo"
extensions = ["myst_parser", "sphinx.ext.autodoc"]
myst_heading_anchors = 3
exclude_patterns = ["_build"]
autodoc_default_options = {"members": True}
autodoc_member_order = "bysource"


def generate_api(app: Sphinx) -> None:
    """Regenerate the package's API pages before Sphinx reads them."""
    docs_dir = Path(app.srcdir)
    apidoc.main(
        [
            "--force",
            "--remove-old",
            "--separate",
            "--no-toc",
            "--suffix=md",
            f"--templatedir={docs_dir / '_templates' / 'apidoc'}",
            "--output-dir",
            str(docs_dir / "_generated" / "api"),
            str(docs_dir.parent / "src" / "world_model_playground"),
        ]
    )


def setup(app: Sphinx) -> None:
    """Register API generation for static builds and live previews."""
    app.connect("builder-inited", generate_api)
