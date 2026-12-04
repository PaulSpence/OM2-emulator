# Sphinx configuration for the ACCESS-OEm documentation.
import os
import sys

sys.path.insert(0, os.path.abspath("../../src"))

project = "ACCESS-OEm"
author = "ACCESS-OEm developers"
copyright = "2026, ACCESS-OEm developers"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
myst_heading_anchors = 3          # links to sections (page.md#a-heading) resolve
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}

# The API pages import the package without its heavy dependencies (no GPU or data needed to build the docs).
autodoc_mock_imports = ["torch", "numpy", "pandas", "xarray", "netCDF4", "lightning", "matplotlib", "scipy", "dask"]
autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "undoc-members": False, "show-inheritance": True}

html_theme = "furo"
html_title = "ACCESS-OEm"
html_static_path = []
html_theme_options = {
    "source_repository": "https://github.com/PaulSpence/OM2-emulator/",
    "source_branch": "setonix",
    "source_directory": "docs/src/",
}


# The docstrings in src/ are plain text laid out for reading in an editor (aligned tables of arguments), not
# reStructuredText: show them as written, in a preformatted block.
def _docstring_as_written(app, what, name, obj, options, lines):
    if any(line.strip() for line in lines):
        lines[:] = ["::", ""] + ["    " + line for line in lines] + [""]


def setup(app):
    app.connect("autodoc-process-docstring", _docstring_as_written)
