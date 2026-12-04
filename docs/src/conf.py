# Sphinx configuration for the ACCESS-OEm documentation.
import re
import sys
from pathlib import Path

from sphinx.util import logging

SRC = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(SRC))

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
autodoc_mock_imports = ["torch", "numpy", "pandas", "xarray", "netCDF4", "lightning", "matplotlib", "scipy", "dask",
                        "pyearthtools"]
# Annotations such as xr.Dataset | xr.DataArray are evaluated on import: let the mocked classes take |.
from sphinx.ext.autodoc.mock import _MockObject
_MockObject.__or__ = _MockObject.__ror__ = lambda self, other: self
autodoc_member_order = "bysource"
autodoc_typehints = "none"      # resolving hints through the mocked torch classes loops forever
autodoc_default_options = {"members": True, "undoc-members": False, "show-inheritance": True}

html_theme = "furo"
html_title = "ACCESS-OEm"
html_static_path = []
html_theme_options = {
    "source_repository": "https://github.com/COSIMA/OM2-emulator/",
    "source_branch": "main",
    "source_directory": "docs/src/",
}


# The docstrings in src/ are plain text laid out for reading in an editor (aligned tables of arguments), not
# reStructuredText: show them as written, in a preformatted block.
def _docstring_as_written(app, what, name, obj, options, lines):
    if any(line.strip() for line in lines):
        lines[:] = ["::", ""] + ["    " + line for line in lines] + [""]


# As Oceananigans' checkdocs: every module of src/ must be on an API page (an automodule directive), and every
# automodule must name a module that exists. A miss is a warning, which -W (docs/Makefile) makes the build fail on.
def _check_modules(app):
    log = logging.getLogger(__name__)
    modules = {".".join(p.relative_to(SRC).with_suffix("").parts) for p in SRC.rglob("*.py") if p.name != "__init__.py"}
    documented = set()
    for page in Path(app.srcdir).rglob("*.md"):
        documented |= set(re.findall(r"^\.\. automodule:: (\S+)", page.read_text(), re.M))
    for name in sorted(modules - documented):
        log.warning(f"module {name} (src/) is on no API page: add it to appendix/library.md")
    for name in sorted(documented - modules):
        log.warning(f"automodule {name}: no such module in src/")


def setup(app):
    app.connect("autodoc-process-docstring", _docstring_as_written)
    app.connect("builder-inited", _check_modules)
