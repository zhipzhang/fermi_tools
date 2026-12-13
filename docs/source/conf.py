"""Sphinx configuration for ``fermi_tools`` documentation."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fermi_tools import __version__  # noqa: E402

project = "fermi-tools"
author = "fermi-tools contributors"
release = __version__
version = __version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx.ext.githubpages",
]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

autosummary_generate = False
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_mock_imports = [
    "fermitools",
    "gammapy",
    "fermipy",
    "astropy",
    "matplotlib",
    "yaml",
    "tomlkit",
]

html_theme = (
    "pydata_sphinx_theme"
    if importlib.util.find_spec("pydata_sphinx_theme")
    else "alabaster"
)
html_title = f"{project} {release}"
html_theme_options = (
    {
        "show_nav_level": 2,
        "navigation_depth": 3,
        "show_toc_level": 2,
        "navbar_align": "left",
        "secondary_sidebar_items": ["page-toc", "sourcelink"],
    }
    if html_theme == "pydata_sphinx_theme"
    else {}
)
html_static_path: list[str] = []
