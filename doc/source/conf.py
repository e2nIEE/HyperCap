# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys
import sphinx_rtd_theme
# NumPy 2.0 backward compatibility hack
import numpy as np
if not hasattr(np, 'Inf'):
    np.Inf = np.inf
    np.NaN = np.nan
    np.Infinity = np.inf
# End of hack
sys.path.insert(0, os.path.abspath('../../src'))

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'HyperCap'
copyright = '2026, Florian Hirschmann, Erik Prade, Carl Ritzenhoff'
author = 'Florian Hirschmann, Erik Prade, Carl Ritzenhoff'
release = '0.1.0'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html #general-configuration
autodoc_mock_imports = ["dhnx", 
                        "osmnx", 
                        "src",
                        "CoolProp",
                        "oemof", 
                        "districtheatingsim",
                        "contextily"
                        ]
extensions = ["sphinx.ext.autodoc",
              "sphinx.ext.autosummary",
              "sphinx.ext.napoleon",
              "nbsphinx",
              "sphinx.ext.mathjax",
              "sphinx_math_dollar",
              "sphinx.ext.todo"]

templates_path = ['_templates']
html_static_path = ['_static']
html_css_files = ['css/custom.css']
exclude_patterns = []

# -- nbsphinx options ----------------------------------------------------------
# Tutorial notebooks run real SCIP solves during the docs build; give each
# cell plenty of time instead of the 30 s default (a slow notebook would
# otherwise abort the whole docs build with a timeout error).
nbsphinx_timeout = 600

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html #options-for-html-output

html_theme = "sphinx_rtd_theme"
add_module_names = False
autodoc_member_order = "bysource"
autosummary_generate = True
todo_include_todos = False
