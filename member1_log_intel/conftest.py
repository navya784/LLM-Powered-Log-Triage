"""Lets `pytest` find the package when run from the repository root (no install needed)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
