"""Repo-root conftest: put the repo root on sys.path so `src.*` and `tests.*`
import cleanly under pytest from any CWD."""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
for p in (ROOT, os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)
