"""Expose the pack's root modules under a ThinkingLLM-specific name."""

from pathlib import Path

# Resolve our nodes package before any stray nodes.py in the pack root.
__path__.append(str(Path(__file__).resolve().parents[1]))
