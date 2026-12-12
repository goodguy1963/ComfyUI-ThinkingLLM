"""Resolve node imports only from the shipped nodes directory."""

from pathlib import Path

__path__ = [str(Path(__file__).resolve().parents[2] / "nodes")]
