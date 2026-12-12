"""Data utilities: deterministic synthetic declarations and file loading."""

from fraud_detector.data.io import load_frame, save_frame
from fraud_detector.data.synthetic import generate_declarations

__all__ = ["generate_declarations", "load_frame", "save_frame"]
