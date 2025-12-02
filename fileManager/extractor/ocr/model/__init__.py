"""
PatXtract OCR Models Module

OCR engine implementations.
"""

from .tesseract import TesseractExtractor
from .paddleocr import PaddleOCRExtractor

__all__ = ['TesseractExtractor', 'PaddleOCRExtractor']