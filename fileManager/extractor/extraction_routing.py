"""
PatXtract Extraction Routing

Intelligently routes PDF documents to appropriate extraction methods based on
document characteristics such as text presence, image quality, and complexity.
"""

import logging
import json
import io
from pathlib import Path
from typing import Dict, Any, Optional
import fitz  # PyMuPDF
from PIL import Image
import numpy as np

from .ocr.model.paddleocr import PaddleOCRExtractor
from .ocr.model.tesseract import TesseractExtractor
from .scanned.scan import ScannedTextExtractor

logger = logging.getLogger(__name__)


class ExtractionRouter:
    """
    Intelligent routing system for document extraction methods.

    Analyzes PDF documents to determine the optimal extraction method:
    - Scanned text extraction for PDFs with selectable text
    - OCR extraction for image-based documents
    """

    def __init__(self, config_path: Optional[Path] = None):
        """
        Initialize extraction router.

        Args:
            config_path: Path to configuration file
        """
        if config_path and isinstance(config_path, str):
            config_path = Path(config_path)
        self.config = self._load_config(config_path)

        # Initialize extractors
        self.scanned_extractor = ScannedTextExtractor()
        self.ocr_extractor = None

        # Initialize OCR extractors based on config
        if self.config.get('ocr', {}).get('enable_paddleocr', True):
            try:
                # Configure PaddleOCR with table detection capabilities
                ocr_config = self.config.get('ocr', {}).copy()
                ocr_config['enable_table_detection'] = ocr_config.get('enable_table_extraction', False)

                self.ocr_extractor = PaddleOCRExtractor(ocr_config)

                if ocr_config.get('enable_table_detection', False):
                    logger.info("Enhanced PaddleOCR initialized with table-aware processing")
                else:
                    logger.info("PaddleOCR initialized (table detection disabled)")

            except ImportError:
                logger.warning("PaddleOCR not available, using fallback")

        # Fallback to Tesseract
        if self.ocr_extractor is None:
            try:
                self.ocr_extractor = TesseractExtractor(self.config.get('ocr', {}))
                logger.info("Tesseract initialized as OCR engine")
            except ImportError:
                logger.error("No OCR engine available")

        logger.info("Extraction Router initialized")

    def _load_config(self, config_path: Optional[Path]) -> Dict[str, Any]:
        """Load configuration from JSON file."""
        if config_path and config_path.exists():
            with open(config_path, 'r') as f:
                return json.load(f)

        # Default config
        return {
            "routing": {
                "min_text_length": 50,
                "min_text_confidence": 0.7,
                "image_quality_threshold": 0.3,
                "prefer_scanned_text": True
            },
            "ocr": {
                "enable_paddleocr": True,
                "enable_table_recognition": False,
                "enable_table_extraction": False,  # Master switch for table detection and processing
                "confidence_threshold": 60.0,
                "fallback_engines": ["tesseract"],
                "table_detection_confidence": 0.6,
                "table_processing_timeout": 15,
                "min_horizontal_lines": 3,
                "min_vertical_lines": 2,
                "min_intersections": 4
            }
        }

    def analyze_document(self, pdf_path: Path) -> Dict[str, Any]:
        """
        Analyze PDF document to determine extraction method.

        Args:
            pdf_path: Path to PDF file

        Returns:
            Dictionary with analysis results and recommended method
        """
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        analysis = {
            "file_path": str(pdf_path),
            "file_size": pdf_path.stat().st_size,
            "pages": [],
            "has_selectable_text": False,
            "recommended_method": None,
            "confidence": 0.0,
            "reason": ""
        }

        try:
            with fitz.open(pdf_path) as doc:
                analysis["total_pages"] = len(doc)
                total_text_length = 0
                pages_with_text = 0

                for page_num, page in enumerate(doc):
                    page_info = self._analyze_page(page, page_num + 1)
                    analysis["pages"].append(page_info)

                    if page_info["has_text"]:
                        analysis["has_selectable_text"] = True
                        pages_with_text += 1
                        total_text_length += page_info["text_length"]

                # Determine extraction method
                analysis = self._determine_extraction_method(
                    analysis,
                    total_text_length,
                    pages_with_text,
                    len(doc)
                )

        except Exception as e:
            logger.error(f"Error analyzing document {pdf_path}: {e}")
            analysis["recommended_method"] = "ocr"
            analysis["reason"] = f"Analysis failed, defaulting to OCR: {str(e)}"
            analysis["confidence"] = 0.5

        return analysis

    def _analyze_page(self, page, page_num: int) -> Dict[str, Any]:
        """Analyze individual page for text content and characteristics."""
        page_info = {
            "page_number": page_num,
            "has_text": False,
            "text_length": 0,
            "text_sample": "",
            "image_count": 0,
            "has_images": False
        }

        # Extract text
        text = page.get_text()
        if text.strip():
            page_info["has_text"] = True
            page_info["text_length"] = len(text.strip())
            page_info["text_sample"] = text[:200] + "..." if len(text) > 200 else text

        # Check for images
        image_list = page.get_images()
        page_info["image_count"] = len(image_list)
        page_info["has_images"] = len(image_list) > 0

        return page_info

    def _determine_extraction_method(self, analysis: Dict[str, Any],
                                    total_text_length: int,
                                    pages_with_text: int,
                                    total_pages: int) -> Dict[str, Any]:
        """Determine the optimal extraction method based on analysis."""
        routing_config = self.config.get('routing', {})
        min_text_length = routing_config.get('min_text_length', 50)
        prefer_scanned = routing_config.get('prefer_scanned_text', True)

        # Calculate text coverage
        text_coverage = pages_with_text / total_pages if total_pages > 0 else 0

        # Decision logic
        if analysis["has_selectable_text"] and total_text_length >= min_text_length:
            if prefer_scanned or text_coverage > 0.5:
                analysis["recommended_method"] = "scanned"
                analysis["confidence"] = 0.9
                analysis["reason"] = f"Document has {total_text_length} characters of selectable text across {pages_with_text}/{total_pages} pages"
            else:
                analysis["recommended_method"] = "scanned"
                analysis["confidence"] = 0.7
                analysis["reason"] = "Document has selectable text but mixed content"
        else:
            analysis["recommended_method"] = "ocr"
            analysis["confidence"] = 0.8
            if analysis["has_selectable_text"]:
                analysis["reason"] = f"Document has text but insufficient length ({total_text_length} chars), using OCR for better extraction"
            else:
                analysis["reason"] = "Document appears to be image-based, OCR required"

        return analysis

    def extract_text(self, pdf_path: Path, method: Optional[str] = None) -> Dict[str, Any]:
        """
        Extract text from PDF using recommended or specified method.

        Args:
            pdf_path: Path to PDF file
            method: Optional extraction method ('scanned', 'ocr', or None for auto-detect)

        Returns:
            Dictionary with extraction results
        """
        # Determine method
        if method is None:
            analysis = self.analyze_document(pdf_path)
            method = analysis["recommended_method"]
            logger.info(f"Auto-selected extraction method: {method}")
        else:
            logger.info(f"Using specified extraction method: {method}")

        # Perform extraction
        try:
            if method == "scanned":
                result = self.scanned_extractor.extract_text(pdf_path)
            elif method == "ocr":
                if self.ocr_extractor is None:
                    raise RuntimeError("OCR extractor not available")
                result = self._extract_ocr_from_pdf(pdf_path)
            else:
                raise ValueError(f"Unknown extraction method: {method}")

            # Add metadata
            if hasattr(result, '__dict__'):
                # Handle result object (like ScannedExtractionResult) - convert to expected dict format
                # Create extraction dict in expected format
                extraction_dict = {
                    "extraction_method": getattr(result, 'extraction_method', method),
                    "total_pages": getattr(result, 'total_pages', getattr(result, 'pages_processed', 0)),
                    "total_characters": getattr(result, 'total_characters', len(getattr(result, 'text_content', ''))),
                    "confidence": getattr(result, 'confidence', 0.0),
                    "processing_time": getattr(result, 'processing_time', 0.0),
                    "text": getattr(result, 'text', getattr(result, 'text_content', '')),
                    "success": getattr(result, 'success', False)
                }

                # Create result dict with proper structure
                result_dict = {
                    "extraction": extraction_dict,
                    "extraction_method": method,
                    "file_path": str(pdf_path)
                }
                result = result_dict
            else:
                # Handle dict result
                result["extraction_method"] = method
                result["file_path"] = str(pdf_path)

            return result

        except Exception as e:
            logger.error(f"Extraction failed with method {method}: {e}")
            return {
                "success": False,
                "error": str(e),
                "extraction_method": method,
                "file_path": str(pdf_path)
            }

    def _extract_ocr_from_pdf(self, pdf_path: Path) -> Dict[str, Any]:
        """
        Extract text from PDF using OCR by converting each page to image.

        Args:
            pdf_path: Path to PDF file

        Returns:
            Dictionary with extraction results
        """
        import time
        import tempfile
        from datetime import datetime

        start_time = time.time()

        try:
            with fitz.open(str(pdf_path)) as doc:
                all_text_parts = []
                all_confidences = []
                page_results = []
                table_info_results = []

                logger.info(f"Starting OCR extraction for {len(doc)} pages")

                for page_num, page in enumerate(doc):
                    try:
                        logger.debug(f"Processing page {page_num + 1}/{len(doc)}")

                        # Convert page to image
                        mat = fitz.Matrix(2.0, 2.0)  # Scale factor for better OCR quality
                        pix = page.get_pixmap(matrix=mat)
                        img_data = pix.tobytes("png")

                        # Create PIL Image from bytes
                        image = Image.open(io.BytesIO(img_data))
                        image = image.convert('RGB')

                        # Extract text using OCR
                        page_result = self.ocr_extractor.extract_text_from_image(image)

                        if page_result.get("success", False):
                            all_text_parts.append(page_result.get("text", ""))
                            all_confidences.append(page_result.get("confidence", 0))

                            page_info = {
                                "page_number": page_num + 1,
                                "text": page_result.get("text", ""),
                                "confidence": page_result.get("confidence", 0),
                                "success": True
                            }
                        else:
                            # Failed page
                            all_text_parts.append("")
                            all_confidences.append(0)

                            page_info = {
                                "page_number": page_num + 1,
                                "text": "",
                                "confidence": 0,
                                "success": False,
                                "error": page_result.get("error", "Unknown error")
                            }

                        # Add table detection info if available
                        if "table_detection" in page_result:
                            page_info["table_detection"] = page_result["table_detection"]
                            table_info_results.append(page_result["table_detection"])

                        page_results.append(page_info)

                        logger.debug(f"Page {page_num + 1} completed: "
                                   f"{len(page_info['text'])} chars, "
                                   f"{page_info['confidence']:.1f}% confidence")

                    except Exception as e:
                        logger.warning(f"Failed to process page {page_num + 1}: {e}")

                        all_text_parts.append("")
                        all_confidences.append(0)
                        page_results.append({
                            "page_number": page_num + 1,
                            "text": "",
                            "confidence": 0,
                            "success": False,
                            "error": str(e)
                        })

                # Combine all results
                combined_text = "\n\n".join(filter(None, all_text_parts))
                avg_confidence = np.mean(all_confidences) if all_confidences else 0.0
                processing_time = time.time() - start_time

                # Determine if any tables were found
                has_tables = any(result.get("has_table", False) for result in table_info_results)
                table_confidence = np.mean([result.get("confidence", 0)
                                         for result in table_info_results
                                         if result.get("has_table", False)]) if table_info_results else 0.0

                result = {
                    "success": True,
                    "text": combined_text,
                    "confidence": float(avg_confidence),
                    "processing_time": processing_time,
                    "total_pages": len(doc),
                    "total_characters": len(combined_text),
                    "page_results": page_results,
                    "extraction_method": "ocr",
                    "ocr_engine": "paddleocr",
                    "has_tables": has_tables,
                    "table_confidence": float(table_confidence),
                    "table_detection_results": table_info_results,
                    "successful_pages": sum(1 for p in page_results if p.get("success", False)),
                    "failed_pages": sum(1 for p in page_results if not p.get("success", False)),
                    "file_path": str(pdf_path),
                    "file_size": pdf_path.stat().st_size,
                    "processing_timestamp": datetime.now().isoformat()
                }

                logger.info(f"OCR extraction completed: {len(doc)} pages, "
                          f"{result['successful_pages']} successful, "
                          f"{result['failed_pages']} failed, "
                          f"{len(combined_text)} chars, "
                          f"{avg_confidence:.1f}% confidence, "
                          f"{processing_time:.2f}s")

                if has_tables:
                    logger.info(f"Tables detected in {len(table_info_results)} pages, "
                              f"average table confidence: {table_confidence:.1f}%")

                return result

        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"OCR extraction failed for {pdf_path}: {e}")

            return {
                "success": False,
                "text": "",
                "confidence": 0.0,
                "processing_time": processing_time,
                "total_pages": 0,
                "total_characters": 0,
                "extraction_method": "ocr",
                "ocr_engine": "paddleocr",
                "error": str(e),
                "file_path": str(pdf_path),
                "file_size": pdf_path.stat().st_size if pdf_path.exists() else 0,
                "processing_timestamp": datetime.now().isoformat()
            }

    def get_supported_methods(self) -> Dict[str, bool]:
        """
        Get information about supported extraction methods.

        Returns:
            Dictionary with method availability
        """
        paddleocr_available = isinstance(self.ocr_extractor, PaddleOCRExtractor) if self.ocr_extractor else False
        tesseract_available = isinstance(self.ocr_extractor, TesseractExtractor) if self.ocr_extractor else False
        table_detection_enabled = paddleocr_available and self.config.get('ocr', {}).get('enable_table_detection', False)

        return {
            "scanned": True,  # Always available with PyMuPDF
            "ocr": self.ocr_extractor is not None,
            "paddleocr": paddleocr_available,
            "tesseract": tesseract_available,
            "enhanced_ocr": paddleocr_available,
            "table_detection": table_detection_enabled,
            "table_aware_processing": table_detection_enabled
        }