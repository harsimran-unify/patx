"""
Enhanced Scanned Text Extractor

Provides fast text extraction from PDFs with selectable text
with intelligent fallback detection and performance optimization.
"""

import logging
import time
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass

try:
    import fitz  # PyMuPDF
    PIMU_AVAILABLE = True
except ImportError:
    PIMU_AVAILABLE = False
    logging.warning("PyMuPDF not available for scanned text extraction")


@dataclass
class ScannedExtractionResult:
    """Result from scanned text extraction"""
    success: bool
    text_content: str
    pages_processed: int
    confidence: float
    metadata: Dict[str, Any]
    processing_time: float
    has_selectable_text: bool
    pdf_info: Dict[str, Any]

    # Additional properties for compatibility with manager expectations
    @property
    def total_pages(self) -> int:
        """Alias for pages_processed for compatibility"""
        return self.pages_processed

    @property
    def total_characters(self) -> int:
        """Get total characters from text_content"""
        return len(self.text_content) if self.text_content else 0

    @property
    def extraction_method(self) -> str:
        """Return extraction method"""
        return "scanned"

    @property
    def errors(self) -> List[str]:
        """Return errors list (empty for successful extraction)"""
        return [] if self.success else ["Scanned text extraction failed"]

    @property
    def text(self) -> str:
        """Alias for text_content for compatibility"""
        return self.text_content


class ScannedTextExtractor:
    """Enhanced scanned text extractor for PDFs with selectable text"""

    def __init__(self):
        """Initialize scanned text extractor"""
        self.logger = logging.getLogger("patx.fileManager.scanned")

        if not PIMU_AVAILABLE:
            self.logger.warning("PyMuPDF not available - scanned text extraction disabled")
            return

        self.logger.info("Scanned text extractor initialized")

    def extract_text(self, file_path: str) -> ScannedExtractionResult:
        """
        Extract text from PDF with selectable text.

        Args:
            file_path: Path to PDF file

        Returns:
            ScannedExtractionResult with detailed information
        """
        start_time = time.time()
        file_path = Path(file_path)

        try:
            if not PIMU_AVAILABLE:
                return ScannedExtractionResult(
                    success=False,
                    text_content="",
                    pages_processed=0,
                    confidence=0.0,
                    metadata={"error": "PyMuPDF not available"},
                    processing_time=0.0,
                    has_selectable_text=False,
                    pdf_info={}
                )

            if not file_path.exists():
                return ScannedExtractionResult(
                    success=False,
                    text_content="",
                    pages_processed=0,
                    confidence=0.0,
                    metadata={"error": f"File not found: {file_path}"},
                    processing_time=0.0,
                    has_selectable_text=False,
                    pdf_info={}
                )

            if file_path.suffix.lower() not in ['.pdf']:
                return ScannedExtractionResult(
                    success=False,
                    text_content="",
                    pages_processed=0,
                    confidence=0.0,
                    metadata={"error": f"Unsupported file type: {file_path.suffix}"},
                    processing_time=0.0,
                    has_selectable_text=False,
                    pdf_info={}
                )

            # Open and process PDF
            with fitz.open(str(file_path)) as doc:
                # Get basic PDF info
                pdf_info = {
                    "page_count": doc.page_count,
                    "metadata": doc.metadata or {},
                    "is_pdf": doc.is_pdf,
                    "pdf_version": getattr(doc, 'pdf_version', 'Unknown'),
                    "creation_date": doc.metadata.get('creationDate', ''),
                    "modification_date": doc.metadata.get('modDate', ''),
                    "creator": doc.metadata.get('creator', ''),
                    "producer": doc.metadata.get('producer', '')
                }

                # Extract text from all pages
                all_text = []
                text_quality_scores = []

                for page_num, page in enumerate(doc, 1):
                    try:
                        page_text = page.get_text()

                        if page_text.strip():
                            # Quality assessment for this page
                            quality_score = self._assess_text_quality(page_text)
                            text_quality_scores.append(quality_score)
                            all_text.append(page_text)
                        else:
                            text_quality_scores.append(0.0)
                            all_text.append("")  # Empty page

                    except Exception as e:
                        self.logger.warning(f"Failed to extract text from page {page_num}: {e}")
                        text_quality_scores.append(0.0)
                        all_text.append("")

                # Calculate overall confidence
                combined_text = '\n\n'.join(filter(None, all_text))
                confidence = self._calculate_overall_confidence(text_quality_scores, combined_text)

                # Determine if text is good enough
                has_selectable_text = confidence > 0.6 and len(combined_text.strip()) > 50

                processing_time = time.time() - start_time

                self.logger.info(
                    f"Scanned extraction: {file_path.name} "
                    f"({doc.page_count} pages, {processing_time:.2f}s, "
                    f"confidence: {confidence:.2f})"
                )

                return ScannedExtractionResult(
                    success=True,
                    text_content=combined_text,
                    pages_processed=doc.page_count,
                    confidence=confidence,
                    metadata={
                        "pdf_info": pdf_info,
                        "page_text_scores": text_quality_scores,
                        "avg_page_score": sum(text_quality_scores) / len(text_quality_scores) if text_quality_scores else 0,
                        "text_length": len(combined_text),
                        "word_count": len(combined_text.split()),
                        "has_selectable_text": has_selectable_text
                    },
                    processing_time=processing_time,
                    has_selectable_text=has_selectable_text,
                    pdf_info=pdf_info
                )

        except Exception as e:
            processing_time = time.time() - start_time
            self.logger.error(f"Scanned text extraction failed for {file_path.name}: {e}")

            return ScannedExtractionResult(
                success=False,
                text_content="",
                pages_processed=0,
                confidence=0.0,
                metadata={
                    "error": str(e),
                    "exception_type": type(e).__name__,
                    "processing_time": processing_time
                },
                processing_time=processing_time,
                has_selectable_text=False,
                pdf_info={}
            )

    def _assess_text_quality(self, text: str) -> float:
        """
        Assess quality of extracted text for confidence scoring.

        Args:
            text: Text content to assess

        Returns:
            Quality score between 0.0 and 1.0
        """
        if not text or not text.strip():
            return 0.0

        text = text.strip()

        # Basic quality indicators
        quality_score = 0.0

        # Length-based scoring
        if len(text) > 100:
            quality_score += 0.3
        elif len(text) > 20:
            quality_score += 0.2
        elif len(text) > 5:
            quality_score += 0.1

        # Word diversity (less likely to be garbage)
        words = text.split()
        unique_words = set(word.lower() for word in words if len(word) > 2)
        word_diversity = len(unique_words) / max(1, len(words))
        if word_diversity > 0.3:
            quality_score += 0.2
        elif word_diversity > 0.1:
            quality_score += 0.1

        # Sentence structure (presence of sentence-like patterns)
        if any(char in text for char in '.!?') and words.count('.') > 0:
            quality_score += 0.2

        # Medical content indicators (for medical documents)
        medical_terms = ['patient', 'diagnosis', 'treatment', 'prescription', 'doctor', 'hospital']
        found_medical_terms = sum(1 for term in medical_terms if term.lower() in text.lower())
        if found_medical_terms > 2:
            quality_score += 0.3

        # Noise detection (too many special characters)
        special_char_ratio = sum(1 for char in text if not char.isalnum() and char not in ' .,\n') / max(1, len(text))
        if special_char_ratio < 0.2:
            quality_score += 0.2
        elif special_char_ratio < 0.4:
            quality_score += 0.1

        return min(1.0, quality_score)

    def _calculate_overall_confidence(
        self,
        page_scores: List[float],
        combined_text: str
    ) -> float:
        """
        Calculate overall confidence for extracted text.

        Args:
            page_scores: List of quality scores per page
            combined_text: All text combined

        Returns:
            Overall confidence score (0.0 to 1.0)
        """
        if not page_scores:
            return 0.0

        # Base confidence from average page quality
        avg_page_score = sum(page_scores) / len(page_scores)

        # Adjust for text content quality
        text_adjustment = 0.0

        # Length bonus
        if len(combined_text) > 500:
            text_adjustment += 0.1
        elif len(combined_text) > 100:
            text_adjustment += 0.05

        # Consistency bonus (pages with similar quality)
        if len(page_scores) > 1:
            score_variance = max(page_scores) - min(page_scores)
            if score_variance < 0.3:
                text_adjustment += 0.1

        overall_confidence = avg_page_score + text_adjustment
        return min(1.0, overall_confidence)

    def extract_sample_text(self, file_path: str, sample_pages: int = 3) -> ScannedExtractionResult:
        """
        Extract text from sample pages for quick analysis.

        Args:
            file_path: Path to PDF file
            sample_pages: Number of pages to sample

        Returns:
            ScannedExtractionResult with sample data
        """
        if not PIMU_AVAILABLE:
            return ScannedExtractionResult(
                success=False,
                text_content="",
                pages_processed=0,
                confidence=0.0,
                metadata={"error": "PyMuPDF not available"},
                processing_time=0.0,
                has_selectable_text=False,
                pdf_info={}
            )

        try:
            start_time = time.time()
            file_path = Path(file_path)

            with fitz.open(str(file_path)) as doc:
                sample_text = []
                pages_to_sample = min(sample_pages, doc.page_count)

                for i in range(pages_to_sample):
                    try:
                        page_text = doc[i].get_text()
                        if page_text.strip():
                            sample_text.append(page_text)
                    except Exception as e:
                        self.logger.warning(f"Failed to extract sample page {i + 1}: {e}")
                        sample_text.append("")

                combined_sample = '\n\n'.join(filter(None, sample_text))
                processing_time = time.time() - start_time

                # Quick quality assessment
                confidence = self._assess_text_quality(combined_sample)
                has_selectable_text = confidence > 0.6

                return ScannedExtractionResult(
                    success=True,
                    text_content=combined_sample,
                    pages_processed=pages_to_sample,
                    confidence=confidence,
                    metadata={
                        "sample_pages": pages_to_sample,
                        "total_pages": doc.page_count,
                        "sampling_method": "sequential",
                        "has_selectable_text": has_selectable_text
                    },
                    processing_time=processing_time,
                    has_selectable_text=has_selectable_text,
                    pdf_info={
                        "page_count": doc.page_count,
                        "sampled_pages": pages_to_sample
                    }
                )

        except Exception as e:
            self.logger.error(f"Sample text extraction failed: {e}")
            return ScannedExtractionResult(
                success=False,
                text_content="",
                pages_processed=0,
                confidence=0.0,
                metadata={"error": str(e)},
                processing_time=0.0,
                has_selectable_text=False,
                pdf_info={}
            )

    def get_pdf_info(self, file_path: str) -> Optional[Dict[str, Any]]:
        """
        Get PDF information without extracting text.

        Args:
            file_path: Path to PDF file

        Returns:
            PDF information dictionary or None
        """
        if not PIMU_AVAILABLE:
            return None

        try:
            file_path = Path(file_path)
            if not file_path.exists() or file_path.suffix.lower() != '.pdf':
                return None

            with fitz.open(str(file_path)) as doc:
                return {
                    "page_count": doc.page_count,
                    "metadata": doc.metadata or {},
                    "is_pdf": doc.is_pdf,
                    "pdf_version": getattr(doc, 'pdf_version', 'Unknown'),
                    "file_size": file_path.stat().st_size,
                    "creation_date": doc.metadata.get('creationDate', ''),
                    "modification_date": doc.metadata.get('modDate', ''),
                    "creator": doc.metadata.get('creator', ''),
                    "producer": doc.metadata.get('producer', ''),
                    "encrypted": doc.is_encrypted
                }

        except Exception as e:
            self.logger.warning(f"Failed to get PDF info for {file_path}: {e}")
            return None

    def is_available(self) -> bool:
        """Check if scanned text extraction is available"""
        return PIMU_AVAILABLE

    def health_check(self) -> Dict[str, Any]:
        """Perform health check of scanned text extractor"""
        health_status = {
            "available": self.is_available(),
            "pymupdf_version": fitz.version if PIMU_AVAILABLE else None,
            "status": "healthy" if PIMU_AVAILABLE else "disabled"
        }

        if PIMU_AVAILABLE:
            try:
                # Test with a simple PDF creation
                test_text = "Health check test"
                test_result = fitz.open("test.pdf")
                page = test_result.new_page(width=595, height=842)  # A4 size
                page.insert_text(72, 72, test_text)  # 1 inch from corners
                test_bytes = test_result.save()
                test_result.close()
                health_status["test_result"] = "ok"
                health_status["can_create_pdf"] = True
            except Exception as e:
                health_status["test_result"] = "failed"
                health_status["test_error"] = str(e)
                health_status["can_create_pdf"] = False
                health_status["status"] = "degraded"

        return health_status