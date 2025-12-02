"""
PatXtract File Manager

Main orchestration layer for processing PDF documents through the extraction pipeline.
Coordinates between extraction routing, OCR/scanned text extraction, and provides
comprehensive metadata handling.
"""

import logging
import time
import json
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime

from ..extractor.extraction_routing import ExtractionRouter

logger = logging.getLogger(__name__)


class FileManager:
    """
    Main file manager for PatXtract system.

    Orchestrates the complete document processing pipeline:
    1. Document intake and validation
    2. Intelligent extraction method routing
    3. Text extraction (OCR or scanned)
    4. Metadata enrichment
    5. Result formatting and output
    """

    def __init__(self, config_path: Optional[Path] = None):
        """
        Initialize file manager.

        Args:
            config_path: Optional path to configuration file
        """
        self.extraction_router = ExtractionRouter(config_path)
        self.processing_stats = {
            "total_documents": 0,
            "successful_extractions": 0,
            "failed_extractions": 0,
            "total_processing_time": 0.0
        }

        logger.info("File Manager initialized")

    def process_pdf(self, pdf_path: Path,
                   method: Optional[str] = None,
                   include_analysis: bool = False) -> Dict[str, Any]:
        """
        Process a single PDF file through the complete pipeline.

        Args:
            pdf_path: Path to PDF file
            method: Optional extraction method ('scanned', 'ocr', or None for auto-detect)
            include_analysis: Whether to include document analysis in results

        Returns:
            Comprehensive result dictionary with extracted text and metadata
        """
        if not pdf_path.exists():
            return self._create_error_result(str(pdf_path), "File not found", None)

        start_time = time.time()
        logger.info(f"Starting processing for: {pdf_path}")

        # Initialize result structure
        result = {
            "success": False,
            "file_path": str(pdf_path),
            "file_name": pdf_path.name,
            "file_size": pdf_path.stat().st_size,
            "processing_timestamp": datetime.now().isoformat(),
            "processing_method": method,
            "include_analysis": include_analysis,
            "analysis": None,
            "extraction": None,
            "metadata": {},
            "processing_time": 0.0,
            "errors": []
        }

        try:
            # Step 1: Document Analysis (if requested)
            if include_analysis:
                logger.info("Performing document analysis...")
                result["analysis"] = self.extraction_router.analyze_document(pdf_path)

                # Use analysis to determine method if not specified
                if method is None and result["analysis"].get("recommended_method"):
                    method = result["analysis"]["recommended_method"]
                    logger.info(f"Analysis recommends extraction method: {method}")
                    logger.info(f"Method selected: {method} (from analysis)")

            # Step 2: Text Extraction
            logger.info(f"Extracting text using method: {method}")
            extraction_result = self.extraction_router.extract_text(pdf_path, method)
            result["extraction"] = extraction_result

            # Step 3: Metadata Enrichment
            result["metadata"] = self._enrich_metadata(pdf_path, extraction_result, result["analysis"])

            # Step 4: Success determination
            if hasattr(extraction_result, '__dict__'):
                # Handle object result (like ScannedExtractionResult)
                result["success"] = getattr(extraction_result, 'success', False)
                errors = getattr(extraction_result, 'errors', []) if hasattr(extraction_result, 'errors') else []
            else:
                # Handle dict result
                result["success"] = extraction_result.get("success", False)
                errors = extraction_result.get("errors", [])

            if result["success"]:
                logger.info(f"Successfully processed: {pdf_path}")
            else:
                logger.warning(f"Processing completed with issues: {pdf_path}")
                if "errors" not in result:
                    result["errors"] = []
                result["errors"].extend(errors)

        except Exception as e:
            error_msg = f"Unexpected error during processing: {str(e)}"
            logger.error(error_msg)
            result["errors"].append(error_msg)

        # Calculate processing time
        result["processing_time"] = time.time() - start_time

        # Update statistics
        self._update_stats(result)

        return result

    def process_multiple_pdfs(self, pdf_paths: List[Path],
                             method: Optional[str] = None,
                             include_analysis: bool = False) -> Dict[str, Any]:
        """
        Process multiple PDF files.

        Args:
            pdf_paths: List of paths to PDF files
            method: Optional extraction method for all files
            include_analysis: Whether to include document analysis

        Returns:
            Batch processing results
        """
        batch_start_time = time.time()
        logger.info(f"Starting batch processing of {len(pdf_paths)} files")

        batch_result = {
            "batch_id": f"batch_{int(batch_start_time)}",
            "total_files": len(pdf_paths),
            "successful_files": 0,
            "failed_files": 0,
            "total_processing_time": 0.0,
            "results": [],
            "summary": {}
        }

        for pdf_path in pdf_paths:
            result = self.process_pdf(pdf_path, method, include_analysis)
            batch_result["results"].append(result)

            if result["success"]:
                batch_result["successful_files"] += 1
            else:
                batch_result["failed_files"] += 1

        # Calculate batch statistics
        batch_result["total_processing_time"] = time.time() - batch_start_time
        batch_result["summary"] = self._generate_batch_summary(batch_result["results"])

        logger.info(f"Batch processing completed: {batch_result['successful_files']}/{batch_result['total_files']} successful")

        return batch_result

    def process_multiple_pdfs_parallel(self, pdf_paths: List[Path],
                                    method: Optional[str] = None,
                                    include_analysis: bool = False,
                                    max_workers: Optional[int] = None) -> Dict[str, Any]:
        """
        Process multiple PDF files in parallel for improved performance.

        Args:
            pdf_paths: List of paths to PDF files
            method: Optional extraction method for all files
            include_analysis: Whether to include document analysis
            max_workers: Maximum number of parallel workers (default: CPU count)

        Returns:
            Parallel batch processing results
        """
        import concurrent.futures
        import os
        from datetime import datetime

        batch_start_time = time.time()

        # Determine optimal worker count
        if max_workers is None:
            max_workers = min(os.cpu_count(), len(pdf_paths), 4)  # Cap at 4 for resource efficiency

        logger.info(f"Starting parallel batch processing of {len(pdf_paths)} files with {max_workers} workers")

        batch_result = {
            "batch_id": f"parallel_batch_{int(batch_start_time)}",
            "total_files": len(pdf_paths),
            "successful_files": 0,
            "failed_files": 0,
            "total_processing_time": 0.0,
            "parallel_workers": max_workers,
            "processing_mode": "parallel",
            "results": [],
            "worker_stats": {},
            "summary": {}
        }

        try:
            # Process files in parallel
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                # Submit all tasks
                future_to_path = {
                    executor.submit(self.process_pdf, pdf_path, method, include_analysis): pdf_path
                    for pdf_path in pdf_paths
                }

                # Collect results as they complete
                completed_count = 0
                for future in concurrent.futures.as_completed(future_to_path):
                    pdf_path = future_to_path[future]
                    try:
                        result = future.result(timeout=300)  # 5 minute timeout per file
                        batch_result["results"].append(result)
                        completed_count += 1

                        if result["success"]:
                            batch_result["successful_files"] += 1
                        else:
                            batch_result["failed_files"] += 1

                        # Log progress
                        if completed_count % max(1, len(pdf_paths) // 10) == 0:
                            logger.info(f"Completed {completed_count}/{len(pdf_paths)} files "
                                        f"({completed_count/len(pdf_paths)*100:.1f}%)")

                    except concurrent.futures.TimeoutError:
                        logger.error(f"Timeout processing file: {pdf_path}")
                        batch_result["failed_files"] += 1
                        batch_result["results"].append(self._create_timeout_result(pdf_path))

                    except Exception as e:
                        logger.error(f"Error processing file {pdf_path}: {str(e)}")
                        batch_result["failed_files"] += 1
                        batch_result["results"].append(self._create_error_result(str(pdf_path), str(e), None))

        except Exception as e:
            logger.error(f"Parallel processing failed: {str(e)}")
            # Fallback to sequential processing
            logger.info("Falling back to sequential processing...")
            return self.process_multiple_pdfs(pdf_paths, method, include_analysis)

        # Calculate batch statistics
        batch_result["total_processing_time"] = time.time() - batch_start_time
        batch_result["summary"] = self._generate_batch_summary(batch_result["results"])

        # Calculate parallel processing statistics
        batch_result["worker_stats"] = self._calculate_parallel_stats(batch_result)

        logger.info(f"Parallel batch processing completed: "
                   f"{batch_result['successful_files']}/{batch_result['total_files']} successful "
                   f"in {batch_result['total_processing_time']:.2f}s "
                   f"({batch_result['parallel_workers']} workers)")

        return batch_result

    def _create_timeout_result(self, pdf_path: Path) -> Dict[str, Any]:
        """Create a timeout result for a file."""
        return {
            "success": False,
            "file_path": str(pdf_path),
            "file_name": pdf_path.name,
            "processing_timestamp": datetime.now().isoformat(),
            "processing_time": 300.0,  # 5 minutes
            "errors": ["Processing timeout - exceeded 5 minutes"],
            "analysis": None,
            "extraction": None,
            "metadata": {}
        }

    def _calculate_parallel_stats(self, batch_result: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate parallel processing statistics."""
        try:
            total_time = batch_result["total_processing_time"]
            successful_files = batch_result["successful_files"]
            workers = batch_result["parallel_workers"]
            total_files = batch_result["total_files"]

            if total_time > 0 and successful_files > 0:
                avg_time_per_file = total_time / successful_files
                throughput = successful_files / total_time
                speedup_estimate = min(workers * 0.8, workers)  # Account for overhead

                return {
                    "average_time_per_file": round(avg_time_per_file, 2),
                    "throughput_files_per_second": round(throughput, 3),
                    "estimated_speedup": round(speedup_estimate, 1),
                    "parallel_efficiency": round((throughput / workers) * 100, 1) if workers > 0 else 0,
                    "total_worker_seconds": round(total_time * workers, 1),
                    "wall_clock_seconds": round(total_time, 2)
                }
            else:
                return {
                    "average_time_per_file": 0.0,
                    "throughput_files_per_second": 0.0,
                    "estimated_speedup": 1.0,
                    "parallel_efficiency": 0.0,
                    "total_worker_seconds": 0.0,
                    "wall_clock_seconds": total_time
                }

        except Exception as e:
            logger.warning(f"Failed to calculate parallel stats: {str(e)}")
            return {
                "average_time_per_file": 0.0,
                "throughput_files_per_second": 0.0,
                "estimated_speedup": 1.0,
                "parallel_efficiency": 0.0,
                "total_worker_seconds": 0.0,
                "wall_clock_seconds": batch_result.get("total_processing_time", 0.0)
            }

    def process_with_load_balancing(self, pdf_paths: List[Path],
                                   method: Optional[str] = None,
                                   include_analysis: bool = False,
                                   chunk_size: Optional[int] = None) -> Dict[str, Any]:
        """
        Process multiple PDFs with load balancing for optimal resource utilization.

        Args:
            pdf_paths: List of paths to PDF files
            method: Optional extraction method for all files
            include_analysis: Whether to include document analysis
            chunk_size: Size of chunks for load balancing (default: auto-calculate)

        Returns:
            Load-balanced batch processing results
        """
        import concurrent.futures
        import os
        from datetime import datetime

        batch_start_time = time.time()

        # Calculate optimal chunk size
        if chunk_size is None:
            chunk_size = max(1, len(pdf_paths) // (os.cpu_count() * 2))

        chunks = [pdf_paths[i:i + chunk_size] for i in range(0, len(pdf_paths), chunk_size)]

        logger.info(f"Starting load-balanced processing of {len(pdf_paths)} files "
                   f"in {len(chunks)} chunks (chunk size: {chunk_size})")

        batch_result = {
            "batch_id": f"load_balanced_{int(batch_start_time)}",
            "total_files": len(pdf_paths),
            "successful_files": 0,
            "failed_files": 0,
            "total_processing_time": 0.0,
            "processing_mode": "load_balanced_parallel",
            "chunk_count": len(chunks),
            "chunk_size": chunk_size,
            "results": [],
            "summary": {}
        }

        try:
            with concurrent.futures.ProcessPoolExecutor(max_workers=min(len(chunks), os.cpu_count())) as executor:
                # Submit chunk processing tasks
                chunk_futures = [
                    executor.submit(self._process_chunk, chunk, method, include_analysis)
                    for chunk in chunks
                ]

                # Collect chunk results
                all_results = []
                for future in concurrent.futures.as_completed(chunk_futures):
                    try:
                        chunk_results = future.result(timeout=600)  # 10 minute timeout per chunk
                        all_results.extend(chunk_results)
                    except Exception as e:
                        logger.error(f"Error processing chunk: {str(e)}")

                # Count successes and failures
                for result in all_results:
                    batch_result["results"].append(result)
                    if result.get("success", False):
                        batch_result["successful_files"] += 1
                    else:
                        batch_result["failed_files"] += 1

        except Exception as e:
            logger.error(f"Load-balanced processing failed: {str(e)}")
            # Fallback to sequential processing
            logger.info("Falling back to sequential processing...")
            return self.process_multiple_pdfs(pdf_paths, method, include_analysis)

        # Calculate batch statistics
        batch_result["total_processing_time"] = time.time() - batch_start_time
        batch_result["summary"] = self._generate_batch_summary(batch_result["results"])

        logger.info(f"Load-balanced processing completed: "
                   f"{batch_result['successful_files']}/{batch_result['total_files']} successful "
                   f"in {batch_result['total_processing_time']:.2f}s "
                   f"({batch_result['chunk_count']} chunks)")

        return batch_result

    def _process_chunk(self, chunk: List[Path], method: Optional[str],
                        include_analysis: bool) -> List[Dict[str, Any]]:
        """Process a chunk of PDF files."""
        chunk_results = []
        for pdf_path in chunk:
            result = self.process_pdf(pdf_path, method, include_analysis)
            chunk_results.append(result)
        return chunk_results

    def _enrich_metadata(self, pdf_path: Path, extraction_result: Dict[str, Any],
                        analysis_result: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Enrich result with additional metadata."""
        metadata = {
            "file_info": {
                "path": str(pdf_path),
                "name": pdf_path.name,
                "extension": pdf_path.suffix.lower(),
                "size_bytes": pdf_path.stat().st_size,
                "size_mb": round(pdf_path.stat().st_size / (1024 * 1024), 2),
                "modified_time": datetime.fromtimestamp(pdf_path.stat().st_mtime).isoformat()
            },
            "extraction_info": {
                "method_used": getattr(extraction_result, 'extraction_method', "unknown") if hasattr(extraction_result, '__dict__') else extraction_result.get("extraction_method", "unknown"),
                "processing_time": getattr(extraction_result, 'processing_time', 0.0) if hasattr(extraction_result, '__dict__') else extraction_result.get("processing_time", 0.0),
                "total_pages": getattr(extraction_result, 'total_pages', 0) if hasattr(extraction_result, '__dict__') else extraction_result.get("total_pages", 0),
                "total_characters": getattr(extraction_result, 'total_characters', 0) if hasattr(extraction_result, '__dict__') else extraction_result.get("total_characters", 0)
            }
        }

        # Add analysis metadata if available
        if analysis_result:
            metadata["analysis_info"] = {
                "recommended_method": analysis_result.get("recommended_method"),
                "confidence": analysis_result.get("confidence", 0.0),
                "reason": analysis_result.get("reason", ""),
                "has_selectable_text": analysis_result.get("has_selectable_text", False)
            }

        # Add performance metrics
        total_chars = getattr(extraction_result, 'total_characters', 0) if hasattr(extraction_result, '__dict__') else extraction_result.get("total_characters", 0)
        processing_time = getattr(extraction_result, 'processing_time', 0) if hasattr(extraction_result, '__dict__') else extraction_result.get("processing_time", 0)

        if total_chars > 0 and processing_time > 0:
            chars_per_second = total_chars / processing_time
            metadata["performance"] = {
                "characters_per_second": round(chars_per_second, 2),
                "processing_efficiency": "high" if chars_per_second > 1000 else "medium" if chars_per_second > 500 else "low"
            }

        return metadata

    def _update_stats(self, result: Dict[str, Any]):
        """Update processing statistics."""
        self.processing_stats["total_documents"] += 1
        self.processing_stats["total_processing_time"] += result["processing_time"]

        if result["success"]:
            self.processing_stats["successful_extractions"] += 1
        else:
            self.processing_stats["failed_extractions"] += 1

    def _generate_batch_summary(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate summary statistics for batch processing."""
        total_chars = sum(r.get("extraction", {}).get("total_characters", 0) for r in results if r.get("success"))
        total_pages = sum(r.get("extraction", {}).get("total_pages", 0) for r in results if r.get("success"))
        avg_processing_time = sum(r.get("processing_time", 0) for r in results) / len(results) if results else 0

        method_counts = {}
        for result in results:
            method = result.get("extraction", {}).get("extraction_method", "unknown")
            method_counts[method] = method_counts.get(method, 0) + 1

        return {
            "total_characters_extracted": total_chars,
            "total_pages_processed": total_pages,
            "average_processing_time_seconds": round(avg_processing_time, 2),
            "extraction_methods_used": method_counts,
            "success_rate": round(len([r for r in results if r.get("success")]) / len(results) * 100, 2) if results else 0
        }

    def _create_error_result(self, file_path: str, error_message: str,
                           processing_time: Optional[float]) -> Dict[str, Any]:
        """Create a standardized error result."""
        return {
            "success": False,
            "file_path": file_path,
            "processing_timestamp": datetime.now().isoformat(),
            "processing_time": processing_time or 0.0,
            "errors": [error_message],
            "analysis": None,
            "extraction": None,
            "metadata": {}
        }

    def get_processing_stats(self) -> Dict[str, Any]:
        """Get current processing statistics."""
        return self.processing_stats.copy()

    def reset_stats(self):
        """Reset processing statistics."""
        self.processing_stats = {
            "total_documents": 0,
            "successful_extractions": 0,
            "failed_extractions": 0,
            "total_processing_time": 0.0
        }

    def get_supported_methods(self) -> Dict[str, bool]:
        """Get information about supported extraction methods."""
        return self.extraction_router.get_supported_methods()

    def export_results(self, results: Dict[str, Any], output_path: Path) -> bool:
        """
        Export processing results to JSON file.

        Args:
            results: Results dictionary to export
            output_path: Path for output JSON file

        Returns:
            True if export successful, False otherwise
        """
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)

            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False, default=str)

            logger.info(f"Results exported to: {output_path}")
            return True

        except Exception as e:
            logger.error(f"Error exporting results to {output_path}: {e}")
            return False

    def get_text_summary(self, result: Dict[str, Any]) -> str:
        """
        Generate a text summary of processing results.

        Args:
            result: Processing result dictionary

        Returns:
            Formatted text summary
        """
        if not result.get("success"):
            return f"❌ Processing failed for {result.get('file_name', 'unknown file')}\nErrors: {', '.join(result.get('errors', []))}"

        extraction = result.get("extraction", {})
        metadata = result.get("metadata", {})

        summary_lines = [
            f"✅ Successfully processed: {result.get('file_name', 'unknown file')}",
            f"📄 Pages: {extraction.get('total_pages', 0)}",
            f"📝 Characters: {extraction.get('total_characters', 0):,}",
            f"⏱️  Processing time: {result.get('processing_time', 0):.2f} seconds",
            f"🔧 Method: {extraction.get('extraction_method', 'unknown')}",
            f"📊 File size: {metadata.get('file_info', {}).get('size_mb', 0):.2f} MB"
        ]

        # Add performance info if available
        performance = metadata.get("performance", {})
        if performance:
            summary_lines.append(f"⚡ Speed: {performance.get('characters_per_second', 0):,.0f} chars/sec")

        return "\n".join(summary_lines)