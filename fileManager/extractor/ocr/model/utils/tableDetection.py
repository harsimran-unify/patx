"""
Fast Table Detector

Uses OpenCV line detection for ultra-fast table presence identification.
Runs in 10-20ms per page to determine if SLANet table processing should be triggered.
"""

import logging
import cv2
import numpy as np
from typing import Dict, Any, Tuple, Optional
from pathlib import Path

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

logger = logging.getLogger(__name__)


class FastTableDetector:
    """
    Ultra-fast table presence detector using OpenCV line detection.

    Detects horizontal and vertical lines to identify table grid structures
    without running expensive table structure models.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize fast table detector.

        Args:
            config: Configuration dictionary with detection parameters
        """
        if not PIL_AVAILABLE:
            raise ImportError("PIL (Pillow) is required for FastTableDetector")

        self.config = config or {}

        # Detection parameters
        self.config.setdefault('min_horizontal_lines', 3)
        self.config.setdefault('min_vertical_lines', 2)
        self.config.setdefault('min_intersections', 4)
        self.config.setdefault('line_detection_threshold', 50)
        self.config.setdefault('min_line_length', 50)
        self.config.setdefault('max_line_gap', 10)

        # Performance optimization
        self.config.setdefault('resize_max_dimension', 1000)  # Resize for faster processing
        self.config.setdefault('gaussian_blur_kernel', (3, 3))

        logger.info("Fast Table Detector initialized with OpenCV line detection")

    def detect_table_presence(self, image_path: Path) -> Dict[str, Any]:
        """
        Detect if image contains table structures.

        Args:
            image_path: Path to image file

        Returns:
            Dictionary with detection results and confidence
        """
        start_time = cv2.getTickCount()

        result = {
            "has_table": False,
            "confidence": 0.0,
            "horizontal_lines": 0,
            "vertical_lines": 0,
            "intersections": 0,
            "processing_time": 0.0,
            "image_size": None,
            "detection_method": "opencv_line_detection",
            "reason": ""
        }

        try:
            if not image_path.exists():
                result["reason"] = f"Image file not found: {image_path}"
                return result

            # Load and preprocess image
            image, original_size = self._load_and_preprocess(image_path)
            result["image_size"] = original_size

            # Detect lines
            horizontal_lines = self._detect_horizontal_lines(image)
            vertical_lines = self._detect_vertical_lines(image)

            result["horizontal_lines"] = len(horizontal_lines)
            result["vertical_lines"] = len(vertical_lines)

            # Calculate intersections
            intersections = self._count_intersections(horizontal_lines, vertical_lines)
            result["intersections"] = intersections

            # Make decision
            has_table, confidence, reason = self._make_table_decision(
                len(horizontal_lines), len(vertical_lines), intersections
            )

            result["has_table"] = has_table
            result["confidence"] = confidence
            result["reason"] = reason

        except Exception as e:
            logger.error(f"❌ Table detection failed: {e}")
            result["reason"] = f"Detection error: {str(e)}"

        finally:
            # Calculate processing time
            processing_time = (cv2.getTickCount() - start_time) / cv2.getTickFrequency() * 1000
            result["processing_time"] = processing_time

            logger.debug(f"Table detection: {result['has_table']} ({result['confidence']:.1%}) "
                        f"in {processing_time:.1f}ms")

        return result

    def _load_and_preprocess(self, image_path: Path) -> Tuple[np.ndarray, Tuple[int, int]]:
        """Load and preprocess image for line detection."""
        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")

        original_size = (image.shape[1], image.shape[0])  # (width, height)

        # Resize for performance if needed
        max_dim = self.config['resize_max_dimension']
        if max(image.shape) > max_dim:
            scale = max_dim / max(image.shape)
            new_width = int(image.shape[1] * scale)
            new_height = int(image.shape[0] * scale)
            image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, self.config['gaussian_blur_kernel'], 0)

        # Apply adaptive threshold for better line detection
        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )

        # Invert colors (lines should be white on black)
        binary = cv2.bitwise_not(binary)

        return binary, original_size

    def _detect_horizontal_lines(self, image: np.ndarray) -> np.ndarray:
        """Detect horizontal lines using morphological operations."""
        # Create horizontal kernel
        horizontal_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (self.config['min_line_length'], 1)
        )

        # Apply morphological operations
        horizontal = cv2.morphologyEx(image, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)

        # Find lines using HoughLinesP as backup method
        lines = cv2.HoughLinesP(
            horizontal,
            rho=1,
            theta=np.pi/180,
            threshold=self.config['line_detection_threshold'],
            minLineLength=self.config['min_line_length'],
            maxLineGap=self.config['max_line_gap']
        )

        if lines is None:
            return np.array([])

        # Filter for nearly horizontal lines (angle within 15 degrees)
        horizontal_lines = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if abs(y2 - y1) < 20:  # Nearly horizontal
                horizontal_lines.append([x1, y1, x2, y2])

        return np.array(horizontal_lines) if horizontal_lines else np.array([])

    def _detect_vertical_lines(self, image: np.ndarray) -> np.ndarray:
        """Detect vertical lines using morphological operations."""
        # Create vertical kernel
        vertical_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (1, self.config['min_line_length'])
        )

        # Apply morphological operations
        vertical = cv2.morphologyEx(image, cv2.MORPH_OPEN, vertical_kernel, iterations=2)

        # Find lines using HoughLinesP
        lines = cv2.HoughLinesP(
            vertical,
            rho=1,
            theta=np.pi/180,
            threshold=self.config['line_detection_threshold'],
            minLineLength=self.config['min_line_length'],
            maxLineGap=self.config['max_line_gap']
        )

        if lines is None:
            return np.array([])

        # Filter for nearly vertical lines (angle within 15 degrees)
        vertical_lines = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if abs(x2 - x1) < 20:  # Nearly vertical
                vertical_lines.append([x1, y1, x2, y2])

        return np.array(vertical_lines) if vertical_lines else np.array([])

    def _count_intersections(self, horizontal_lines: np.ndarray,
                           vertical_lines: np.ndarray) -> int:
        """Count intersections between horizontal and vertical lines."""
        if len(horizontal_lines) == 0 or len(vertical_lines) == 0:
            return 0

        intersections = 0
        tolerance = 10  # Pixels tolerance for intersection

        for h_line in horizontal_lines:
            x1_h, y1_h, x2_h, y2_h = h_line

            for v_line in vertical_lines:
                x1_v, y1_v, x2_v, y2_v = v_line

                # Check if lines intersect
                # Simple bounding box intersection check
                if (min(x1_h, x2_h) - tolerance <= x1_v <= max(x1_h, x2_h) + tolerance and
                    min(y1_v, y2_v) - tolerance <= y1_h <= max(y1_v, y2_v) + tolerance):
                    intersections += 1

        return intersections

    def _make_table_decision(self, horizontal_count: int, vertical_count: int,
                           intersections: int) -> Tuple[bool, float, str]:
        """Make final decision about table presence."""
        min_h = self.config['min_horizontal_lines']
        min_v = self.config['min_vertical_lines']
        min_i = self.config['min_intersections']

        # Calculate confidence based on how well criteria are met
        h_score = min(horizontal_count / min_h, 2.0) / 2.0  # Cap at 1.0, weight 50%
        v_score = min(vertical_count / min_v, 2.0) / 2.0   # Cap at 1.0, weight 30%
        i_score = min(intersections / min_i, 2.0) / 2.0    # Cap at 1.0, weight 20%

        confidence = (h_score * 0.5 + v_score * 0.3 + i_score * 0.2)

        # Make decision
        if (horizontal_count >= min_h and
            vertical_count >= min_v and
            intersections >= min_i):

            reason = f"Table detected: {horizontal_count}H, {vertical_count}V, {intersections} intersections"
            return True, confidence, reason

        else:
            reason = (f"No table: {horizontal_count}/{min_h}H, "
                     f"{vertical_count}/{min_v}V, {intersections}/{min_i} intersections")
            return False, confidence, reason

    def batch_detect(self, image_paths: list[Path]) -> list[Dict[str, Any]]:
        """
        Detect table presence in multiple images.

        Args:
            image_paths: List of image file paths

        Returns:
            List of detection results
        """
        results = []
        for image_path in image_paths:
            result = self.detect_table_presence(image_path)
            results.append(result)

        return results

    def extract_table_structure(self, image_path: Path) -> Dict[str, Any]:
        """
        Extract detailed table structure including cell boundaries.

        Args:
            image_path: Path to image file

        Returns:
            Dictionary with table structure information
        """
        start_time = cv2.getTickCount()

        result = {
            "has_structured_table": False,
            "table_confidence": 0.0,
            "rows": 0,
            "cols": 0,
            "cell_count": 0,
            "cell_boundaries": [],
            "table_boundary": None,
            "processing_time": 0.0,
            "extraction_method": "enhanced_line_detection",
            "quality_score": 0.0
        }

        try:
            if not image_path.exists():
                result["error"] = f"Image file not found: {image_path}"
                return result

            # Load and preprocess image
            image, original_size = self._load_and_preprocess(image_path)

            # Detect table structure
            horizontal_lines = self._detect_horizontal_lines(image)
            vertical_lines = self._detect_vertical_lines(image)

            if len(horizontal_lines) >= self.config['min_horizontal_lines'] and \
               len(vertical_lines) >= self.config['min_vertical_lines']:

                # Extract detailed structure
                structure_info = self._analyze_table_structure(
                    horizontal_lines, vertical_lines, image
                )

                result.update(structure_info)
                result["has_structured_table"] = True

            else:
                result["reason"] = f"Insufficient lines: {len(horizontal_lines)}H, {len(vertical_lines)}V"

        except Exception as e:
            logger.error(f"❌ Table structure extraction failed: {e}")
            result["error"] = f"Extraction error: {str(e)}"

        finally:
            # Calculate processing time
            processing_time = (cv2.getTickCount() - start_time) / cv2.getTickFrequency() * 1000
            result["processing_time"] = processing_time

            logger.debug(f"Table structure extraction: {result['has_structured_table']} "
                        f"({result.get('table_confidence', 0.0):.1%}) "
                        f"in {processing_time:.1f}ms")

        return result

    def _analyze_table_structure(self, horizontal_lines: np.ndarray,
                                vertical_lines: np.ndarray,
                                image: np.ndarray) -> Dict[str, Any]:
        """
        Analyze table structure to extract rows, columns, and cells.

        Args:
            horizontal_lines: Array of horizontal line coordinates
            vertical_lines: Array of vertical line coordinates
            image: Processed binary image

        Returns:
            Dictionary with detailed table structure
        """
        try:
            # Sort lines by position
            h_lines_sorted = sorted(horizontal_lines, key=lambda x: x[1])  # Sort by Y coordinate
            v_lines_sorted = sorted(vertical_lines, key=lambda x: x[0])  # Sort by X coordinate

            # Extract grid structure
            grid_structure = self._extract_table_grid(h_lines_sorted, v_lines_sorted)

            # Calculate table quality metrics
            quality_metrics = self._calculate_table_quality_metrics(
                grid_structure, image.shape
            )

            # Generate cell boundaries
            cell_boundaries = self._generate_cell_boundaries(grid_structure)

            return {
                "table_confidence": min(quality_metrics['confidence'], 100.0),
                "rows": len(grid_structure['rows']),
                "cols": len(grid_structure['cols']),
                "cell_count": len(cell_boundaries),
                "cell_boundaries": cell_boundaries,
                "table_boundary": grid_structure['boundary'],
                "quality_score": quality_metrics['overall_score'],
                "grid_structure": grid_structure
            }

        except Exception as e:
            logger.error(f"Table structure analysis failed: {str(e)}")
            return {
                "table_confidence": 0.0,
                "rows": 0,
                "cols": 0,
                "cell_count": 0,
                "cell_boundaries": [],
                "table_boundary": None,
                "quality_score": 0.0,
                "error": str(e)
            }

    def _extract_table_grid(self, horizontal_lines: list, vertical_lines: list) -> Dict[str, Any]:
        """
        Extract table grid structure from line intersections.

        Args:
            horizontal_lines: List of horizontal line coordinates
            vertical_lines: List of vertical line coordinates

        Returns:
            Dictionary with grid structure information
        """
        # Group lines by position
        row_positions = sorted(list(set([line[1] for line in horizontal_lines])))
        col_positions = sorted(list(set([line[0] for line in vertical_lines])))

        # Create grid structure
        grid = {
            "rows": row_positions,
            "cols": col_positions,
            "intersections": [],
            "boundary": None
        }

        # Find intersections
        for row_y in row_positions:
            for col_x in col_positions:
                # Check if there's an intersection near this point
                intersection_found = False
                for h_line in horizontal_lines:
                    if abs(h_line[1] - row_y) < 5:  # Tolerance for intersection
                        for v_line in vertical_lines:
                            if abs(v_line[0] - col_x) < 5:
                                # Check if lines actually intersect
                                if (min(h_line[0], h_line[2]) <= col_x <= max(h_line[0], h_line[2]) and
                                    min(v_line[1], v_line[3]) <= row_y <= max(v_line[1], v_line[3])):
                                    grid["intersections"].append({"x": col_x, "y": row_y})
                                    intersection_found = True
                                    break
                        if intersection_found:
                            break

        # Calculate table boundary
        if grid["intersections"]:
            x_coords = [pt["x"] for pt in grid["intersections"]]
            y_coords = [pt["y"] for pt in grid["intersections"]]

            margin = 10  # Add margin around detected grid
            grid["boundary"] = {
                "x_min": max(0, min(x_coords) - margin),
                "y_min": max(0, min(y_coords) - margin),
                "x_max": max(x_coords) + margin,
                "y_max": max(y_coords) + margin
            }

        return grid

    def _calculate_table_quality_metrics(self, grid_structure: Dict[str, Any],
                                       image_shape: tuple) -> Dict[str, Any]:
        """
        Calculate quality metrics for detected table structure.

        Args:
            grid_structure: Extracted grid structure
            image_shape: Shape of the original image (height, width)

        Returns:
            Dictionary with quality metrics
        """
        try:
            metrics = {
                "confidence": 0.0,
                "overall_score": 0.0,
                "grid_regularity": 0.0,
                "line_completeness": 0.0,
                "intersection_density": 0.0
            }

            rows = len(grid_structure.get("rows", []))
            cols = len(grid_structure.get("cols", []))
            intersections = len(grid_structure.get("intersections", []))

            if rows == 0 or cols == 0:
                return metrics

            # Calculate expected intersections for complete grid
            expected_intersections = (rows - 1) * (cols - 1) if rows > 1 and cols > 1 else 0
            actual_intersections = intersections

            # Grid regularity (how well intersections form a grid)
            if expected_intersections > 0:
                intersection_ratio = min(actual_intersections / expected_intersections, 1.0)
                metrics["grid_regularity"] = intersection_ratio * 100
            else:
                metrics["grid_regularity"] = 50 if rows >= 2 and cols >= 2 else 0

            # Line completeness (balance between horizontal and vertical lines)
            line_balance = min(rows, cols) / max(rows, cols) if max(rows, cols) > 0 else 0
            metrics["line_completeness"] = line_balance * 100

            # Intersection density (adequate number of intersections)
            density_score = min(intersections / 9, 1.0) * 100  # Expect at least 3x3 grid
            metrics["intersection_density"] = density_score

            # Overall confidence (weighted average)
            weights = {
                "grid_regularity": 0.4,
                "line_completeness": 0.3,
                "intersection_density": 0.3
            }

            for metric, weight in weights.items():
                metrics["confidence"] += metrics[metric] * weight

            # Overall quality score
            metrics["overall_score"] = metrics["confidence"]

            return metrics

        except Exception as e:
            logger.error(f"Quality metrics calculation failed: {str(e)}")
            return {
                "confidence": 0.0,
                "overall_score": 0.0,
                "grid_regularity": 0.0,
                "line_completeness": 0.0,
                "intersection_density": 0.0
            }

    def _generate_cell_boundaries(self, grid_structure: Dict[str, Any]) -> list:
        """
        Generate cell boundaries from grid structure.

        Args:
            grid_structure: Extracted grid structure

        Returns:
            List of cell boundary rectangles
        """
        cells = []
        rows = grid_structure.get("rows", [])
        cols = grid_structure.get("cols", [])

        if len(rows) < 2 or len(cols) < 2:
            return cells

        # Sort positions
        rows_sorted = sorted(rows)
        cols_sorted = sorted(cols)

        # Generate cells
        for i in range(len(rows_sorted) - 1):
            for j in range(len(cols_sorted) - 1):
                cell = {
                    "row": i,
                    "col": j,
                    "x1": cols_sorted[j],
                    "y1": rows_sorted[i],
                    "x2": cols_sorted[j + 1],
                    "y2": rows_sorted[i + 1],
                    "width": cols_sorted[j + 1] - cols_sorted[j],
                    "height": rows_sorted[i + 1] - rows_sorted[i]
                }
                cells.append(cell)

        return cells

    def enhanced_table_detection_with_ocr(self, image_path: Path,
                                         ocr_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Enhanced table detection that combines visual detection with OCR text analysis.

        Args:
            image_path: Path to image file
            ocr_result: OCR result with text and confidence information

        Returns:
            Enhanced table detection result
        """
        # Get basic table detection
        visual_result = self.detect_table_presence(image_path)

        # Enhance with OCR analysis
        ocr_enhanced = self._enhance_with_ocr_analysis(visual_result, ocr_result)

        # Get detailed structure if table detected
        if ocr_enhanced.get("has_table", False):
            structure_result = self.extract_table_structure(image_path)
            ocr_enhanced.update(structure_result)

        return ocr_enhanced

    def _enhance_with_ocr_analysis(self, visual_result: Dict[str, Any],
                                   ocr_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Enhance table detection with OCR text analysis.

        Args:
            visual_result: Result from visual table detection
            ocr_result: OCR processing result

        Returns:
            Enhanced table detection result
        """
        enhanced_result = visual_result.copy()

        try:
            # Analyze OCR text for table patterns
            text = ocr_result.get("text", "")
            confidence = ocr_result.get("confidence", 0.0)

            # Look for table indicators in text
            table_indicators = self._detect_text_table_patterns(text)

            # Combine visual and text evidence
            visual_confidence = visual_result.get("confidence", 0.0)
            text_confidence = min(confidence, 100.0)

            if table_indicators["has_table_patterns"] and visual_confidence > 30:
                # Both visual and text indicate table
                enhanced_result["confidence"] = min(
                    (visual_confidence * 0.6 + text_confidence * 0.4) + 10, 100.0
                )
                enhanced_result["detection_method"] = "combined_visual_text"
                enhanced_result["table_patterns"] = table_indicators["patterns"]
            elif visual_confidence > 50:
                # Visual detection is strong
                enhanced_result["confidence"] = visual_confidence
                enhanced_result["detection_method"] = "visual_primary"
            elif table_indicators["has_table_patterns"]:
                # Text patterns suggest table
                enhanced_result["confidence"] = min(text_confidence * 0.8, 80.0)
                enhanced_result["has_table"] = True
                enhanced_result["detection_method"] = "text_primary"
                enhanced_result["table_patterns"] = table_indicators["patterns"]
                enhanced_result["reason"] = "Text patterns suggest table structure"

            return enhanced_result

        except Exception as e:
            logger.warning(f"OCR enhancement failed: {str(e)}")
            return visual_result

    def _detect_text_table_patterns(self, text: str) -> Dict[str, Any]:
        """
        Detect table-like patterns in OCR text.

        Args:
            text: OCR extracted text

        Returns:
            Dictionary with table pattern analysis
        """
        patterns = {
            "tab_separated": False,
            "multiple_spaces": False,
            "column_alignment": False,
            "numeric_data": False,
            "header_patterns": False
        }

        lines = text.split('\n')
        if len(lines) < 3:
            return {"has_table_patterns": False, "patterns": patterns}

        try:
            # Check for tab or multiple space separation
            tab_lines = sum(1 for line in lines if '\t' in line)
            space_lines = sum(1 for line in lines if '  ' in line)  # Multiple spaces

            patterns["tab_separated"] = tab_lines > len(lines) * 0.5
            patterns["multiple_spaces"] = space_lines > len(lines) * 0.6

            # Check for column-like structure (consistent spacing)
            if len(lines) > 2:
                space_positions = []
                for line in lines.strip().split('\n'):
                    spaces = [i for i, char in enumerate(line) if char in ['\t', ' ']]
                    if len(spaces) > 1:
                        space_positions.append([pos for pos in spaces])

                # Check if spacing is consistent across lines
                if len(space_positions) > 2:
                    avg_positions = [sum(pos[i] for pos in space_positions) / len(space_positions)
                                    for i in range(min(len(pos) for pos in space_positions))]
                    consistency = sum(1 for pos in space_positions
                                   if all(abs(pos[i] - avg_positions[i]) < 3 for i in range(len(pos))))
                    patterns["column_alignment"] = consistency / len(space_positions) > 0.7

            # Check for numeric data patterns
            numeric_lines = 0
            for line in lines:
                words = line.strip().split()
                if len(words) > 1:
                    numeric_count = sum(1 for word in words if word.replace('.', '', 1).replace(',', '', 1).isdigit())
                    if numeric_count >= len(words) * 0.4:
                        numeric_lines += 1

            patterns["numeric_data"] = numeric_lines > len(lines) * 0.4

            # Check for header patterns (short text followed by longer text)
            if len(lines) > 1:
                first_line_len = len(lines[0].strip())
                avg_line_len = sum(len(line.strip()) for line in lines[1:]) / max(1, len(lines) - 1)
                patterns["header_patterns"] = first_line_len < avg_line_len * 0.8

            # Overall assessment
            has_patterns = any([
                patterns["tab_separated"],
                patterns["multiple_spaces"] and patterns["column_alignment"],
                patterns["numeric_data"] and patterns["column_alignment"],
                patterns["header_patterns"] and patterns["multiple_spaces"]
            ])

            return {"has_table_patterns": has_patterns, "patterns": patterns}

        except Exception as e:
            logger.warning(f"Table pattern detection failed: {str(e)}")
            return {"has_table_patterns": False, "patterns": patterns}