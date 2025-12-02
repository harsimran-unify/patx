#!/usr/bin/env python3
"""
PatXtract File Manager Test Script

Interactive test script for the PatXtract fileManager system.
This script allows users to:
- Input a file path through terminal
- Choose between OCR and scanned extraction methods
- View detailed extraction results
- Save extracted content to output folder

Usage:
    python test.py
"""

import os
import sys
import json
from pathlib import Path
from datetime import datetime

# Add the patxtract root directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    # Use absolute imports from patxtract root
    from patx.fileManager.manager import FileManager
    from patx.fileManager.extractor.extraction_routing import ExtractionRouter
    from patx.fileManager.extractor.scanned.scan import ScannedTextExtractor
    from patx.fileManager.extractor.ocr.model.paddleocr import PaddleOCRExtractor
except ImportError as e:
    print("Error importing PatXtract modules:", e)
    print("Please ensure you're running this script from the patxtract root directory")
    print("Or that the patx package is in your Python path")
    sys.exit(1)


class FileManagerTest:
    """Interactive test interface for PatXtract FileManager"""

    def __init__(self):
        """Initialize the test interface"""
        self.output_dir = Path("output")
        self.output_dir.mkdir(exist_ok=True)

        print("[STARTING] Initializing PatXtract File Manager...")
        try:
            self.file_manager = FileManager()
            self.router = ExtractionRouter()

            # Check available methods
            self.supported_methods = self.file_manager.get_supported_methods()
            print("[SUCCESS] PatXtract File Manager initialized successfully!")
            self._show_available_methods()

        except Exception as e:
            print(f"[ERROR] Failed to initialize PatXtract: {e}")
            sys.exit(1)

    def _show_available_methods(self):
        """Display available extraction methods"""
        print("\n📊 Available Extraction Methods:")
        for method, available in self.supported_methods.items():
            status = "✅ Available" if available else "❌ Not Available"
            print(f"   {method:15} : {status}")

    def get_user_input(self) -> Path:
        """Get file path from user input"""
        while True:
            file_path = input("\n📁 Please enter the path to your PDF file: ").strip().strip('"\'')

            if not file_path:
                print("❌ Please enter a valid file path")
                continue

            path = Path(file_path)

            # Handle relative paths
            if not path.is_absolute():
                path = Path.cwd() / file_path

            if not path.exists():
                print(f"❌ File not found: {path}")
                continue

            if not path.is_file():
                print(f"❌ Not a file: {path}")
                continue

            if path.suffix.lower() != '.pdf':
                print(f"❌ Only PDF files are supported. Got: {path.suffix}")
                continue

            return path

    def choose_extraction_method(self, file_path: Path) -> str:
        """Let user choose extraction method or use auto-detection"""
        while True:
            print(f"\n🔧 Extraction Method Selection for: {file_path.name}")
            print("1. Auto-detect (Recommended)")
            print("2. Scanned Text (for PDFs with selectable text)")
            if self.supported_methods.get("ocr", False):
                print("3. OCR (for image-based PDFs)")
            else:
                print("3. OCR (❌ Not Available - PaddleOCR/Tesseract not installed)")

            choice = input("Choose method (1-3): ").strip()

            if choice == "1":
                print("🔍 Analyzing document to determine best method...")
                try:
                    analysis = self.router.analyze_document(file_path)
                    method = analysis["recommended_method"]
                    print(f"✅ Recommended method: {method.upper()}")
                    print(f"   Reason: {analysis['reason']}")
                    print(f"   Confidence: {analysis['confidence']:.1%}")
                    return method
                except Exception as e:
                    print(f"⚠️ Analysis failed: {e}")
                    print("🔄 Defaulting to OCR method")
                    return "ocr"

            elif choice == "2":
                return "scanned"

            elif choice == "3":
                if not self.supported_methods.get("ocr", False):
                    print("❌ OCR is not available. Please install PaddleOCR or Tesseract.")
                    continue
                return "ocr"

            else:
                print("❌ Invalid choice. Please enter 1, 2, or 3.")

    def process_file(self, file_path: Path, method: str) -> dict:
        """Process the file with chosen method"""
        print(f"\n⚡ Processing file: {file_path.name}")
        print(f"   Method: {method.upper()}")
        print("   Please wait...")

        try:
            result = self.file_manager.process_pdf(
                file_path,
                method=method,
                include_analysis=True
            )

            return result

        except Exception as e:
            error_result = {
                "success": False,
                "error": str(e),
                "file_path": str(file_path),
                "method": method
            }
            return error_result

    def display_results(self, result: dict):
        """Display processing results to user"""
        print("\n" + "="*60)
        print("📋 PROCESSING RESULTS")
        print("="*60)

        if not result.get("success", False):
            print(f"❌ Processing Failed!")
            print(f"   File: {result.get('file_name', 'Unknown')}")
            print(f"   Error: {result.get('error', 'Unknown error')}")
            if result.get("errors"):
                for error in result["errors"]:
                    print(f"   - {error}")
            return

        # File information
        print(f"✅ Processing Successful!")
        print(f"\n📄 File Information:")
        print(f"   Name: {result.get('file_name', 'Unknown')}")
        print(f"   Size: {result.get('metadata', {}).get('file_info', {}).get('size_mb', 0):.2f} MB")
        print(f"   Processing Time: {result.get('processing_time', 0):.2f} seconds")

        # Extraction results
        extraction = result.get("extraction", {})
        if extraction:
            print(f"\n📝 Extraction Details:")
            print(f"   Method Used: {extraction.get('extraction_method', 'unknown').upper()}")
            print(f"   Total Pages: {extraction.get('total_pages', 0)}")
            print(f"   Characters Extracted: {extraction.get('total_characters', 0):,}")
            print(f"   Confidence Score: {extraction.get('confidence', 0):.1f}%")
            print(f"   Processing Time: {extraction.get('processing_time', 0):.2f} seconds")

        # Document analysis
        analysis = result.get("analysis", {})
        if analysis:
            print(f"\n🔍 Document Analysis:")
            print(f"   Recommended Method: {analysis.get('recommended_method', 'unknown').upper()}")
            print(f"   Analysis Confidence: {analysis.get('confidence', 0):.1%}")
            print(f"   Has Selectable Text: {analysis.get('has_selectable_text', False)}")
            print(f"   Total Pages: {analysis.get('total_pages', 0)}")

            if analysis.get("pages"):
                pages_with_text = sum(1 for page in analysis["pages"] if page.get("has_text", False))
                print(f"   Pages with Text: {pages_with_text}/{len(analysis['pages'])}")

        # Performance metrics
        metadata = result.get("metadata", {})
        performance = metadata.get("performance", {})
        if performance:
            print(f"\n⚡ Performance Metrics:")
            print(f"   Characters/Second: {performance.get('characters_per_second', 0):,.0f}")
            print(f"   Processing Efficiency: {performance.get('processing_efficiency', 'unknown')}")

        # Extracted text preview
        if extraction and extraction.get("text"):
            text = extraction["text"]
            print(f"\n📖 Extracted Text Preview:")
            print("-" * 40)
            # Show first 500 characters
            preview = text[:500] + "..." if len(text) > 500 else text
            print(preview)
            print("-" * 40)
            print(f"Total text length: {len(text):,} characters")
        else:
            print(f"\n⚠️ No text was extracted from the document.")

    def ask_to_save(self, result: dict) -> bool:
        """Ask user if they want to save the results"""
        while True:
            choice = input("\n💾 Do you want to save the extracted content? (y/n): ").strip().lower()

            if choice in ['y', 'yes']:
                return True
            elif choice in ['n', 'no']:
                return False
            else:
                print("Please enter 'y' or 'n'")

    def save_results(self, result: dict, file_path: Path):
        """Save the extraction results to output folder"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_filename = file_path.stem

        # Save JSON results
        json_filename = f"{base_filename}_{timestamp}_results.json"
        json_path = self.output_dir / json_filename

        # Create a comprehensive results file
        save_data = {
            "original_file": {
                "path": str(file_path),
                "name": file_path.name,
                "size_bytes": file_path.stat().st_size
            },
            "processing_info": {
                "timestamp": result.get("processing_timestamp", datetime.now().isoformat()),
                "processing_time": result.get("processing_time", 0),
                "success": result.get("success", False)
            },
            "extraction_results": result.get("extraction", {}),
            "analysis_results": result.get("analysis", {}),
            "metadata": result.get("metadata", {}),
            "errors": result.get("errors", [])
        }

        try:
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, indent=2, ensure_ascii=False, default=str)

            print(f"✅ Results saved to: {json_path}")

            # Save extracted text separately if available
            if result.get("extraction", {}).get("text"):
                text_filename = f"{base_filename}_{timestamp}_extracted_text.txt"
                text_path = self.output_dir / text_filename

                with open(text_path, 'w', encoding='utf-8') as f:
                    f.write(result["extraction"]["text"])

                print(f"✅ Extracted text saved to: {text_path}")

        except Exception as e:
            print(f"❌ Failed to save results: {e}")

    def run_interactive_session(self):
        """Run the complete interactive session"""
        print("\n" + "="*60)
        print("🎯 PatXtract File Manager Interactive Test")
        print("="*60)

        while True:
            try:
                # Get file input
                file_path = self.get_user_input()

                # Choose extraction method
                method = self.choose_extraction_method(file_path)

                # Process file
                result = self.process_file(file_path, method)

                # Display results
                self.display_results(result)

                # Ask to save
                if self.ask_to_save(result):
                    self.save_results(result, file_path)

                # Ask for another file
                print("\n" + "-"*40)
                another = input("Process another file? (y/n): ").strip().lower()
                if another not in ['y', 'yes']:
                    print("\n👋 Thank you for using PatXtract File Manager!")
                    break

            except KeyboardInterrupt:
                print("\n\n👋 Session cancelled by user. Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Unexpected error: {e}")
                print("Please try again or contact support if the issue persists.")

    def run_single_file_test(self, file_path: str, method: str = None):
        """Run a single file test (non-interactive mode)"""
        path = Path(file_path)

        if not path.exists():
            print(f"❌ File not found: {path}")
            return False

        if path.suffix.lower() != '.pdf':
            print(f"❌ Only PDF files are supported: {path}")
            return False

        # Auto-detect method if not specified
        if method is None:
            try:
                analysis = self.router.analyze_document(path)
                method = analysis["recommended_method"]
                print(f"🔍 Auto-detected method: {method.upper()}")
                print(f"   Reason: {analysis['reason']}")
            except:
                method = "ocr"
                print("🔍 Using default method: OCR")

        # Process file
        result = self.process_file(path, method)

        # Display results
        self.display_results(result)

        # Always save in single file mode
        self.save_results(result, path)

        return result.get("success", False)


def main():
    """Main function"""
    print("PatXtract File Manager Test Script")
    print("==================================")

    # Check command line arguments
    if len(sys.argv) > 1:
        # Command line mode: python test.py <file_path> [method]
        file_path = sys.argv[1]
        method = sys.argv[2] if len(sys.argv) > 2 else None

        test = FileManagerTest()
        success = test.run_single_file_test(file_path, method)
        sys.exit(0 if success else 1)

    else:
        # Interactive mode
        test = FileManagerTest()
        test.run_interactive_session()


if __name__ == "__main__":
    main()