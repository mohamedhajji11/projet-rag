#!/usr/bin/env python3
"""
Script de nettoyage du corpus PDF pour P4 RAG.

Étape préparatoire Phase 2 : Charge les PDFs, nettoie et normalise le texte,
élimine les en-têtes/pieds de page, et génère un rapport de qualité.

Étudiant: HAJJI Mohamed (T22002)
Module: IA Agentique — P4 RAG Hybride Contextualisé

Usage:
    python src/ingestion/clean_corpus.py
    python src/ingestion/clean_corpus.py --input-dir data/corpus --output-dir data/corpus_cleaned
    python src/ingestion/clean_corpus.py --verbose --report
"""

import os
import sys
import json
import re
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
from collections import Counter
from tqdm import tqdm

try:
    import fitz  # PyMuPDF
except ImportError as e:
    print(f"Error: PyMuPDF not installed. Run: pip install PyMuPDF")
    sys.exit(1)

# ============================================================================
# Data Classes & Configuration
# ============================================================================

@dataclass
class CleaningStats:
    """Statistics about text cleaning."""
    input_chars: int = 0
    output_chars: int = 0
    removed_chars: int = 0
    input_lines: int = 0
    output_lines: int = 0
    headers_removed: int = 0
    footers_removed: int = 0
    empty_pages: int = 0
    duplicate_lines: int = 0
    encoding_errors: int = 0
    
    @property
    def compression_ratio(self) -> float:
        """Ratio of removed chars to input."""
        return self.removed_chars / self.input_chars if self.input_chars > 0 else 0.0
    
    @property
    def quality_score(self) -> float:
        """Quality score 0-100."""
        # Higher score = less cleaning needed = better quality input
        return max(0, 100 - (self.compression_ratio * 100))

# ============================================================================
# Text Cleaning Engine
# ============================================================================

class TextCleaner:
    """Advanced PDF text cleaning."""
    
    def __init__(self, verbose: bool = False):
        """Initialize cleaner."""
        self.verbose = verbose
        
        # Patterns for common header/footer elements
        self.header_patterns = [
            r'^[A-Z\s]{2,}$',  # All caps header
            r'^\d{1,3}$',  # Page number only
            r'^Page \d+',  # Page X
            r'Chapter \d+',  # Chapter number
            r'©.*\d{4}',  # Copyright
            r'^Version \d+',  # Version number
        ]
        
        self.footer_patterns = [
            r'^\d{1,3}$',  # Page number
            r'^- \d+ -$',  # Centered page number
            r'^\[Page \d+\]',  # Bracketed page number
            r'^Last updated:',  # Timestamp
        ]
        
        self.repetitive_patterns = [
            r'^\s+$',  # Whitespace only
            r'^={5,}$',  # Separator lines
            r'^-{5,}$',  # Dash lines
            r'^\*{5,}$',  # Asterisk lines
        ]
    
    def clean_page(self, page_text: str, page_num: int = None) -> Tuple[str, CleaningStats]:
        """Clean a single page.
        
        Returns:
            (cleaned_text, stats)
        """
        stats = CleaningStats()
        original = page_text
        stats.input_chars = len(original)
        stats.input_lines = len(original.split('\n'))
        
        lines = original.split('\n')
        cleaned_lines = []
        
        for line_idx, line in enumerate(lines):
            original_line = line
            
            # Skip header/footer candidates
            is_header = any(re.match(p, line.strip()) for p in self.header_patterns)
            is_footer = any(re.match(p, line.strip()) for p in self.footer_patterns)
            is_repetitive = any(re.match(p, line.strip()) for p in self.repetitive_patterns)
            
            if is_header:
                stats.headers_removed += 1
                continue
            if is_footer:
                stats.footers_removed += 1
                continue
            if is_repetitive:
                continue
            
            # Normalize whitespace
            line = re.sub(r'[ \t]+', ' ', line)  # Multiple spaces → single
            line = line.strip()
            
            if not line:
                continue
            
            # Detect encoding issues
            try:
                line.encode('utf-8')
            except UnicodeEncodeError:
                stats.encoding_errors += 1
                # Try to fix common issues
                line = line.encode('utf-8', errors='ignore').decode('utf-8')
            
            cleaned_lines.append(line)
        
        # Remove duplicate consecutive lines
        final_lines = []
        for line in cleaned_lines:
            if not final_lines or line != final_lines[-1]:
                final_lines.append(line)
            else:
                stats.duplicate_lines += 1
        
        # Join with proper line breaks
        cleaned_text = '\n'.join(final_lines)
        
        # Normalize multiple newlines
        cleaned_text = re.sub(r'\n{3,}', '\n\n', cleaned_text)
        
        # Stats
        stats.output_chars = len(cleaned_text)
        stats.output_lines = len(final_lines)
        stats.removed_chars = stats.input_chars - stats.output_chars
        
        return cleaned_text, stats

class PDFProcessor:
    """Process and clean PDF files."""
    
    def __init__(self, input_dir: Path, output_dir: Path, verbose: bool = False):
        """Initialize processor."""
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.verbose = verbose
        self.cleaner = TextCleaner(verbose=verbose)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def extract_pdf(self, pdf_path: Path) -> Tuple[str, List[Dict]]:
        """Extract text from PDF with page tracking.
        
        Returns:
            (full_text, page_stats)
        """
        try:
            doc = fitz.open(pdf_path)
            pages_text = []
            page_stats_list = []
            
            for page_num, page in enumerate(doc):
                # Extract text
                text = page.get_text()
                
                # Clean page
                cleaned_text, stats = self.cleaner.clean_page(text, page_num)
                
                if cleaned_text.strip():
                    pages_text.append(f"--- Page {page_num + 1} ---\n{cleaned_text}")
                else:
                    stats.empty_pages = 1
                
                page_stats_list.append({
                    'page_num': page_num + 1,
                    'stats': asdict(stats)
                })
            
            doc.close()
            
            # Combine pages
            full_text = '\n\n'.join(pages_text)
            
            return full_text, page_stats_list
        
        except Exception as e:
            raise ValueError(f"PDF processing failed for {pdf_path}: {e}")
    
    def process_file(self, pdf_path: Path) -> Dict:
        """Process single PDF file.
        
        Returns:
            Result dict with stats and output path
        """
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        
        if self.verbose:
            print(f"\n📄 Processing: {pdf_path.name}")
        
        # Extract text
        full_text, page_stats = self.extract_pdf(pdf_path)
        
        # Generate output filename
        output_path = self.output_dir / f"{pdf_path.stem}_cleaned.txt"
        
        # Save cleaned text
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(full_text)
        
        # Aggregate stats
        total_stats = CleaningStats()
        for page_info in page_stats:
            s = page_info['stats']
            total_stats.input_chars += s['input_chars']
            total_stats.output_chars += s['output_chars']
            total_stats.input_lines += s['input_lines']
            total_stats.output_lines += s['output_lines']
            total_stats.headers_removed += s['headers_removed']
            total_stats.footers_removed += s['footers_removed']
            total_stats.empty_pages += s['empty_pages']
            total_stats.duplicate_lines += s['duplicate_lines']
            total_stats.encoding_errors += s['encoding_errors']
        
        result = {
            'input_file': str(pdf_path),
            'output_file': str(output_path),
            'file_size_mb': pdf_path.stat().st_size / 1024 / 1024,
            'output_size_mb': output_path.stat().st_size / 1024 / 1024,
            'num_pages': len(page_stats),
            'stats': asdict(total_stats),
            'quality_score': total_stats.quality_score,
            'page_stats': page_stats
        }
        
        if self.verbose:
            print(f"  ✓ Output: {output_path.name}")
            print(f"  Quality: {total_stats.quality_score:.1f}/100")
            print(f"  Compression: {total_stats.compression_ratio*100:.1f}%")
        
        return result
    
    def process_corpus(self) -> Dict:
        """Process all PDFs in corpus directory.
        
        Returns:
            Results dict with summary and per-file stats
        """
        if not self.input_dir.exists():
            raise FileNotFoundError(f"Corpus directory not found: {self.input_dir}")
        
        # Find PDFs
        pdf_files = sorted(self.input_dir.glob('**/*.pdf'))
        
        if not pdf_files:
            raise ValueError(f"No PDF files found in {self.input_dir}")
        
        print(f"\n🔍 Found {len(pdf_files)} PDF files to clean")
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'input_directory': str(self.input_dir),
            'output_directory': str(self.output_dir),
            'num_files': len(pdf_files),
            'files': [],
            'summary': {}
        }
        
        # Process each file
        total_stats = CleaningStats()
        
        for pdf_path in tqdm(pdf_files, desc="Cleaning PDFs"):
            try:
                result = self.process_file(pdf_path)
                results['files'].append(result)
                
                # Aggregate stats
                for key in ['input_chars', 'output_chars', 'input_lines', 'output_lines',
                           'headers_removed', 'footers_removed', 'empty_pages',
                           'duplicate_lines', 'encoding_errors']:
                    setattr(total_stats, key, 
                           getattr(total_stats, key) + result['stats'][key])
            
            except Exception as e:
                print(f"  ✗ Error processing {pdf_path.name}: {e}")
                results['files'].append({
                    'input_file': str(pdf_path),
                    'error': str(e)
                })
        
        # Summary
        results['summary'] = {
            'total_input_chars': total_stats.input_chars,
            'total_output_chars': total_stats.output_chars,
            'total_removed_chars': total_stats.removed_chars,
            'compression_ratio': total_stats.compression_ratio,
            'avg_quality_score': sum(f['quality_score'] for f in results['files'] 
                                     if 'quality_score' in f) / len(results['files']) if results['files'] else 0,
            'total_headers_removed': total_stats.headers_removed,
            'total_footers_removed': total_stats.footers_removed,
            'total_duplicate_lines': total_stats.duplicate_lines,
            'total_encoding_errors': total_stats.encoding_errors,
        }
        
        return results

# ============================================================================
# Report Generation
# ============================================================================

def generate_report(results: Dict, output_path: Path = None):
    """Generate and display cleaning report."""
    
    print("\n" + "="*70)
    print("📊 CORPUS CLEANING REPORT")
    print("="*70)
    
    summary = results['summary']
    
    print(f"\n📁 Corpus: {results['input_directory']}")
    print(f"📂 Output: {results['output_directory']}")
    print(f"📄 Files processed: {results['num_files']}")
    
    print(f"\n📈 Overall Statistics:")
    print(f"  Total input chars: {summary['total_input_chars']:,}")
    print(f"  Total output chars: {summary['total_output_chars']:,}")
    print(f"  Total removed: {summary['total_removed_chars']:,}")
    print(f"  Compression ratio: {summary['compression_ratio']*100:.1f}%")
    print(f"  Avg quality score: {summary['avg_quality_score']:.1f}/100")
    
    print(f"\n🧹 Cleaning Statistics:")
    print(f"  Headers removed: {summary['total_headers_removed']}")
    print(f"  Footers removed: {summary['total_footers_removed']}")
    print(f"  Duplicate lines removed: {summary['total_duplicate_lines']}")
    print(f"  Encoding errors: {summary['total_encoding_errors']}")
    
    print(f"\n📋 Per-File Details:")
    for file_info in results['files']:
        if 'error' in file_info:
            print(f"  ✗ {file_info['input_file']}: {file_info['error']}")
        else:
            input_name = Path(file_info['input_file']).name
            print(f"  ✓ {input_name}")
            print(f"    Pages: {file_info['num_pages']}")
            print(f"    Quality: {file_info['quality_score']:.1f}/100")
            print(f"    Compression: {file_info['stats']['compression_ratio']*100:.1f}%")
    
    print("\n" + "="*70)
    print("✅ Cleaning Complete!")
    print("="*70)
    
    # Save report to file
    if output_path:
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n📄 Report saved: {output_path}")
    
    return results

# ============================================================================
# Main & CLI
# ============================================================================

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Clean and normalize PDF corpus for RAG indexing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/ingestion/clean_corpus.py
  python src/ingestion/clean_corpus.py --input-dir data/corpus --output-dir data/corpus_cleaned
  python src/ingestion/clean_corpus.py --verbose --report
  python src/ingestion/clean_corpus.py --report-path logs/cleaning_report.json
        """
    )
    
    parser.add_argument('--input-dir', default='data/corpus', 
                       help='Input corpus directory')
    parser.add_argument('--output-dir', default='data/corpus_cleaned',
                       help='Output directory for cleaned files')
    parser.add_argument('--report-path', default='logs/cleaning_report.json',
                       help='Path to save cleaning report')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose output')
    parser.add_argument('--report', action='store_true',
                       help='Generate detailed report')
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("🚀 P4 RAG Corpus Cleaning")
    print("="*70)
    
    try:
        processor = PDFProcessor(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            verbose=args.verbose
        )
        
        results = processor.process_corpus()
        
        if args.report or args.report_path:
            report_path = Path(args.report_path)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            generate_report(results, report_path)
        else:
            generate_report(results)
        
        print("\n💡 Next step:")
        print(f"   python src/ingestion/index_corpus.py --corpus-path {args.output_dir}")
    
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
