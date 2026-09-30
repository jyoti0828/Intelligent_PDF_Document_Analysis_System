#!/usr/bin/env python3
"""
Intelligent PDF Document Analysis System
=========================================
Unified entry point combining:
  - Round 1A: PDF Hierarchical Outline Extractor
  - Round 1B: Persona-Driven Document Intelligence
  - RAG: Question answering over PDFs with an LLM (answer + sources)

Usage:
  # Round 1A - Extract outline/headings from PDFs
  python run.py --mode outline --input ./input --output ./output

  # Round 1B - Persona-driven relevance ranking
  python run.py --mode persona --input_json ./input.json --input_dir ./input_pdfs --output ./output/output.json

  # RAG - Ask a question about one or more PDFs
  python run.py --mode rag --pdf ./input_pdfs/report.pdf --question "What were the major R&D investments?"
"""

import argparse
import sys

def main():
    parser = argparse.ArgumentParser(
        description="Intelligent PDF Document Analysis System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument(
        "--mode",
        choices=["outline", "persona", "rag"],
        required=True,
        help="'outline' for Round 1A (heading extraction), 'persona' for Round 1B (persona-driven ranking), 'rag' for question answering with an LLM"
    )

    # Round 1A args
    parser.add_argument("--input", "-i", help="[outline mode] Directory with input PDF files")
    parser.add_argument("--output", "-o", help="[outline mode] Directory to write JSON outputs")
    parser.add_argument("--debug", action="store_true", help="[outline mode] Enable debug output")

    # Round 1B args
    parser.add_argument("--input_json", help="[persona mode] Path to input JSON (persona + documents)")
    parser.add_argument("--input_dir", help="[persona mode] Directory containing PDF files")

    # RAG args
    parser.add_argument("--pdf", nargs="+", help="[rag mode] One or more PDF files to query")
    parser.add_argument("--pdf_dir", help="[rag mode] Directory of PDFs to query (alternative to --pdf)")
    parser.add_argument("--question", "-q", help="[rag mode] Question to ask about the PDF(s)")
    parser.add_argument("--top_k", type=int, default=4, help="[rag mode] Number of chunks to retrieve (default 4)")
    parser.add_argument("--provider", choices=["ollama", "gemini", "langchain-gemini", "openai"], help="[rag mode] LLM provider (default: auto-detect from API keys, else ollama)")
    parser.add_argument("--llm_model", help="[rag mode] LLM model name (default depends on provider)")
    parser.add_argument("--persist_dir", default=".rag_index", help="[rag mode] Where the vector index is stored (default .rag_index)")
    parser.add_argument("--show_context", action="store_true", help="[rag mode] Also print the retrieved chunks")

    args = parser.parse_args()

    if args.mode == "outline":
        if not args.input or not args.output:
            parser.error("--mode outline requires --input and --output")
        from round_1a.extract_outline import main as run_outline
        sys.argv = ["extract_outline.py", "--input", args.input, "--output", args.output]
        if args.debug:
            sys.argv.append("--debug")
        run_outline()

    elif args.mode == "persona":
        if not args.input_json or not args.input_dir or not args.output:
            parser.error("--mode persona requires --input_json, --input_dir, and --output")
        from round_1b.main import process_documents
        process_documents(args.input_json, args.input_dir, args.output)
        print(f"Persona analysis complete. Output written to: {args.output}")

    elif args.mode == "rag":
        if not args.question or not (args.pdf or args.pdf_dir):
            parser.error("--mode rag requires --question and either --pdf or --pdf_dir")
        from rag.cli import run as run_rag
        run_rag(args)

if __name__ == "__main__":
    main()
