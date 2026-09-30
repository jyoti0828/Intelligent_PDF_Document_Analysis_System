"""Command-line front end for `python run.py --mode rag ...`."""
from __future__ import annotations

import glob
import json
import os
import sys

from .chunking import NoTextError
from .llm import LLMError, get_llm
from .pipeline import RAGPipeline


def _collect_pdfs(args):
    paths = list(args.pdf or [])
    if args.pdf_dir:
        paths += sorted(glob.glob(os.path.join(args.pdf_dir, "*.pdf")))
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        sys.exit(f"PDF not found: {', '.join(missing)}")
    if not paths:
        sys.exit("No PDFs found. Use --pdf <file> [<file> ...] or --pdf_dir <folder>.")
    return paths


def run(args) -> None:
    pdfs = _collect_pdfs(args)
    try:
        llm = get_llm(args.provider, args.llm_model)
        pipeline = RAGPipeline(persist_dir=args.persist_dir, llm=llm, top_k=args.top_k)
        result = pipeline.ask(args.question, pdfs, verbose=True)
    except (LLMError, NoTextError) as e:
        sys.exit(f"Error: {e}")

    if args.show_context:
        print("\nRetrieved chunks:")
        for i, c in enumerate(result.retrieved, 1):
            print(f"  [{i}] {c.document}, page {c.page} (score {c.score:.3f})")
            print(f"      {c.text[:200]}{'...' if len(c.text) > 200 else ''}")

    print("\nAnswer:")
    print(result.answer)
    print("\nSources:")
    if result.sources:
        for s in result.sources:
            print(f"- {s['document']}, page {s['page']}")
        if not result.sources_are_cited:
            print("(The model did not cite specific excerpts; listing all retrieved pages.)")
    else:
        print("- none")

    if args.output:
        out_dir = os.path.dirname(args.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "question": result.question,
                    "answer": result.answer,
                    "sources": result.sources,
                    "retrieved_chunks": [
                        {"document": c.document, "page": c.page, "score": round(c.score, 4), "text": c.text}
                        for c in result.retrieved
                    ],
                },
                f, indent=2, ensure_ascii=False,
            )
        print(f"\nSaved: {args.output}")
