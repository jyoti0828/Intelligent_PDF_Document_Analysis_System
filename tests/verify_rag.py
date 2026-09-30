"""Manual verification of RAG mode on a PDF with KNOWN answers.

For each question it checks:
  1. retrieval  - a retrieved chunk from the right page contains the evidence text
  2. answer     - the LLM answer contains the expected fact
  3. source     - the cited source page is the right one
and for questions whose answer is NOT in the PDF:
  4. no-answer  - the model says "not available" and lists no sources (no made-up answer)

The ground truth below was read directly from
input_pdfs/adobe_india_hackathon_challenge_doc.pdf (page numbers are 1-based).

Usage (real models - run this on your machine):
    export GEMINI_API_KEY=...
    python tests/verify_rag.py --provider langchain-gemini
    python tests/verify_rag.py --retrieval_only        # no LLM / API key needed, checks retrieval only
"""
import argparse
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.pipeline import RAGPipeline  # noqa: E402
from rag.prompt import NOT_FOUND  # noqa: E402

DEFAULT_PDF = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "input_pdfs", "adobe_india_hackathon_challenge_doc.pdf",
)

# question, expected page, regex that must appear in the retrieved chunk, regex for the answer
CASES = [
    dict(q="What is the maximum execution time allowed for a 50-page PDF in Round 1A?",
         page=4, evidence=r"10 seconds", answer=r"\b10\s*(seconds|s)\b"),
    dict(q="What is the model size limit for Round 1B?",
         page=8, evidence=r"1GB", answer=r"\b1\s*GB\b"),
    dict(q="How many points is Heading Detection Accuracy worth?",
         page=5, evidence=r"Heading Detection Accuracy.{0,60}25", answer=r"\b25\b"),
    dict(q="How many CPUs and how much RAM will the solution run on?",
         page=5, evidence=r"8 CPUs", answer=r"8\s*CPUs?.*16\s*GB|16\s*GB.*8\s*CPUs?"),
    dict(q="When should the Git repository be made public?",
         page=6, evidence=r"private till the competition deadline", answer=r"deadline|informed"),
]
# answers that do NOT exist anywhere in the PDF text
NO_ANSWER = [
    "What is the prize money for the winning team?",
    "How many judges are on the evaluation panel?",
    "Which programming language is required for the solution?",
]

_NOT_AVAILABLE = re.compile(r"not available in the (provided )?documents?|could not find|cannot find", re.I)


def evaluate(pipeline, pdf, cases=CASES, no_answer=NO_ANSWER, use_llm=True):
    rows = []
    for c in cases:
        if use_llm:
            res = pipeline.ask(c["q"], [pdf])
            retrieved = res.retrieved
        else:
            res = None
            retrieved = _retrieve_only(pipeline, c["q"], pdf)
        rank = next((i for i, r in enumerate(retrieved, 1)
                     if r.page == c["page"] and re.search(c["evidence"], r.text, re.I | re.S)), None)
        row = {"q": c["q"], "kind": "known", "retrieval": rank is not None,
               "retrieval_detail": f"rank {rank}" if rank else
               "pages got: " + ",".join(str(r.page) for r in retrieved)}
        if use_llm:
            pages = sorted({s["page"] for s in res.sources})
            row["answer"] = bool(re.search(c["answer"], res.answer, re.I | re.S))
            row["source"] = c["page"] in pages
            row["source_detail"] = f"pages {pages} (want {c['page']})"
            row["text"] = res.answer
        rows.append(row)
    if use_llm:
        for q in no_answer:
            res = pipeline.ask(q, [pdf])
            said_unavailable = bool(_NOT_AVAILABLE.search(res.answer)) or res.answer.startswith(NOT_FOUND)
            rows.append({"q": q, "kind": "no-answer",
                         "no_answer": said_unavailable and not res.sources,
                         "text": res.answer, "source_detail": f"sources {res.sources}"})
    return rows


def _retrieve_only(pipeline, question, pdf):
    from rag.retriever import Retriever
    h, _ = pipeline.index_pdf(pdf)
    return Retriever(pipeline.store, pipeline.embedder, pipeline.top_k).retrieve(question, [h])


def report(rows, use_llm=True):
    ok = lambda v: "PASS" if v else "FAIL"
    failed = 0
    for r in rows:
        print(f"\nQ: {r['q']}")
        if r["kind"] == "known":
            print(f"   retrieval : {ok(r['retrieval'])}  ({r['retrieval_detail']})")
            failed += not r["retrieval"]
            if use_llm:
                print(f"   answer    : {ok(r['answer'])}  -> {r['text'][:150]!r}")
                print(f"   source    : {ok(r['source'])}  ({r['source_detail']})")
                failed += (not r["answer"]) + (not r["source"])
        else:
            print(f"   no-answer : {ok(r['no_answer'])}  -> {r['text'][:150]!r}  [{r['source_detail']}]")
            failed += not r["no_answer"]
    print(f"\n{'ALL CHECKS PASSED' if not failed else str(failed) + ' CHECK(S) FAILED'}")
    return failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=DEFAULT_PDF)
    ap.add_argument("--provider", choices=["ollama", "gemini", "langchain-gemini", "openai"])
    ap.add_argument("--llm_model")
    ap.add_argument("--top_k", type=int, default=4)
    ap.add_argument("--retrieval_only", action="store_true", help="skip the LLM; check retrieval only")
    args = ap.parse_args()

    llm = None
    if not args.retrieval_only:
        from rag.llm import get_llm
        llm = get_llm(args.provider, args.llm_model)
    with tempfile.TemporaryDirectory() as d:
        pipe = RAGPipeline(persist_dir=os.path.join(d, "idx"), llm=llm, top_k=args.top_k)
        rows = evaluate(pipe, args.pdf, use_llm=not args.retrieval_only)
    sys.exit(1 if report(rows, use_llm=not args.retrieval_only) else 0)


if __name__ == "__main__":
    main()
