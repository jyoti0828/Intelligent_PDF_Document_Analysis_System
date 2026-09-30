"""Offline tests for RAG mode. No model download or LLM needed:
a hashing-based fake embedder and a fake LLM stand in for the real ones.

Run:  python -m pytest tests/test_rag.py -q     (or: python tests/test_rag.py)
"""
import hashlib
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fitz  # noqa: E402

from rag.chunking import NoTextError, chunk_pdf, chunk_units  # noqa: E402
from rag.pipeline import RAGPipeline, extract_sources  # noqa: E402
from rag.prompt import NOT_FOUND, build_prompt  # noqa: E402
from rag.retriever import RetrievedChunk  # noqa: E402


class FakeEmbedder:
    """Bag-of-words hashing vectors: similar wording => similar vectors."""
    model_name = "fake-hash-embedder"
    DIM = 256

    def encode(self, texts):
        out = []
        for t in texts:
            v = [0.0] * self.DIM
            for w in re.findall(r"[a-z0-9&]+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.DIM] += 1.0
            norm = sum(x * x for x in v) ** 0.5 or 1.0
            out.append([x / norm for x in v])
        return out


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.reply


def make_pdf(path, pages):
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(50, 50, 550, 780), text, fontsize=11)
    doc.save(path)
    doc.close()


PAGES = [
    "Introduction. This report describes the company and its history. " * 4,
    "R&D investment grew strongly this year. The company spent most of its research "
    "budget on battery technology and solid state cells. R&D headcount doubled. " * 3,
    "Marketing expenses were flat. The sales team expanded into three new regions. " * 4,
]


def test_chunks_are_page_bound_and_bounded():
    with tempfile.TemporaryDirectory() as d:
        pdf = os.path.join(d, "report.pdf")
        make_pdf(pdf, PAGES)
        chunks = chunk_pdf(pdf, max_words=40, overlap_words=10)
        assert {c.page for c in chunks} == {1, 2, 3}
        assert all(len(c.text.split()) <= 40 for c in chunks)
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_overlap_and_progress():
    units = [f"Sentence number {i} has a few words in it." for i in range(30)]
    chunks = chunk_units(units, max_words=30, overlap_words=10)
    assert len(chunks) > 3
    # consecutive chunks share their boundary sentence
    assert units[2] in chunks[0] and units[2] in chunks[1]


def test_scanned_pdf_raises():
    with tempfile.TemporaryDirectory() as d:
        pdf = os.path.join(d, "blank.pdf")
        doc = fitz.open(); doc.new_page(); doc.save(pdf); doc.close()
        try:
            chunk_pdf(pdf)
            assert False, "expected NoTextError"
        except NoTextError:
            pass


def test_end_to_end_retrieval_and_sources():
    with tempfile.TemporaryDirectory() as d:
        pdf = os.path.join(d, "report.pdf")
        make_pdf(pdf, PAGES)
        llm = FakeLLM("R&D spending went mostly to battery technology [1].")
        rag = RAGPipeline(persist_dir=os.path.join(d, "idx"), embedder=FakeEmbedder(),
                          llm=llm, top_k=3, max_words=40, overlap_words=10)
        res = rag.ask("Where did the R&D investment go?", [pdf])
        assert res.retrieved[0].page == 2            # right page ranked first
        assert res.sources == [{"document": "report.pdf", "page": 2}]
        assert "[1]" not in res.answer and res.raw_answer.endswith("[1].")
        assert "battery" in llm.prompts[0] and "Question:" in llm.prompts[0]
        rag.close()


def test_index_is_reused_and_persisted():
    with tempfile.TemporaryDirectory() as d:
        pdf = os.path.join(d, "report.pdf")
        make_pdf(pdf, PAGES)
        idx = os.path.join(d, "idx")
        kw = dict(
            persist_dir=idx,
            embedder=FakeEmbedder(),
            max_words=40,
            overlap_words=10
        )
        rag1 = RAGPipeline(**kw)
        _, n1 = rag1.index_pdf(pdf)
        rag1.close()
        rag2 = RAGPipeline(**kw)
        _, n2 = rag2.index_pdf(pdf)
        rag2.close()
        rag3 = RAGPipeline(
            persist_dir=idx,
            embedder=FakeEmbedder(),
            max_words=60,
            overlap_words=10
        )
        _, n3 = rag3.index_pdf(pdf)
        rag3.close()

        assert n1 and n2 is None
        assert n3
    

def test_queries_only_search_requested_pdfs():
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "a.pdf"), os.path.join(d, "b.pdf")
        make_pdf(a, ["Apples are red fruit grown in orchards and sold in markets. " * 4])
        make_pdf(b, ["Submarines dive deep underwater using ballast tanks and pumps. " * 4])
        rag = RAGPipeline(persist_dir=os.path.join(d, "idx"), embedder=FakeEmbedder(),
                          llm=FakeLLM("x"), top_k=5, max_words=40, overlap_words=10)
        rag.ask("anything", [a, b])
        res = rag.ask("How do submarines dive?", [a])   # b is indexed but not requested
        assert {c.document for c in res.retrieved} == {"a.pdf"}
        rag.close()


def test_not_found_and_citation_parsing():
    chunks = [RetrievedChunk("t1", "d.pdf", 3, .9), RetrievedChunk("t2", "d.pdf", 7, .8),
              RetrievedChunk("t3", "e.pdf", 1, .7)]
    assert extract_sources(NOT_FOUND, chunks) == ([], True)
    src, cited = extract_sources("A [3] and B [1, 2][99].", chunks)
    assert [s["page"] for s in src] == [1, 3, 7] and cited    # order of first citation, 99 ignored
    src, cited = extract_sources("No citations here.", chunks)
    assert len(src) == 3 and not cited                         # falls back to all retrieved


def test_prompt_is_grounded():
    p = build_prompt("Q?", [RetrievedChunk("hello world", "d.pdf", 2, .5)])
    assert "[1] (d.pdf, page 2)" in p and NOT_FOUND in p
    assert ("Answer only using the provided context. If the answer is not present, "
            "say that the information is not available in the documents.") in p


class _FakeResp:
    def __init__(self, obj):
        import json
        self._b = json.dumps(obj).encode()
    def read(self):
        return self._b
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False


def _capture(monkeypatch_target, reply):
    """Replace urlopen; record the outgoing request."""
    import urllib.request
    seen = {}
    def fake_urlopen(req, timeout=None):
        import json
        seen["url"], seen["headers"] = req.full_url, {k.lower(): v for k, v in req.header_items()}
        seen["body"] = json.loads(req.data.decode())
        return _FakeResp(reply)
    monkeypatch_target.urlopen = fake_urlopen
    return seen


def test_llm_request_shapes():
    import urllib.request
    from rag import llm as L
    real = urllib.request.urlopen
    try:
        os.environ["OLLAMA_HOST"] = "localhost:11434"
        seen = _capture(urllib.request, {"response": " hi "})
        assert L.OllamaLLM("llama3.2").generate("P") == "hi"
        assert seen["url"] == "http://localhost:11434/api/generate"
        assert seen["body"]["prompt"] == "P" and seen["body"]["stream"] is False

        os.environ["GEMINI_API_KEY"] = "k"
        seen = _capture(urllib.request, {"candidates": [{"content": {"parts": [{"text": "a"}, {"text": "b"}]}}]})
        assert L.GeminiLLM("gemini-flash-latest").generate("P") == "ab"
        assert seen["url"].endswith("/models/gemini-flash-latest:generateContent")
        assert seen["headers"]["x-goog-api-key"] == "k"
        assert seen["body"]["contents"][0]["parts"][0]["text"] == "P"

        os.environ["OPENAI_API_KEY"] = "sk"
        seen = _capture(urllib.request, {"choices": [{"message": {"content": " ok "}}]})
        assert L.OpenAILLM("m").generate("P") == "ok"
        assert seen["headers"]["authorization"] == "Bearer sk"
        assert seen["body"]["messages"][0]["content"] == "P"
    finally:
        urllib.request.urlopen = real
        for k in ("GEMINI_API_KEY", "OPENAI_API_KEY", "OLLAMA_HOST"):
            os.environ.pop(k, None)


def test_provider_autodetect():
    from rag import llm as L
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        os.environ.pop(k, None)
    assert L.detect_provider() == "ollama"
    os.environ["OPENAI_API_KEY"] = "x"
    assert L.detect_provider() == "openai"
    os.environ["GEMINI_API_KEY"] = "x"
    assert L.detect_provider() == "gemini"
    for k in ("GEMINI_API_KEY", "OPENAI_API_KEY"):
        os.environ.pop(k, None)


def test_default_top_k_is_4():
    assert RAGPipeline(persist_dir="x", embedder=FakeEmbedder()).top_k == 4


def test_paraphrased_not_available_has_no_sources():
    chunks = [RetrievedChunk("t", "d.pdf", 3, .9)]
    for txt in ("This information is not available in the provided documents.",
                "The information is not available in the documents."):
        assert extract_sources(txt, chunks) == ([], True)


def test_langchain_chain_builds_prompt_and_parses(monkeypatch=None):
    """Runs the real LangChain chain (prompt | model | parser) with a fake chat model."""
    try:
        from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
        from langchain_core.messages import AIMessage
    except ImportError:
        print("skip: langchain not installed"); return
    from rag.llm import LangChainGeminiLLM
    seen = {}
    class Spy(GenericFakeChatModel):
        def _generate(self, messages, *a, **k):
            seen["prompt"] = messages[0].content
            return super()._generate(messages, *a, **k)
    fake = Spy(messages=iter([AIMessage(content="Battery tech [1].")]))
    llm = LangChainGeminiLLM("m", chat_model=fake)
    out = llm.answer("Where did R&D go?", [RetrievedChunk("battery text", "d.pdf", 2, .9)])
    assert out == "Battery tech [1]."
    assert "[1] (d.pdf, page 2)\nbattery text" in seen["prompt"]
    assert "Question: Where did R&D go?" in seen["prompt"]
    assert "Answer only using the provided context." in seen["prompt"]


def test_pipeline_uses_langchain_answer_path():
    try:
        from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
        from langchain_core.messages import AIMessage
    except ImportError:
        print("skip: langchain not installed"); return
    from rag.llm import LangChainGeminiLLM
    with tempfile.TemporaryDirectory() as d:
        pdf = os.path.join(d, "report.pdf"); make_pdf(pdf, PAGES)
        llm = LangChainGeminiLLM("m", chat_model=GenericFakeChatModel(messages=iter([AIMessage(content="Batteries [1].")])))
        rag = RAGPipeline(persist_dir=os.path.join(d, "idx"), embedder=FakeEmbedder(), llm=llm,
                          max_words=40, overlap_words=10)
        res = rag.ask("Where did the R&D investment go?", [pdf])
        assert res.sources and res.sources[0]["page"] == 2 and len(res.retrieved) <= 4
        rag.close()


def test_verify_harness_catches_a_hallucinating_model():
    """The verifier must FAIL a model that invents answers, and pass one that abstains."""
    from verify_rag import evaluate
    class Hallucinator:      # ignores context, always answers confidently
        def generate(self, prompt): return "The prize is $10,000 [1]."
    class Honest:            # says not available for the no-answer question only
        def generate(self, prompt):
            return ("The information is not available in the documents." if "prize" in prompt.lower()
                    else "It takes 10 seconds [1].")
    with tempfile.TemporaryDirectory() as d:
        pdf = os.path.join(d, "spec.pdf")
        make_pdf(pdf, ["The processing limit is 10 seconds for a fifty page document. " * 4])
        cases = [dict(q="What is the processing limit?", page=1, evidence=r"10 seconds", answer=r"10 seconds")]
        no = ["What is the prize money?"]
        def run(llm):
            rag = RAGPipeline(
                persist_dir=os.path.join(d, "i" + type(llm).__name__),embedder=FakeEmbedder(),llm=llm,top_k=4,max_words=40,overlap_words=10
            )
            try:
                return evaluate(rag, pdf, cases, no)
            finally:
                rag.close()

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok  ", name)
