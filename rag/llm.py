"""LLM backends: Ollama (local), Gemini and OpenAI.

All three are plain HTTPS/JSON calls via the standard library, so this mode adds
no extra dependencies. API keys are read from environment variables:
  GEMINI_API_KEY (or GOOGLE_API_KEY)  -> provider "gemini"
  OPENAI_API_KEY                      -> provider "openai"
  (nothing)                           -> provider "ollama" (http://localhost:11434)

Model names change often; override with --llm_model or RAG_LLM_MODEL.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Dict, Optional

DEFAULT_MODELS = {
    "ollama": "llama3.2",
    "gemini": "gemini-flash-latest",
    "langchain-gemini": "gemini-flash-latest",
    "openai": "gpt-4o-mini",
}
TEMPERATURE = 0.1


class LLMError(RuntimeError):
    pass


def _post_json(url: str, payload: dict, headers: Optional[Dict[str, str]] = None, timeout: int = 180) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:500]
        raise LLMError(f"HTTP {e.code} from {url.split('?')[0]}: {body}") from None
    except urllib.error.URLError as e:
        raise LLMError(f"Could not reach {url.split('?')[0]}: {e.reason}") from None


class OllamaLLM:
    def __init__(self, model: str):
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        if not host.startswith("http"):
            host = "http://" + host
        self.url = host.rstrip("/") + "/api/generate"
        self.model = model

    def generate(self, prompt: str) -> str:
        try:
            data = _post_json(
                self.url,
                {"model": self.model, "prompt": prompt, "stream": False,
                 "options": {"temperature": TEMPERATURE}},
            )
        except LLMError as e:
            raise LLMError(f"{e}\nIs Ollama running and is the model pulled? "
                           f"Try: ollama pull {self.model}") from None
        return data.get("response", "").strip()


class GeminiLLM:
    def __init__(self, model: str):
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise LLMError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) to use the Gemini provider.")
        self.key, self.model = key, model

    def generate(self, prompt: str) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        data = _post_json(
            url,
            {"contents": [{"parts": [{"text": prompt}]}],
             "generationConfig": {"temperature": TEMPERATURE}},
            headers={"x-goog-api-key": self.key},
        )
        try:
            parts = data["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError):
            raise LLMError(f"Gemini returned no answer: {json.dumps(data)[:400]}") from None
        return "".join(p.get("text", "") for p in parts).strip()


class OpenAILLM:
    def __init__(self, model: str):
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise LLMError("Set OPENAI_API_KEY to use the OpenAI provider.")
        self.key, self.model = key, model

    def generate(self, prompt: str) -> str:
        data = _post_json(
            "https://api.openai.com/v1/chat/completions",
            {"model": self.model, "temperature": TEMPERATURE,
             "messages": [{"role": "user", "content": prompt}]},
            headers={"Authorization": f"Bearer {self.key}"},
        )
        try:
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError):
            raise LLMError(f"OpenAI returned no answer: {json.dumps(data)[:400]}") from None


class LangChainGeminiLLM:
    """Gemini through LangChain:  ChatPromptTemplate | ChatGoogleGenerativeAI | StrOutputParser.

    Needs Python >= 3.10 and:  pip install -r rag/requirements-langchain.txt
    """

    def __init__(self, model: str, chat_model=None):
        try:
            from langchain_core.output_parsers import StrOutputParser
            from langchain_core.prompts import ChatPromptTemplate
        except ImportError:
            raise LLMError("LangChain is not installed. Run: pip install -r rag/requirements-langchain.txt "
                           "(requires Python >= 3.10).") from None
        from .prompt import NOT_FOUND, TEMPLATE

        if chat_model is None:     # tests inject a fake chat model instead
            key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not key:
                raise LLMError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) to use the langchain-gemini provider.")
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
            except ImportError:
                raise LLMError("Run: pip install -r rag/requirements-langchain.txt") from None
            chat_model = ChatGoogleGenerativeAI(model=model, google_api_key=key, temperature=TEMPERATURE)

        prompt = ChatPromptTemplate.from_template(TEMPLATE).partial(not_found=NOT_FOUND)
        self.chain = prompt | chat_model | StrOutputParser()
        self.model = model

    def answer(self, question: str, chunks) -> str:
        from .prompt import format_context
        try:
            return self.chain.invoke({"context": format_context(chunks), "question": question.strip()}).strip()
        except Exception as e:   # surface provider errors (quota, bad model name, ...) cleanly
            raise LLMError(f"LangChain/Gemini call failed: {type(e).__name__}: {str(e)[:400]}") from None


_PROVIDERS = {"ollama": OllamaLLM, "gemini": GeminiLLM, "langchain-gemini": LangChainGeminiLLM, "openai": OpenAILLM}


def detect_provider() -> str:
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return "gemini"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return "ollama"


def get_llm(provider: Optional[str] = None, model: Optional[str] = None):
    provider = (provider or detect_provider()).lower()
    if provider not in _PROVIDERS:
        raise LLMError(f"Unknown provider '{provider}'. Choose from: {', '.join(_PROVIDERS)}")
    model = model or os.environ.get("RAG_LLM_MODEL") or DEFAULT_MODELS[provider]
    return _PROVIDERS[provider](model)
