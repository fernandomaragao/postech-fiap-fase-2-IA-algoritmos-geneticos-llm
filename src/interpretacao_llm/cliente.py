"""Cliente único para LLMs com API compatível com a da OpenAI.

Permite trocar de provedor só mudando o arquivo .env, sem alterar código:

| Provedor        | Custo                  | LLM_BASE_URL                                               | Exemplo de LLM_MODELO     |
|-----------------|------------------------|------------------------------------------------------------|---------------------------|
| OpenAI          | pago                   | (deixe vazio)                                              | gpt-4o-mini               |
| Groq            | tem plano gratuito     | https://api.groq.com/openai/v1                             | openai/gpt-oss-120b       |
| Google Gemini   | tem plano gratuito     | https://generativelanguage.googleapis.com/v1beta/openai/   | gemini-2.5-flash          |
| Ollama (local)  | grátis, roda no seu PC | http://localhost:11434/v1                                  | llama3.2                  |
| Falso (testes)  | grátis, sem internet   | LLM_PROVEDOR=falso                                         | -                         |
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

try:
    from dotenv import load_dotenv

    for pasta in [Path.cwd(), *Path.cwd().parents]:
        if (pasta / ".env").exists():
            load_dotenv(pasta / ".env")
            break
except ImportError:  # python-dotenv é opcional
    pass

_HOSTS_LOCAIS = {"localhost", "127.0.0.1", "::1"}


def _eh_endpoint_local(url: str | None) -> bool:
    if not url:
        return False
    parsed = urlparse(url)
    return parsed.scheme == "http" and (parsed.hostname or "").lower() in _HOSTS_LOCAIS


@dataclass
class ConfigLLM:
    provedor: str = field(default_factory=lambda: os.getenv("LLM_PROVEDOR", "openai_compat"))
    api_key: str | None = field(
        default_factory=lambda: os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
        repr=False,
    )
    base_url: str | None = field(default_factory=lambda: os.getenv("LLM_BASE_URL") or None)
    modelo: str = field(default_factory=lambda: os.getenv("LLM_MODELO", "gpt-4o-mini"))
    temperatura: float = 0.2
    timeout_s: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT_S", "25")))
    max_retries: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "1")))
    max_tokens: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "600")))


def criar_cliente(config: ConfigLLM | None = None):
    """Devolve um cliente com a interface `client.chat.completions.create(...)` da OpenAI."""
    config = config or ConfigLLM()
    if config.provedor == "falso":
        return ClienteFalso()
    from openai import OpenAI

    chave = (config.api_key or "").strip()
    if (not chave or chave == "coloque_sua_chave_aqui") and not _eh_endpoint_local(config.base_url):
        raise RuntimeError(
            "Nenhuma chave válida encontrada. Crie um arquivo .env com LLM_API_KEY "
            "(veja .env.exemplo e src/interpretacao_llm/cliente.py) ou use LLM_PROVEDOR=falso para testes offline."
        )
    return OpenAI(
        api_key=chave or "ollama",
        base_url=config.base_url,
        timeout=config.timeout_s,
        max_retries=config.max_retries,
    )


def conversar(mensagens: list[dict], config: ConfigLLM | None = None, cliente=None, **kwargs) -> str:
    """Atalho: envia a lista de mensagens e devolve o texto da resposta."""
    config = config or ConfigLLM()
    cliente = cliente or criar_cliente(config)
    resposta = cliente.chat.completions.create(
        model=config.modelo,
        messages=mensagens,
        temperature=kwargs.pop("temperature", config.temperatura),
        **kwargs,
    )
    if not getattr(resposta, "choices", None):
        return ""
    return resposta.choices[0].message.content or ""


# ---------------------------------------------------------------------------
# Gancho opcional de embeddings para RAG (Módulo 3)
# ---------------------------------------------------------------------------
def criar_embeddings():
    """Devolve um objeto de embeddings configurado via EMB_PROVEDOR (requer extra opcional 'rag')."""
    provedor = os.getenv("EMB_PROVEDOR", "openai_compat")
    try:
        if provedor == "falso" or os.getenv("LLM_PROVEDOR") == "falso":
            from langchain_core.embeddings import DeterministicFakeEmbedding

            return DeterministicFakeEmbedding(size=256)
        if provedor == "local":
            return _EmbeddingsChromaLocal()
        from langchain_openai import OpenAIEmbeddings
    except ImportError as erro:
        raise ImportError(
            "Dependências opcionais de RAG/embeddings não instaladas (Módulo 3). "
            "Instale com: pip install -e '.[rag]'"
        ) from erro

    config = ConfigLLM()
    return OpenAIEmbeddings(
        model=os.getenv("EMB_MODELO", "text-embedding-3-small"),
        api_key=os.getenv("EMB_API_KEY") or config.api_key or "ollama",
        base_url=os.getenv("EMB_BASE_URL") or config.base_url,
        check_embedding_ctx_length=False,
    )


class _EmbeddingsChromaLocal:
    """Adapta o embedding padrão do Chroma para a interface de embeddings."""

    def __init__(self):
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        self._fn = DefaultEmbeddingFunction()

    def embed_documents(self, textos):
        return [list(map(float, v)) for v in self._fn(list(textos))]

    def embed_query(self, texto):
        return self.embed_documents([texto])[0]


# ---------------------------------------------------------------------------
# Cliente falso para testes automatizados sem internet e sem chave
# ---------------------------------------------------------------------------
class ClienteFalso:
    def __init__(self):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.chamadas: list[dict] = []

    def _create(self, model=None, messages=None, tools=None, **kwargs):
        messages = messages or []
        self.chamadas.append({"model": model, "messages": messages, "tools": tools, **kwargs})
        ultima = messages[-1] if messages else {"role": "user", "content": ""}
        ultima_conteudo = ultima["content"] if isinstance(ultima, dict) else ultima.content
        if tools and (ultima.get("role") if isinstance(ultima, dict) else ultima.role) == "user":
            funcao = tools[0]["function"]
            args = {nome: "VALOR_DE_TESTE" for nome in funcao["parameters"].get("required", [])}
            chamada = SimpleNamespace(
                id="call_teste",
                type="function",
                function=SimpleNamespace(name=funcao["name"], arguments=json.dumps(args)),
            )
            mensagem = SimpleNamespace(role="assistant", content=None, tool_calls=[chamada])
        else:
            texto = f"[resposta falsa] Recebi {len(messages)} mensagem(ns). Início da última: {str(ultima_conteudo)[:80]!r}"
            if kwargs.get("response_format", {}).get("type") == "json_object":
                texto = json.dumps({"resposta_falsa": True})
            mensagem = SimpleNamespace(role="assistant", content=texto, tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=mensagem, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0, total_tokens=0),
        )
