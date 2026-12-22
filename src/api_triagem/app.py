"""API de triagem (Requisito 2: implantação stateless, monitoramento e base para escalabilidade).

Endpoints:
    POST /prever    -> probabilidade, classe e fatores (sem LLM, ~10 ms)
    POST /explicar  -> o mesmo + explicação em linguagem natural (LLM, Requisito 3)
    GET  /metricas  -> contadores de uso, latências (janela limitada) e distribuição das classes
    GET  /saude     -> verificação de vida/prontidão (usada pelo Docker/Kubernetes)

Rodar:
    uvicorn api_triagem.app:app --port 8000          # Swagger em http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
import uuid
from collections import Counter, deque
from contextlib import asynccontextmanager

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, FiniteFloat, field_validator

from interpretacao_llm.cliente import ConfigLLM, criar_cliente
from interpretacao_llm.explicador import explicar, fatos
from triagem_mama.config import PASTA_MODELOS

AVISO_CLINICO = "Apoio à triagem. Não é diagnóstico; a decisão é do médico."
MAX_LATENCIAS = 1000
MAX_CHAVES_MEDIDAS = 60


class _JsonFormatter(logging.Formatter):
    """Formata logs como JSON válido com escape seguro (evita log injection)."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "t": self.formatTime(record, "%Y-%m-%d %H:%M:%S"),
            "nivel": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        return json.dumps(payload, ensure_ascii=False)


def _configurar_log() -> logging.Logger:
    logger = logging.getLogger("api_triagem")
    logger.setLevel(os.getenv("LOG_LEVEL", "INFO"))
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(_JsonFormatter())
        logger.addHandler(handler)
    logger.propagate = False
    return logger


log = _configurar_log()

_ESTADO_LOCK = threading.Lock()
_CACHE_MODELO: dict | None = None
_CACHE_LLM: tuple[tuple, object] | None = None

estatisticas = {
    "requisicoes": Counter(),
    "classes": Counter(),
    "latencias_ms": deque(maxlen=MAX_LATENCIAS),
    "tokens_llm": 0,
    "erros_llm": 0,
}


def _carregar_modelo() -> dict:
    global _CACHE_MODELO
    if _CACHE_MODELO is None:
        with _ESTADO_LOCK:
            if _CACHE_MODELO is None:
                caminho = os.getenv("MODELO_PATH", str(PASTA_MODELOS / "modelo_triagem.joblib"))
                _CACHE_MODELO = joblib.load(caminho)
    return _CACHE_MODELO


def _obter_cliente_llm() -> tuple[ConfigLLM, object]:
    """Reutiliza o cliente OpenAI enquanto a configuração de ambiente não mudar."""
    global _CACHE_LLM
    cfg = ConfigLLM()
    assinatura = (cfg.provedor, cfg.api_key, cfg.base_url, cfg.modelo, cfg.timeout_s, cfg.max_retries)
    with _ESTADO_LOCK:
        if _CACHE_LLM is None or _CACHE_LLM[0] != assinatura:
            _CACHE_LLM = (assinatura, criar_cliente(cfg))
        return cfg, _CACHE_LLM[1]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    art = _carregar_modelo()
    _app.description = f"Modelo: {art['descricao']}. **Não é diagnóstico: a decisão é do médico.**"
    yield
    global _CACHE_LLM
    with _ESTADO_LOCK:
        if _CACHE_LLM is not None:
            close_fn = getattr(_CACHE_LLM[1], "close", None)
            if callable(close_fn):
                close_fn()
            _CACHE_LLM = None


app = FastAPI(
    title="Triagem de câncer de mama - apoio à decisão",
    description="API stateless de apoio à triagem. **Não é diagnóstico: a decisão é do médico.**",
    lifespan=lifespan,
)


def _sanitizar_erro(obj):
    """Converte floats não finitos (NaN/Inf) ou exceções para valores serializáveis em JSON."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _sanitizar_erro(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitizar_erro(v) for v in obj]
    if isinstance(obj, Exception):
        return str(obj)
    return obj


@app.exception_handler(RequestValidationError)
async def _erro_validacao(_request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": _sanitizar_erro(exc.errors())})


class Exame(BaseModel):
    id_exame: str = Field(
        default_factory=lambda: uuid.uuid4().hex[:8],
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9._-]+$",
        description="Identificador alfanumérico do exame (sem dados pessoais)",
    )
    medidas: dict[str, FiniteFloat] = Field(
        description="As 30 medidas finitas e não negativas do núcleo celular (mesmos nomes do dataset)"
    )

    @field_validator("medidas")
    @classmethod
    def validar_medidas(cls, valores: dict[str, float]) -> dict[str, float]:
        if len(valores) > MAX_CHAVES_MEDIDAS:
            raise ValueError(f"Quantidade excessiva de chaves em 'medidas' (máximo {MAX_CHAVES_MEDIDAS}).")
        negativas = [k for k, v in valores.items() if v < 0]
        if negativas:
            raise ValueError(f"Medidas não podem ser negativas: {negativas[:5]}")
        return valores


def _dataframe(exame: Exame, colunas: list[str]) -> pd.DataFrame:
    faltando = [c for c in colunas if c not in exame.medidas]
    if faltando:
        raise HTTPException(422, f"Medidas ausentes: {faltando[:5]}{'...' if len(faltando) > 5 else ''}")
    return pd.DataFrame([{c: exame.medidas[c] for c in colunas}])


def _registrar(rota: str, classe: str, inicio: float, tokens: int = 0, erro_llm: bool = False) -> float:
    ms = (time.perf_counter() - inicio) * 1000
    with _ESTADO_LOCK:
        estatisticas["requisicoes"][rota] += 1
        estatisticas["classes"][classe] += 1
        estatisticas["latencias_ms"].append(ms)
        estatisticas["tokens_llm"] += tokens
        if erro_llm:
            estatisticas["erros_llm"] += 1
    log.info("rota=%s classe=%s latencia_ms=%.1f tokens=%d erro_llm=%s", rota, classe, ms, tokens, erro_llm)
    return ms


@app.post("/prever")
def prever(exame: Exame):
    inicio = time.perf_counter()
    art = _carregar_modelo()
    f = fatos(art["pipeline"], _dataframe(exame, art["colunas_entrada"]), art["limiar"], id_exame=exame.id_exame)
    ms = _registrar("prever", f.classe_prevista, inicio)
    return {
        "id_exame": f.id_exame,
        "probabilidade_maligno": round(f.probabilidade_maligno, 4),
        "limiar": art["limiar"],
        "classe_prevista": f.classe_prevista,
        "faixa": f.faixa,
        "fatores": f.fatores,
        "latencia_ms": round(ms, 1),
        "aviso": AVISO_CLINICO,
    }


@app.post("/explicar")
def explicar_exame(exame: Exame):
    inicio = time.perf_counter()
    art = _carregar_modelo()
    f = fatos(art["pipeline"], _dataframe(exame, art["colunas_entrada"]), art["limiar"], id_exame=exame.id_exame)
    erro_llm = False
    try:
        cfg, cliente = _obter_cliente_llm()
        r = explicar(f, cliente=cliente, config=cfg)
        llm_status = "ok" if r["explicacao"] is not None else "resposta_invalida"
    except Exception as erro:  # LLM fora do ar não pode derrubar a previsão
        erro_llm = True
        llm_status = "indisponivel"
        log.warning("falha LLM: %s", str(erro)[:200])
        r = {"explicacao": None, "tokens": 0}
    ms = _registrar("explicar", f.classe_prevista, inicio, tokens=r.get("tokens", 0), erro_llm=erro_llm)
    return {
        "id_exame": f.id_exame,
        "probabilidade_maligno": round(f.probabilidade_maligno, 4),
        "limiar": art["limiar"],
        "classe_prevista": f.classe_prevista,
        "faixa": f.faixa,
        "fatores": f.fatores,
        "explicacao": r["explicacao"],
        "llm_status": llm_status,
        "latencia_ms": round(ms, 1),
        "aviso": AVISO_CLINICO,
    }


@app.get("/metricas")
def metricas():
    with _ESTADO_LOCK:
        req = dict(estatisticas["requisicoes"])
        classes = dict(estatisticas["classes"])
        lat = list(estatisticas["latencias_ms"])
        tokens = estatisticas["tokens_llm"]
        erros_llm = estatisticas["erros_llm"]
    total = sum(classes.values()) or 1
    return {
        "requisicoes": req,
        "distribuicao_classes": {k: round(v / total, 3) for k, v in classes.items()},
        "latencia_ms": {
            "media": round(float(np.mean(lat)), 1),
            "p95": round(float(np.percentile(lat, 95)), 1),
        }
        if lat
        else None,
        "tokens_llm": tokens,
        "erros_llm": erros_llm,
    }


@app.get("/saude")
def saude():
    art = _carregar_modelo()
    return {"status": "ok", "modelo": art["descricao"]}
