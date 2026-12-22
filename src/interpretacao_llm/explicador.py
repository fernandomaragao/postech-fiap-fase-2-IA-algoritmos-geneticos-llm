"""Item 3 do Projeto 1: uma LLM explica para o médico o resultado do modelo de triagem.

Princípio de segurança: a LLM NUNCA calcula nada. Todos os números (probabilidade, limiar,
fatores) são calculados aqui, em Python, e entregues prontos no prompt. A LLM só traduz
números em linguagem clínica. Isso reduz alucinação e torna a resposta verificável.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from interpretacao_llm.cliente import ConfigLLM, criar_cliente
from triagem_mama.config import CLASSE_POSITIVA

log = logging.getLogger(__name__)

# Faixa de atenção proposta na Fase 1: probabilidades intermediárias pedem revisão cuidadosa
FAIXA_ATENCAO = (0.20, 0.50)

NOMES_PT = {
    "radius": "raio",
    "texture": "textura",
    "perimeter": "perímetro",
    "area": "área",
    "smoothness": "suavidade",
    "compactness": "compacidade",
    "concavity": "concavidade",
    "concave points": "pontos côncavos",
    "symmetry": "simetria",
    "fractal_dimension": "dimensão fractal",
}
SUFIXOS_PT = {"mean": "média", "se": "erro padrão", "worst": "pior valor"}
_BLOCO_JSON = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def nome_legivel(coluna: str) -> str:
    medida, _, estat = coluna.rpartition("_")
    return f"{NOMES_PT.get(medida, medida)} ({SUFIXOS_PT.get(estat, estat)})"


@dataclass
class Fatos:
    id_exame: str
    probabilidade_maligno: float
    limiar: float
    classe_prevista: str
    faixa: str
    fatores: list[dict] = field(default_factory=list)

    def probabilidade_texto(self) -> str:
        """Evita mostrar 0.00 ou 1.00: um modelo estatístico não tem certeza absoluta."""
        if self.probabilidade_maligno > 0.99:
            return "> 0.99"
        if self.probabilidade_maligno < 0.01:
            return "< 0.01"
        return f"{self.probabilidade_maligno:.2f}"

    def bloco_dados(self) -> str:
        """Dados entre delimitadores: a LLM só pode usar o que está aqui.

        Nota de segurança/LGPD: `id_exame` não é enviado à LLM externa (evita prompt injection
        por quebra de delimitador e reduz exposição de identificadores).
        """
        linhas = [
            f"probabilidade_maligno: {self.probabilidade_texto()}",
            f"limiar_de_decisao: {self.limiar:.2f}",
            f"classe_prevista: {self.classe_prevista}",
            f"faixa: {self.faixa}",
            "fatores_que_mais_pesaram:",
        ]
        for f in self.fatores:
            pos = f["posicao"]
            pos_txt = "na média" if pos == "na média" else f"{pos} da média"
            base = f"  - {f['medida']}: {pos_txt} ({f['desvios']:+.1f} desvios-padrão)"
            if f.get("direcao"):
                base += f", empurra para {f['direcao']}"
            linhas.append(base)
        return "<dados>\n" + "\n".join(linhas) + "\n</dados>"


def fatos(pipeline, exame: pd.DataFrame, limiar: float, id_exame: str = "exame", n_fatores: int = 4) -> Fatos:
    """Extrai do modelo os fatos que a LLM vai explicar.

    Contribuição de cada medida:
    - Regressão Logística (`coef_`): coeficiente x valor padronizado (exato, com direção clínica);
    - outros modelos (RF, KNN): valor padronizado (desvio em relação à média), sem fabricar direção causal.
    """
    idx = list(pipeline.classes_).index(CLASSE_POSITIVA)
    prob = float(pipeline.predict_proba(exame)[0, idx])
    prepro = pipeline.named_steps["preprocessador"]
    colunas = list(prepro.get_feature_names_out())
    z = prepro.transform(exame)[0]
    clf = pipeline.named_steps["classificador"]

    tem_coef = hasattr(clf, "coef_")
    if tem_coef:
        sinal = 1 if clf.classes_[1] == CLASSE_POSITIVA else -1
        contrib = sinal * clf.coef_[0] * z
    else:
        contrib = z
    ordem = np.argsort(-np.abs(contrib))[:n_fatores]

    fatores = []
    for i in ordem:
        zi = float(z[i])
        if zi > 0:
            posicao = "acima"
        elif zi < 0:
            posicao = "abaixo"
        else:
            posicao = "na média"
        direcao: str | None = None
        if tem_coef and contrib[i] != 0:
            direcao = "maligno" if contrib[i] > 0 else "benigno"
        fatores.append({
            "medida": nome_legivel(colunas[i]),
            "coluna": colunas[i],
            "desvios": zi,
            "posicao": posicao,
            "direcao": direcao,
        })

    if FAIXA_ATENCAO[0] <= prob <= FAIXA_ATENCAO[1]:
        faixa = "atenção (resultado intermediário, revisar com cuidado)"
    elif prob > FAIXA_ATENCAO[1]:
        faixa = "alta suspeita"
    else:
        faixa = "baixa suspeita"
    return Fatos(id_exame, prob, limiar, "maligno" if prob >= limiar else "benigno", faixa, fatores)


SYSTEM_PROMPT = """Você é um assistente que explica, para MÉDICOS, o resultado de um modelo de machine learning \
de apoio à triagem de nódulos de mama (exame citológico por punção aspirativa com agulha fina, PAAF).

REGRAS OBRIGATÓRIAS:
1. O modelo NÃO faz diagnóstico. A decisão é sempre do médico. Diga isso no campo "aviso".
2. Use SOMENTE os números e fatos dentro de <dados>. Não calcule, não arredonde de outro jeito, não invente valores.
3. Não cite estudos, diretrizes ou estatísticas que não estejam em <dados>.
4. Se a faixa for "atenção", destaque a incerteza e recomende revisão cuidadosa.
5. Português técnico e objetivo. No máximo 2 frases por campo.

Responda SOMENTE com um JSON neste formato:
{"resumo": str, "fatores": [str, ...], "recomendacao": str, "aviso": str}"""

EXEMPLO_DADOS = """<dados>
probabilidade_maligno: 0.07
limiar_de_decisao: 0.33
classe_prevista: benigno
faixa: baixa suspeita
fatores_que_mais_pesaram:
  - raio (pior valor): abaixo da média (-1.2 desvios-padrão), empurra para benigno
  - pontos côncavos (média): abaixo da média (-0.9 desvios-padrão), empurra para benigno
</dados>"""

EXEMPLO_RESPOSTA = json.dumps({
    "resumo": "O modelo estimou probabilidade de malignidade de 0,07, abaixo do limiar de 0,33, classificando o exame como benigno (baixa suspeita).",
    "fatores": [
        "Raio (pior valor) abaixo da média (-1,2 desvios-padrão), empurrando para benigno.",
        "Pontos côncavos (média) abaixo da média (-0,9 desvios-padrão), empurrando para benigno.",
    ],
    "recomendacao": "Resultado compatível com baixa suspeita; seguir a conduta clínica habitual conforme avaliação médica.",
    "aviso": "Este é um apoio à triagem e não um diagnóstico; a decisão final é do médico.",
}, ensure_ascii=False)


def montar_mensagens(f: Fatos, usar_few_shot: bool = True) -> list[dict]:
    mensagens = [{"role": "system", "content": SYSTEM_PROMPT}]
    if usar_few_shot:
        mensagens += [{"role": "user", "content": EXEMPLO_DADOS}, {"role": "assistant", "content": EXEMPLO_RESPOSTA}]
    mensagens.append({"role": "user", "content": f.bloco_dados()})
    return mensagens


def _parse_json_dict(bruto: str) -> dict | None:
    texto = bruto.strip()
    match = _BLOCO_JSON.search(texto)
    if match:
        texto = match.group(1).strip()
    try:
        parsed = json.loads(texto)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def explicar(f: Fatos, cliente=None, config: ConfigLLM | None = None, usar_few_shot: bool = True) -> dict:
    """Chama a LLM e devolve {"explicacao": dict | None, "bruto": str, "tokens": int, "latencia_s": float}."""
    config = config or ConfigLLM()
    cliente = cliente or criar_cliente(config)
    inicio = time.perf_counter()
    resposta = cliente.chat.completions.create(
        model=config.modelo,
        messages=montar_mensagens(f, usar_few_shot),
        temperature=config.temperatura,
        max_tokens=config.max_tokens,
        response_format={"type": "json_object"},
    )
    bruto = (resposta.choices[0].message.content or "") if getattr(resposta, "choices", None) else ""
    latencia = time.perf_counter() - inicio
    explicacao = _parse_json_dict(bruto)
    uso = getattr(resposta, "usage", None)
    tokens = getattr(uso, "total_tokens", 0) if uso else 0
    log.info(
        "LLM %s | %d tokens | %.2fs | json_ok=%s",
        config.modelo,
        tokens,
        latencia,
        explicacao is not None,
    )
    return {"explicacao": explicacao, "bruto": bruto, "tokens": tokens, "latencia_s": latencia}
