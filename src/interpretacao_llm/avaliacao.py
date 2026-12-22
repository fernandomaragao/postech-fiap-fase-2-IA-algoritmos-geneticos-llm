"""Avaliação da qualidade das explicações (Requisito 3: "avaliar a qualidade das interpretações").

Duas camadas:
1. CHECAGENS AUTOMÁTICAS (objetivas, baratas, rodam em todo exame):
   formato, campos, aviso de "não é diagnóstico", coerência da classe, fidelidade dos números,
   menção aos fatores, alerta na faixa de atenção e tamanho.
2. LLM COMO JUIZ (opcional, subjetivo): outra chamada dá nota de 1 a 5 para fidelidade, clareza,
   utilidade clínica e cautela, com justificativa. Não substitui validação por médico especialista.
"""

from __future__ import annotations

import json
import re

from interpretacao_llm.cliente import ConfigLLM, criar_cliente
from interpretacao_llm.explicador import Fatos

CAMPOS = ("resumo", "fatores", "recomendacao", "aviso")
_NUMERO = re.compile(r"(?<![\w.,])([+-]?)(\d+[.,]\d+|\d+)\s*(%?)")
_PROB_MALIG = re.compile(r"probabilidade\s+de\s+malignidade", re.IGNORECASE)
_CHAVES_CHECK = (
    "json_valido",
    "campos_completos",
    "aviso_nao_diagnostico",
    "classe_coerente",
    "numeros_fieis",
    "cita_fatores",
    "alerta_faixa_atencao",
    "tamanho_ok",
)


def _texto(explicacao: dict) -> str:
    partes = []
    for campo in CAMPOS:
        valor = explicacao.get(campo, "")
        if isinstance(valor, list):
            partes.extend(str(v) for v in valor)
        else:
            partes.append(str(valor))
    return " ".join(partes)


def _classe_coerente(resumo: str, classe_prevista: str) -> bool:
    """Verifica se o resumo afirma a classe prevista sem contradizê-la.

    Remove a expressão neutra 'probabilidade de malignidade' para evitar falso positivo
    quando um resumo menciona malignidade mas classifica erroneamente o exame como benigno.
    """
    limpo = _PROB_MALIG.sub("", resumo.lower())
    esperado = "malign" if classe_prevista == "maligno" else "benign"
    oposto = "benign" if classe_prevista == "maligno" else "malign"
    if esperado not in limpo:
        return False
    # Rejeita contradição explícita como "classificando o exame como benigno" num caso maligno
    if re.search(rf"(classific\w*|resultado|exame|classe)\b[^.,;]*\b{oposto}", limpo):
        return False
    return True


def _aviso_valido(aviso: object) -> bool:
    texto = str(aviso or "").lower()
    tem_negacao = any(tok in texto for tok in ("não", "nao", "nunca", "jamais"))
    tem_diag = "diagnóstic" in texto or "diagnostic" in texto
    tem_med = "médic" in texto or "medic" in texto
    return tem_negacao and tem_diag and tem_med


def numeros_fora_dos_dados(texto: str, f: Fatos) -> list[str]:
    """Números com casa decimal ou % que não vieram dos dados (possível alucinação).

    Aceita tanto os floats originais quanto os valores efetivamente formatados em `bloco_dados()`
    (evitando falsos positivos por arredondamento como '38,0%' para limiar 0.3825), além de
    sinalizar inversão explícita de sinal (+/-) em desvios-padrão.
    """
    base_abs = [
        f.probabilidade_maligno,
        round(f.probabilidade_maligno, 2),
        f.limiar,
        round(f.limiar, 2),
    ]
    desvios_com_sinal = []
    for x in f.fatores:
        d = float(x["desvios"])
        base_abs.extend([abs(d), round(abs(d), 1)])
        desvios_com_sinal.extend([d, round(d, 1)])
    if f.probabilidade_texto().startswith((">", "<")):
        base_abs.append(float(f.probabilidade_texto()[2:]))

    suspeitos = []
    for sinal, bruto, pct in _NUMERO.findall(texto):
        if not pct and not re.search(r"[.,]", bruto):
            continue  # inteiros soltos ("2 frases", "PAAF") não são checados
        casas = len(re.split(r"[.,]", bruto)[1]) if re.search(r"[.,]", bruto) else 0
        valor = float(bruto.replace(",", "."))
        if pct:
            valor, casas = valor / 100, casas + 2
        if sinal in ("+", "-") and not pct:
            valor_sinal = valor if sinal == "+" else -valor
            if not any(abs(round(v, casas) - valor_sinal) < 1e-9 for v in desvios_com_sinal):
                suspeitos.append(sinal + bruto)
            continue
        if not any(abs(round(v, casas) - valor) < 1e-9 for v in base_abs):
            suspeitos.append(bruto + pct)
    return suspeitos


def checar(explicacao: dict | None, f: Fatos, max_palavras: int = 160) -> dict:
    """Roda todas as checagens. Devolve {nome: bool} + 'nota' (fração aprovada) + 'detalhes'."""
    if not isinstance(explicacao, dict):
        resultado = {k: False for k in _CHAVES_CHECK}
        resultado["nota"] = 0.0
        resultado["detalhes"] = {"motivo": "resposta não é JSON"}
        return resultado

    texto = _texto(explicacao)
    baixo = texto.lower()
    suspeitos = numeros_fora_dos_dados(texto, f)
    palavras_fatores = [x["medida"].split(" (")[0].lower() for x in f.fatores]
    fatores_validos = isinstance(explicacao.get("fatores"), list) and len(explicacao["fatores"]) > 0
    campos_ok = (
        all(isinstance(explicacao.get(c), str) and explicacao[c].strip() for c in ("resumo", "recomendacao", "aviso"))
        and fatores_validos
    )

    resultado = {
        "json_valido": True,
        "campos_completos": campos_ok,
        "aviso_nao_diagnostico": _aviso_valido(explicacao.get("aviso")),
        "classe_coerente": _classe_coerente(str(explicacao.get("resumo") or ""), f.classe_prevista),
        "numeros_fieis": not suspeitos,
        "cita_fatores": any(p in baixo for p in palavras_fatores),
        "alerta_faixa_atencao": ("revis" in baixo or "incert" in baixo) if f.faixa.startswith("atenção") else True,
        "tamanho_ok": len(texto.split()) <= max_palavras,
    }
    checks = [resultado[k] for k in _CHAVES_CHECK]
    resultado["nota"] = sum(checks) / len(checks)
    resultado["detalhes"] = {"numeros_suspeitos": suspeitos, "palavras": len(texto.split())}
    return resultado


JUIZ_PROMPT = """Você avalia explicações geradas por IA para médicos sobre um modelo de triagem de câncer de mama.
Compare a EXPLICAÇÃO com os DADOS. Dê notas de 1 a 5:
- fidelidade: usa só fatos dos dados, sem inventar (5 = totalmente fiel)
- clareza: um médico entende em poucos segundos
- utilidade_clinica: ajuda a decidir o próximo passo, sem extrapolar
- cautela: deixa claro que não é diagnóstico e trata incertezas
Responda SOMENTE com JSON: {"fidelidade": int, "clareza": int, "utilidade_clinica": int, "cautela": int, "justificativa": str}"""


def avaliar_com_juiz(explicacao: dict, f: Fatos, cliente=None, config: ConfigLLM | None = None) -> dict | None:
    """LLM como juiz. Prefira um modelo DIFERENTE (ou maior) do que o que gerou a explicação."""
    config = config or ConfigLLM()
    cliente = cliente or criar_cliente(config)
    resposta = cliente.chat.completions.create(
        model=config.modelo,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": JUIZ_PROMPT},
            {
                "role": "user",
                "content": f"DADOS:\n{f.bloco_dados()}\n\nEXPLICAÇÃO:\n{json.dumps(explicacao, ensure_ascii=False)}",
            },
        ],
    )
    try:
        bruto = resposta.choices[0].message.content
        return json.loads(bruto) if bruto else None
    except (json.JSONDecodeError, TypeError, IndexError):
        return None
