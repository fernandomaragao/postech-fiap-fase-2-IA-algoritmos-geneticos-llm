"""Treina o modelo que a API vai servir e salva em models/modelo_triagem.joblib.

Uso:
    python scripts/treinar_modelo_final.py                                                     # campeão da Fase 1
    python scripts/treinar_modelo_final.py --melhor-json reports/experimentos/E1_pop10_mut_fraca_s2_melhor.json

O artefato guarda o pipeline treinado, o limiar e a descrição (lido pela API em src/api_triagem/app.py).
Treina só com o TREINO: a validação e o teste continuam intocados para a avaliação final.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import joblib

from otimizacao_ag.cromossomo import ESPACO, MODELOS, Individuo, gene_aleatorio, individuo_fase1
from otimizacao_ag.fitness import montar_pipeline
from triagem_mama.config import PASTA_MODELOS
from triagem_mama.dados import carregar_dados, dividir_dados, separar_X_y

CAMINHO = PASTA_MODELOS / "modelo_triagem.joblib"


def individuo_do_json(caminho: str, colunas: list[str]) -> Individuo:
    """Reconstrói o indivíduo a partir do *_melhor.json salvo pelo AG."""
    dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
    rng = random.Random(0)
    genes = {nome: gene_aleatorio(nome, rng) for nome in ESPACO}  # genes inativos: qualquer valor
    hp, modelo = dados["hiperparametros"], dados["modelo"]
    if modelo not in MODELOS:
        raise ValueError(f"Modelo inválido no JSON: {modelo!r} (esperado um de {MODELOS})")
    if modelo == "lr":
        if hp["C"] <= 0:
            raise ValueError(f"Hiperparâmetro C deve ser positivo: {hp['C']}")
        genes.update({"lr_log10_C": math.log10(hp["C"]), "lr_class_weight": hp["class_weight"]})
    elif modelo == "rf":
        genes.update({f"rf_{k}": v for k, v in hp.items()})
    else:
        genes.update({f"knn_{k}": v for k, v in hp.items()})
    genes["limiar"] = float(dados["limiar"])
    features_json = set(dados["features"])
    desconhecidas = features_json - set(colunas)
    if desconhecidas:
        raise ValueError(f"Features desconhecidas no JSON: {sorted(desconhecidas)}")
    mascara = tuple(c in features_json for c in colunas)
    if not any(mascara):
        raise ValueError("Nenhuma feature ativa encontrada no JSON do indivíduo.")
    return Individuo(modelo=modelo, genes=genes, mascara=mascara)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--melhor-json", help="arquivo *_melhor.json gerado pelo AG (padrão: campeão da Fase 1)")
    p.add_argument("--saida", default=str(CAMINHO), help="caminho de saída do arquivo .joblib")
    args = p.parse_args()

    X, y = separar_X_y(carregar_dados())
    d = dividir_dados(X, y)
    colunas = list(X.columns)
    ind = individuo_do_json(args.melhor_json, colunas) if args.melhor_json else individuo_fase1(colunas, random.Random(0))
    # n_jobs_modelo=1 evita disputa de threads em inferência concorrente na API
    pipeline = montar_pipeline(ind, colunas, n_jobs_modelo=1).fit(d.X_treino, d.y_treino)

    destino = Path(args.saida)
    destino.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "limiar": ind.genes["limiar"], "descricao": ind.descricao(),
                 "colunas_entrada": colunas}, destino)
    print(f"Salvo em {destino}: {ind.descricao()}")


if __name__ == "__main__":
    main()
