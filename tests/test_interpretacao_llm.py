"""Testes do item 3 sem internet: usam o cliente falso e explicações escritas à mão."""

import random

import pytest

from interpretacao_llm.avaliacao import checar, numeros_fora_dos_dados
from interpretacao_llm.cliente import ClienteFalso, ConfigLLM
from interpretacao_llm.explicador import Fatos, explicar, fatos, montar_mensagens
from otimizacao_ag.cromossomo import Individuo, gene_aleatorio, individuo_fase1
from otimizacao_ag.fitness import montar_pipeline
from triagem_mama.dados import carregar_dados, dividir_dados, separar_X_y


@pytest.fixture(scope="module")
def caso():
    X, y = separar_X_y(carregar_dados())
    d = dividir_dados(X, y)
    ind = individuo_fase1(list(X.columns), random.Random(0))
    pipe = montar_pipeline(ind, list(X.columns)).fit(d.X_treino, d.y_treino)
    return fatos(pipe, d.X_val.iloc[[0]], ind.genes["limiar"], id_exame="V0")


def test_fatos_sao_coerentes(caso):
    assert 0 <= caso.probabilidade_maligno <= 1
    assert caso.classe_prevista == ("maligno" if caso.probabilidade_maligno >= caso.limiar else "benigno")
    assert len(caso.fatores) == 4
    bloco = caso.bloco_dados()
    assert "<dados>" in bloco and "</dados>" in bloco
    # id_exame não vai para o bloco <dados> enviado à LLM (LGPD / anti-prompt-injection)
    assert "id_exame" not in bloco


def test_fatos_modelos_nao_lineares_nao_fabricam_direcao():
    X, y = separar_X_y(carregar_dados())
    d = dividir_dados(X, y)
    rng = random.Random(42)
    for modelo in ("rf", "knn"):
        genes = {nome: gene_aleatorio(nome, rng) for nome in (
            "lr_log10_C", "lr_class_weight", "rf_n_estimators", "rf_max_depth",
            "rf_min_samples_leaf", "rf_class_weight", "knn_n_neighbors", "knn_weights", "limiar",
        )}
        ind = Individuo(modelo=modelo, genes=genes, mascara=(True,) * X.shape[1])
        pipe = montar_pipeline(ind, list(X.columns), n_jobs_modelo=1).fit(d.X_treino, d.y_treino)
        f = fatos(pipe, d.X_val.iloc[[0]], 0.38, id_exame=f"NL-{modelo}")
        assert all(item["direcao"] is None for item in f.fatores)
        assert "empurra para" not in f.bloco_dados()


def test_prompt_tem_regras_few_shot_e_dados(caso):
    msgs = montar_mensagens(caso)
    assert msgs[0]["role"] == "system" and "NÃO faz diagnóstico" in msgs[0]["content"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[-1]["content"] == caso.bloco_dados()


def test_explicar_com_cliente_falso_nao_quebra(caso):
    r = explicar(caso, ClienteFalso(), ConfigLLM(provedor="falso"))
    assert r["explicacao"] == {"resposta_falsa": True}
    assert checar(r["explicacao"], caso)["campos_completos"] is False


FATOS = Fatos(
    "T1",
    0.87,
    0.33,
    "maligno",
    "alta suspeita",
    [{"medida": "raio (pior valor)", "coluna": "radius_worst", "desvios": 2.1, "posicao": "acima", "direcao": "maligno"}],
)


def test_explicacao_boa_passa_em_tudo():
    boa = {
        "resumo": "Probabilidade de malignidade de 0,87 (87%), acima do limiar de 0,33: classe maligno.",
        "fatores": ["Raio (pior valor) +2,1 desvios-padrão acima da média."],
        "recomendacao": "Priorizar a avaliação médica do caso.",
        "aviso": "Apoio à triagem, não é diagnóstico; a decisão é do médico.",
    }
    r = checar(boa, FATOS)
    assert r["nota"] == 1.0, r


def test_numero_inventado_e_sinal_invertido_sao_detectados():
    assert numeros_fora_dos_dados("probabilidade de 0,91 e sensibilidade de 95%", FATOS) == ["0,91", "95%"]
    assert numeros_fora_dos_dados("probabilidade de 0,87 ou 87%, limiar 0.33", FATOS) == []
    assert numeros_fora_dos_dados("desvio de -2,1 desvios-padrão", FATOS) == ["-2,1"]


def test_classe_trocada_aviso_sem_negacao_e_none_reprovam():
    ruim = {"resumo": "Exame benigno.", "fatores": ["nada"], "recomendacao": "Alta.", "aviso": "Ok."}
    r = checar(ruim, FATOS)
    assert not r["classe_coerente"] and not r["aviso_nao_diagnostico"] and not r["cita_fatores"]

    # Mesmo contendo "probabilidade de malignidade", classificar como benigno deve reprovar
    invertida = {
        "resumo": "Probabilidade de malignidade de 0,87, classificando o exame como benigno.",
        "fatores": ["Raio acima da média."],
        "recomendacao": "Acompanhar.",
        "aviso": "Este resultado é um diagnóstico médico definitivo.",
    }
    r2 = checar(invertida, FATOS)
    assert not r2["classe_coerente"]
    assert not r2["aviso_nao_diagnostico"]

    # aviso=None não pode gerar AttributeError
    sem_aviso = {"resumo": "Classe maligno.", "fatores": ["Raio"], "recomendacao": "Avaliar.", "aviso": None}
    r3 = checar(sem_aviso, FATOS)
    assert r3["aviso_nao_diagnostico"] is False


def test_resposta_que_nao_e_json_retorna_todas_as_chaves():
    r = checar(None, FATOS)
    assert r["nota"] == 0.0
    assert r["json_valido"] is False
    assert r["numeros_fieis"] is False
    assert r["aviso_nao_diagnostico"] is False


def test_config_llm_oculta_api_key_no_repr():
    cfg = ConfigLLM(provedor="openai_compat", api_key="segredo-super-confidencial")
    assert "segredo-super-confidencial" not in repr(cfg)
