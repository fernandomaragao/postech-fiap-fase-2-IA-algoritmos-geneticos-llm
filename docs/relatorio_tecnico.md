# Relatório Técnico — Tech Challenge Fase 2 (Projeto 1)
## Otimização de Modelos de Diagnóstico com Algoritmos Genéticos e Interpretação com LLM

**Grupo:** [PREENCHER nomes e RMs]  
**Repositório:** https://github.com/fernandoapaiva-dotcom/postech-fiap-fase-2-IA-algoritmos-geneticos-llm  
**Vídeo:** [PREENCHER link do YouTube/Vimeo, não listado]

> **Aviso clínico:** sistema acadêmico de apoio à triagem. **Não realiza diagnóstico**; a decisão final é sempre do médico.

---

## 1. Contexto e objetivo

Na Fase 1, o grupo construiu um modelo de apoio à triagem de câncer de mama sobre o dataset *Breast Cancer Wisconsin (Diagnostic)* (569 exames, 30 medidas do núcleo celular obtidas por PAAF). O campeão foi uma **Regressão Logística com 24 medidas e limiar 0,33**, escolhida por **recall** e **F2** (minimizar falsos negativos).

Na Fase 2 (Projeto 1), evoluímos essa solução em três frentes:
1. **Otimização via Algoritmo Genético (AG)** de modelos, hiperparâmetros, seleção de medidas e limiar.
2. **Escalabilidade automática, monitoramento e documentação arquitetural** (MLflow, API *stateless* em Docker + Kubernetes HPA e logs estruturados).
3. **Interpretação clínica com LLM**, transformando os números do modelo em explicações acionáveis e auditáveis para médicos.

**Protocolo experimental (idêntico à Fase 1 para comparação justa):**
- divisão estratificada 70/15/15 (treino/validação/teste, `seed=42`);
- `StandardScaler` encapsulado no `Pipeline` dentro da validação cruzada de 5 dobras (sem *data leakage*);
- o AG enxerga apenas o **treino**; o vencedor é escolhido na **validação** por regra fixa definida previamente;
- o **teste** é avaliado **uma única vez**, protegido por trava (`reports/TESTE_JA_AVALIADO.json`).

---

## 2. Implementação do Algoritmo Genético

![Fluxo do Algoritmo Genético e protocolo experimental](diagramas/02_fluxo_ag_validacao.png)

*Figura 1: protocolo de divisão estratificada, anatomia do cromossomo híbrido, ciclo evolutivo e resumo comparativo.*

### 2.1 Codificação (cromossomo híbrido — DA-01)

Como o modelo da Fase 1 já atingia AUC-ROC de 0,999, otimizar apenas o parâmetro `C` deixaria pouco espaço para ganho. Cada indivíduo codifica um pipeline completo:

| Parte | Tipo de gene | Espaço de busca |
|---|---|---|
| Tipo de modelo | categórico | Regressão Logística (`lr`), Random Forest (`rf`), KNN (`knn`) |
| LR: `C` | real ($\log_{10}$) | $10^{-3}$ a $10^{2}$ |
| LR / RF: `class_weight` | categórico | `None`, `balanced` |
| RF: `n_estimators`, `max_depth`, `min_samples_leaf` | inteiros | 50–300, 2–20, 1–10 |
| KNN: `n_neighbors`, `weights` | inteiro, categórico | 3–25; `uniform`, `distance` |
| Máscara de medidas | 30 bits | usa / descarta cada medida (reparo garante ≥ 1 ativa) |
| Limiar de decisão | real | 0,10 a 0,70 |

Todos os genes existem em todos os indivíduos (apenas os do modelo ativo são aplicados), garantindo que o cruzamento entre famílias diferentes produza sempre indivíduos válidos.

### 2.2 Operadores e função fitness (DA-02)

- **Seleção:** torneio de tamanho 3 (roleta descartada porque os valores de F2 ficam concentrados entre 0,90 e 0,96).
- **Cruzamento (taxa 0,9):** uniforme para categóricos, inteiros e máscara binária; aritmético convexo ($\alpha$ aleatório) para reais.
- **Mutação:** gaussiana com *clip* para reais/inteiros, sorteio para categóricos, *bit flip* (5%) na máscara e troca de modelo (10%).
- **Elitismo e *hotstart*:** os 2 melhores passam intactos por geração; o campeão da Fase 1 entra na população inicial.
- **Parada:** até 15 gerações ou 8 gerações consecutivas sem melhora.
- **Fitness:** $\text{fitness} = \text{F2}_{\text{CV5 (treino)}} - 0{,}02 \times \frac{\text{medidas usadas}}{30}$, com cache de indivíduos repetidos e avaliação paralela por geração (`joblib`).

### 2.3 Experimentos (3 configurações × 3 sementes)

| Experimento | População | Prob. mutação/gene | Intensidade | Sementes |
|---|---:|---:|---:|---|
| E1 (`E1_pop10_mut_fraca`) | 10 | 0,10 | 0,05 | 1, 2, 3 |
| E2 (`E2_pop20_mut_media`) | 20 | 0,20 | 0,15 | 1, 2, 3 |
| E3 (`E3_pop30_mut_forte`) | 30 | 0,40 | 0,30 | 1, 2, 3 |

**Média das 3 sementes por configuração** (`dp` = desvio padrão; `treinos` = avaliações de fitness, cada uma com 5 treinos da CV):

| experimento | fitness_cv | fitness_cv_dp | recall_val | f2_val | fn_val | medidas | treinos | tempo_s |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| E1_pop10_mut_fraca | 0,962 | 0,001 | 0,979 | 0,973 | 0,667 | 13,667 | 113,667 | 14,767 |
| E2_pop20_mut_media | 0,963 | 0,004 | 0,969 | 0,951 | 1,000 | 12,667 | 257,667 | 18,467 |
| E3_pop30_mut_forte | 0,964 | 0,005 | 0,938 | 0,926 | 2,000 | 15,667 | 416,667 | 29,600 |

**Todas as 9 execuções:**

| experimento | seed | fitness_cv | recall_val | f2_val | fn_val | fp_val | n_features | treinos | tempo_s | descrição |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| E1_pop10_mut_fraca | 1 | 0,9623 | 1,0000 | 0,9877 | 0 | 2 | 14 | 114 | 17,5 | LR(C=1.37, class_weight=None) · 14 features · limiar 0.36 |
| E1_pop10_mut_fraca | 2 | 0,9624 | 1,0000 | 0,9877 | 0 | 2 | 12 | 113 | 18,4 | LR(C=0.378, class_weight=balanced) · 12 features · limiar 0.38 |
| E1_pop10_mut_fraca | 3 | 0,9604 | 0,9375 | 0,9434 | 2 | 1 | 15 | 114 | 8,4 | LR(C=0.747, class_weight=None) · 15 features · limiar 0.33 |
| E2_pop20_mut_media | 1 | 0,9679 | 0,9375 | 0,9202 | 2 | 5 | 12 | 262 | 17,5 | LR(C=4.56, class_weight=balanced) · 12 features · limiar 0.28 |
| E2_pop20_mut_media | 2 | 0,9610 | 1,0000 | 0,9816 | 0 | 3 | 14 | 245 | 14,3 | LR(C=0.325, class_weight=balanced) · 14 features · limiar 0.39 |
| E2_pop20_mut_media | 3 | 0,9610 | 0,9688 | 0,9509 | 1 | 4 | 12 | 266 | 23,6 | LR(C=1.11, class_weight=balanced) · 12 features · limiar 0.38 |
| E3_pop30_mut_forte | 1 | 0,9603 | 0,9062 | 0,9006 | 3 | 4 | 17 | 420 | 29,5 | LR(C=4.23, class_weight=None) · 17 features · limiar 0.35 |
| E3_pop30_mut_forte | 2 | 0,9632 | 0,9375 | 0,9259 | 2 | 4 | 15 | 416 | 28,8 | LR(C=1.12, class_weight=None) · 15 features · limiar 0.26 |
| E3_pop30_mut_forte | 3 | 0,9700 | 0,9688 | 0,9509 | 1 | 4 | 15 | 414 | 30,5 | LR(C=7.06, class_weight=balanced) · 15 features · limiar 0.25 |

![Convergência e diversidade por geração](../reports/figuras/convergencia_diversidade.png)

*Figura 2: melhor fitness por geração (esquerda) e fração de indivíduos únicos na população (direita), média de 3 sementes por configuração.*

**Principais achados:**
- **Convergência para Regressão Logística com menos medidas:** todas as 9 execuções terminaram em LR usando entre 12 e 17 medidas (contra 24 na Fase 1).
- **Sobreajuste à validação cruzada no E3:** E3 obteve o maior fitness em CV (média 0,964; pico 0,970 na seed 3), mas o **pior recall na validação** (média 0,938; 2 FN em média). Após ~417 avaliações nas mesmas 5 dobras, a busca agressiva memoriza ruído das dobras; E1 (busca conservadora) generalizou melhor.
- **Parada por estagnação e custo:** E2 seed 2 encerrou na geração 13 após 8 gerações sem melhora (fitness travado em 0,9610). Em média, cada execução fez 263 avaliações (~1.313 treinos em CV5), contra 250 treinos do `GridSearchCV` da Fase 1 — explorando um espaço ordens de magnitude maior ($2^{30}$ máscaras + limiar conjunto).

---

## 3. Comparativo: modelo original × otimizado

### 3.1 Escolha na validação

**Regra pré-definida:** maior recall (M) → maior F2 → menos medidas → maior fitness em CV.  
**Vencedor:** `E1_pop10_mut_fraca` (semente 2) — `LR(C=0.378, class_weight=balanced) · 12 features · limiar 0.38`.

| Modelo | Medidas | Recall (M) | F2 (M) | Precisão (M) | FN | FP |
|---|---:|---:|---:|---:|---:|---:|
| Fase 1 (`GridSearchCV` + limiar 0,33) | 24 | 1,000 | 0,988 | 0,941 | 0 | 2 |
| **AG vencedor (E1, seed 2 · limiar 0,38)** | **12** | **1,000** | **0,988** | **0,941** | **0** | **2** |

Entre E1 seed 1 (14 medidas) e E1 seed 2 (12 medidas), empatadas em recall e F2 na validação, a seed 2 venceu pela parcimônia. As 12 medidas mantidas eliminam redundâncias geométricas entre raio, perímetro e área:
- **Média:** `texture_mean`, `perimeter_mean`, `area_mean`
- **Erro padrão:** `radius_se`, `texture_se`, `compactness_se`, `concavity_se`
- **Pior valor:** `radius_worst`, `texture_worst`, `smoothness_worst`, `symmetry_worst`, `fractal_dimension_worst`

![MLflow: artefato do melhor indivíduo](../reports/prints/print_3_artefato_vencedor.jpg)

*Print 3: configuração, hiperparâmetros e limiar do vencedor registrados no MLflow.*

![MLflow: 12 medidas selecionadas](../reports/prints/print_3b_features_vencedor.jpg)

*Print 3b: lista das 12 medidas selecionadas pelo AG vencedor.*

### 3.2 Avaliação final no teste (uma única vez)

| Modelo | Medidas | Recall (M) | Precisão (M) | F1 (M) | F2 (M) | Accuracy | FN | FP | AUC-ROC | AP |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fase 1 (`GridSearchCV` + limiar) | 24 | 0,969 | 0,969 | 0,969 | 0,969 | 0,977 | 1 | 1 | 0,999 | 0,999 |
| **AG (E1_pop10_mut_fraca, seed 2)** | **12** | **1,000** | **0,941** | **0,970** | **0,988** | **0,977** | **0** | **2** | **1,000** | **1,000** |

![Comparativo no teste: Fase 1 × AG](../reports/figuras/comparativo_teste.png)

*Figura 3: comparativo de métricas no conjunto de teste.*

No teste, o modelo otimizado zerou os falsos negativos (recall 1,000 vs. 0,969) com metade das medidas (12 vs. 24), ao custo de 1 falso positivo extra (troca clinicamente favorável em triagem). Com apenas **32 malignos** no teste (cada exame equivale a ~3,1 pontos de recall), a diferença de 1 exame **não é estatisticamente conclusiva** — a conclusão rigorosa é que o AG manteve desempenho equivalente com **metade das variáveis**.

---

## 4. Integração com LLM para interpretação clínica (DA-03)

### 4.1 Abordagem e prompt engineering

- **Separação de responsabilidades:** o Python calcula probabilidade, limiar, faixa de suspeita e os 4 fatores mais influentes (em LR: coeficiente × valor padronizado). A LLM recebe esses fatos prontos entre `<dados>...</dados>` e apenas redige o texto clínico em JSON (`resumo`, `fatores`, `recomendacao`, `aviso`).
- **Provedor desacoplado:** cliente OpenAI-compatível (`src/interpretacao_llm/cliente.py`) configurado via `.env`. Nos experimentos usamos **Groq** com `openai/gpt-oss-120b` (após descontinuação do `llama-3.3-70b-versatile`), mantendo compatibilidade direta com OpenAI, Gemini e Ollama local.
- **Técnicas de prompt (`src/interpretacao_llm/explicador.py`):** persona clínica, regras numeradas explícitas (não diagnosticar, não inventar números, destacar incerteza na faixa de atenção, máximo de 2 frases por campo), delimitadores `<dados>`, *few-shot*, `response_format=json_object` e temperatura 0,2.
- **Base para o Módulo 3:** a estrutura de `<dados>` desacoplada permite anexar trechos de protocolos e laudos recuperados via **RAG** sem alterar o contrato de saída da API.

### 4.2 Avaliação da qualidade

Avaliamos 10 exames da validação (4 alta suspeita, 3 baixa suspeita, 3 faixa de atenção) em duas variantes (**completo** com few-shot vs. **sem few-shot**, 20 chamadas) usando **8 checagens automáticas** + **LLM-juiz** (notas de 1 a 5):

| Métrica (`reports/llm_avaliacao.csv`) | completo | sem few-shot |
|:---|---:|---:|
| nota_checagens (0–1) | 1,000 | 1,000 |
| tokens (média) | 1.325,2 | 1.089,9 |
| latencia_s (média) | 6,573 | 3,708 |
| 8 checagens individuais (JSON, campos, aviso, classe, números fiéis, fatores, faixa atenção, tamanho) | 1,000 | 1,000 |
| juiz_fidelidade (1–5) | 5,0 | — |
| juiz_clareza (1–5) | 5,0 | — |
| juiz_utilidade_clinica (1–5) | 4,9 | — |
| juiz_cautela (1–5) | 5,0 | — |

**Exemplo de saída gerada:**

```json
{
  "resumo": "Probabilidade de malignidade > 0,99, acima do limiar de 0,38, classificando o exame como maligno (alta suspeita).",
  "fatores": [
    "Raio (pior valor) acima da média (+3,5 desvios-padrão), empurrando para maligno.",
    "Área (média) acima da média (+4,5 desvios-padrão), empurrando para maligno.",
    "Perímetro (média) acima da média (+3,7 desvios-padrão), empurrando para maligno.",
    "Raio (variação) acima da média (+1,5 desvios-padrão), empurrando para maligno."
  ],
  "recomendacao": "Resultado indica alta suspeita; considerar investigação diagnóstica adicional conforme avaliação clínica.",
  "aviso": "Este modelo fornece apoio à triagem e não realiza diagnóstico; a decisão final cabe ao médico."
}
```

**Análise:**
- **100% nas 8 checagens automáticas** nas duas variantes, sem nenhum número inventado; notas do LLM-juiz entre **4,9 e 5,0**.
- **Custo do few-shot:** neste modelo, o few-shot não elevou nenhuma checagem automática e acrescentou **+21,6% de tokens** (1.325,2 × 1.089,9) e **+77,3% na latência média** (6,57 s × 3,71 s, com alta variância de 1,14 s a 10,36 s). Ele segue útil como rede de segurança caso a equipe adote modelos menores/locais.
- **Transparência clínica:** como os fatores vêm do Python, a explicação inclui fatores que empurram contra a classe prevista (ex.: `VAL-86` e Print 5b).
- **Limitações reconhecidas:** o juiz avaliou apenas a variante completa (por isso `—` na coluna sem few-shot) e utilizou o mesmo modelo gerador (risco de autoavaliação benevolente).

---

## 5. Arquitetura, monitoramento e escalabilidade (DA-04)

![Arquitetura geral da solução](diagramas/01_arquitetura_geral.png)

*Figura 4: arquitetura ponta-a-ponta — otimização offline (AG + MLflow), artefato versionado e serviço online stateless com LLM.*

### 5.1 Monitoramento do AG com MLflow

Cada execução do AG é registrada no experimento `tc-fase2-ag` com parâmetros, métricas por geração (`step` = geração) e artefatos (CSV do histórico e JSON do melhor indivíduo). O modelo de produção é serializado em `models/modelo_triagem.joblib`.

![MLflow: os 9 runs do experimento](../reports/prints/print_1_9_runs.jpg)

*Print 1: 9 runs (3 configurações × 3 sementes) comparados no MLflow.*

![MLflow: curva de melhor fitness](../reports/prints/print_2_melhor_fitness.jpg)

*Print 2: evolução de `melhor_fitness` por geração na semente 2 (E1, E2 e E3).*

### 5.2 Escalabilidade do treino (paralelismo `joblib`)

Medido com `scripts/benchmark_paralelismo.py` (E1, 5 gerações, apenas treino, 2 rodadas × 3 repetições em Intel Core i7-8750H — 6 núcleos físicos / 12 lógicos), atingindo exatamente o mesmo fitness (0,947688) e 39 avaliações nos dois modos:

| Rodada | Modo | Tempos (s) | Mediana (s) | Speedup |
|---|---|---|---:|---:|
| 1 | Sequencial (`n_jobs=1`) vs. Paralelo (`n_jobs=-1`) | 8,16 / 7,99 / 7,98 vs. 8,84 / 2,89 / 2,92 | 7,99 vs. 2,92 | **2,74×** |
| 2 | Sequencial (`n_jobs=1`) vs. Paralelo (`n_jobs=-1`) | 8,22 / 8,13 / 8,30 vs. 9,13 / 2,88 / 2,81 | 8,22 vs. 2,88 | **2,85×** |

*(A 1ª execução paralela de cada rodada inclui o custo de criação do pool de processos.)*

### 5.3 Serviço, Docker (3 réplicas) e escalabilidade automática (Kubernetes HPA)

![Escalabilidade automática e pipeline LLM](diagramas/03_servico_escalabilidade_llm.png)

*Figura 5: demonstração de escala horizontal fixa (Docker + nginx), escala automática (Kubernetes HPA) e pipeline anti-alucinação.*

- **API FastAPI *stateless*:** `/prever` responde em ~10 ms (Print 4) e `/explicar` em ~2–3 s (Prints 5a–5b). `GET /metricas` expõe contagem por rota, distribuição das classes (sinal de *drift*), latência média/p95 e tokens (Print 6). Entradas incompletas/inválidas retornam HTTP 422.
- **Docker Compose (3 réplicas + nginx):** 3 réplicas saudáveis atrás do nginx (`deploy/nginx.conf` com `resolver 127.0.0.11 valid=5s`), com balanceamento comprovado pelo header `X-Replica` alternando entre `172.19.0.2`, `.3` e `.4` (Prints 7–9).
- **Kubernetes + HPA (escala automática):** manifestos em `k8s/` (1 a 4 réplicas, alvo de 50% de CPU). No teste de carga (`scripts/teste_carga.py`, 30 conexões por 5 min), a CPU subiu de **2% para 399%**, o HPA escalou automaticamente de **1 para 4 réplicas** com 0 reinícios, a vazão saltou de **~90 para ~260 req/s** e, após o cool-down de 120 s, retornou para **1 réplica** (Prints 10–13).

![POST /prever](../reports/prints/print_4_api_prever.jpg)

*Print 4: resposta do `POST /prever`.*

![POST /explicar entrada](../reports/prints/print_5a_api_explicar_entrada.jpg)

*Print 5a: entrada do `POST /explicar` (`exemplo_exame.json`).*

![POST /explicar resposta](../reports/prints/print_5b_api_explicar_resposta.jpg)

*Print 5b: resposta do `POST /explicar` com explicação JSON e latência (2.984 ms).*

![GET /metricas](../reports/prints/print_6_api_metricas.jpg)

*Print 6: monitoramento via `GET /metricas`.*

![Docker: 3 réplicas saudáveis](../reports/prints/print_7_docker_replicas.jpg)

*Print 7: 3 réplicas saudáveis no Docker Compose + nginx na porta 8080.*

![Docker: POST /explicar pelo nginx](../reports/prints/print_8_docker_explicar.jpg)

*Print 8: `POST /explicar` atendido pelo nginx (`x-replica: 172.19.0.2:8000`).*

![Docker: balanceamento X-Replica](../reports/prints/print_9_docker_balanceamento.jpg)

*Print 9: 9 chamadas ao `/saude` distribuídas entre as 3 réplicas.*

![Kubernetes: POST /explicar](../reports/prints/print_10_k8s_explicar.jpg)

*Print 10: `POST /explicar` via Service do Kubernetes (`localhost:8081`).*

![Kubernetes: HPA escalando](../reports/prints/print_11_k8s_hpa_escalando.jpg)

*Print 11: HPA elevando as réplicas de 1 para 4 sob carga (CPU 399%/50%).*

![Kubernetes: 4 pods Running](../reports/prints/print_12_k8s_pods.jpg)

*Print 12: 4 pods `Running` com 0 reinícios no pico da carga.*

![Kubernetes: HPA reduzindo](../reports/prints/print_13_k8s_hpa_reduzindo.jpg)

*Print 13: HPA reduzindo de volta para 1 réplica após o fim da carga.*

### 5.4 Implantação em nuvem (extra opcional — IaC)

A pasta `infra/oci/` contém a infraestrutura como código em Terraform para Oracle Cloud (Load Balancer Always Free + Pool de VMs ARM 1–2 instâncias com autoscaling por CPU). O `Plan` foi validado e rede/Load Balancer/pool foram criados, mas o provisionamento das VMs ARM ficou bloqueado por **"Out of host capacity"** na região gratuita. A demonstração completa de escalabilidade automática foi assegurada localmente via Kubernetes + HPA (seção 5.3).

---

## 6. Desafios enfrentados e soluções

| Desafio | Solução |
|---|---|
| Modelo da Fase 1 já quase saturado (AUC 0,999) | Cromossomo híbrido incluindo seleção de medidas e limiar, reduzindo de 24 para 12 medidas sem perder recall |
| Alto custo do fitness (5 treinos por indivíduo) | Cache, *hotstart*, parada por estagnação e paralelismo `joblib` (ganho 2,74×–2,85×) |
| Sobreajuste à CV no E3 | Escolha do vencedor exclusivamente na validação por regra fixa + trava de avaliação única no teste |
| Risco de alucinação numérica e LGPD na LLM | Fatos calculados em Python, delimitadores `<dados>` sem `id_exame`, checagens automáticas e cliente trocável (suporte a Ollama local) |
| Modelo Groq descontinuado (`llama-3.3-70b-versatile`, erro 404) | Migração para `openai/gpt-oss-120b` apenas no `.env`, sem alterar código (validando DA-03) |
| Nginx roteando 100% das chamadas para 1 réplica | `resolver 127.0.0.11 valid=5s` + `proxy_pass` por variável + `service_healthy` e comprovação por `X-Replica` |
| ~2% de erros no gerador de carga Windows com 0 reinícios de pods | Esgotamento de portas efêmeras no cliente Windows; mitigado reduzindo `--conexoes` (sem impacto no autoscaling) |

---

## 7. Limitações

- **Tamanho e origem do dataset:** 569 exames de um único centro dos EUA (anos 1990), com apenas 32 malignos no teste (diferença de 1 exame não conclusiva estatisticamente).
- **Avaliação clínica:** explicações avaliadas por checagens automáticas e LLM-juiz (mesmo modelo gerador, amostra de 10 exames), sem validação por médicos especialistas.
- **Escala automática local:** HPA demonstrado em Kubernetes local (teto de 4 réplicas por recurso da máquina) e baseado apenas em CPU (em produção, picos I/O-bound em `/explicar` exigiriam métricas de RPS/fila).

---

## 8. Como reproduzir

```powershell
# Ambiente e testes (Windows PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.exemplo .env
pytest -v

# Fluxo completo e MLflow
python scripts/executar_tc.py tudo
mlflow ui --backend-store-uri sqlite:///mlflow.db

# Escalabilidade: Docker Compose (3 réplicas) ou Kubernetes HPA (ver k8s/README.md)
docker compose up --build -d
```

---

## Referências

- Wolberg, W. et al. *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository.
- Enunciado oficial: *IADT – Fase 2 – Tech Challenge*, POSTECH FIAP IA para Devs.
- Holland, J. H. *Adaptation in Natural and Artificial Systems* (1975).
- Vaswani, A. et al. *Attention Is All You Need* (2017).
