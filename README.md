# Tech Challenge Fase 2 — Otimização de Modelos de Diagnóstico com AG e LLM

POSTECH FIAP · IA para Devs · Fase 2 · Projeto 1

| | |
|---|---|
| 📄 **Relatório técnico** | [`docs/relatorio_tecnico.md`](docs/relatorio_tecnico.md) *(base do PDF entregue)* |
| 🏛️ **Arquitetura e decisões** | [`docs/arquitetura.md`](docs/arquitetura.md) *(diagramas visuais e decisões consolidadas)* |
| 🎬 **Vídeo de demonstração** | [PREENCHER: link do YouTube/Vimeo, não listado] |
| 🔙 **Fase 1 (projeto de origem)** | [postech-fiap-fase-1-IA-foundations](https://github.com/whoame042/postech-fiap-fase-1-IA-foundations) |

> **Aviso clínico:** este sistema é um **apoio à triagem** acadêmico e **não faz diagnóstico**. A decisão clínica é sempre do médico.

## Integrantes

| Nome | RM | GitHub |
|---|---|---|
| Fernando Machado Aragão | [PREENCHER] | [@fernandoapaiva-dotcom](https://github.com/fernandoapaiva-dotcom) |
| Juliano Sebastião Dutra | [PREENCHER] | [@JulianoDutra](https://github.com/JulianoDutra) |
| Mikael Maia | [PREENCHER] | [@mikael717](https://github.com/mikael717) |
| [PREENCHER] | [PREENCHER] | [@almeidadevops042](https://github.com/almeidadevops042) |
| [PREENCHER] | [PREENCHER] | [@MrMondragon](https://github.com/MrMondragon) |

## Resultado em uma frase

Partindo do modelo campeão da Fase 1 (**Regressão Logística com 24 medidas**, recall 0,969 e 1 falso negativo no teste), o **Algoritmo Genético** encontrou um modelo com **metade das medidas (12)**, **recall 1,000 (0 falsos negativos)** e **F2 0,988** no teste — servido em uma **API stateless com autoscaling (Kubernetes HPA)** e **explicações clínicas via LLM** com zero números inventados.

| Modelo (conjunto de teste — avaliado 1 única vez) | Medidas | Recall (M) | Precisão (M) | F2 (M) | FN | FP |
|---|---:|---:|---:|---:|---:|---:|
| Fase 1 (`GridSearchCV` + limiar 0,33) | 24 | 0,969 | 0,969 | 0,969 | 1 | 1 |
| **Fase 2 — AG (E1, seed 2 · limiar 0,38)** | **12** | **1,000** | **0,941** | **0,988** | **0** | **2** |

*Nota de rigor:* o teste contém 32 casos malignos; a diferença é de 1 exame e **não é estatisticamente conclusiva**. O ganho defensável é desempenho equivalente com **metade das medidas** e maior interpretabilidade. Detalhes completos em [`docs/relatorio_tecnico.md`](docs/relatorio_tecnico.md) e [`reports/resultados.md`](reports/resultados.md).

## Arquitetura

![Arquitetura da solução](docs/diagramas/01_arquitetura_geral.svg)

Os diagramas detalhados do **ciclo do AG** e da **escalabilidade + pipeline LLM**, bem como as decisões de arquitetura consolidadas, estão em [`docs/arquitetura.md`](docs/arquitetura.md).

## Atendimento aos requisitos do Tech Challenge

| Requisito (Projeto 1) | Como foi atendido | Onde está |
|---|---|---|
| **1. Otimização via AG** | Cromossomo híbrido (modelo, hiperparâmetros, máscara de 30 medidas e limiar), seleção por torneio, cruzamento uniforme/aritmético, mutação gaussiana/bit-flip, elitismo e *hotstart*; fitness = F2 (CV 5 folds no treino) − penalidade por medidas; **3 experimentos (E1–E3) × 3 sementes** | `src/otimizacao_ag/`, `scripts/executar_tc.py`, `reports/` |
| **2. Escalabilidade, monitoramento e documentação** | Fitness em paralelo (`joblib`, ganho **2,74×–2,85×**); API FastAPI *stateless* com **3 réplicas atrás do nginx** (Docker Compose) e **autoscaling real de 1→4→1 réplicas** (Kubernetes HPA); tracking por geração no **MLflow**, logs JSON e `GET /metricas`; diagramas visuais e decisões documentadas | `src/api_triagem/app.py`, `docker-compose.yml`, [`k8s/`](k8s/README.md), [`docs/arquitetura.md`](docs/arquitetura.md) |
| **3. Integração com LLM** | Cliente OpenAI-compatível configurável por `.env` (Groq `openai/gpt-oss-120b`, OpenAI, Gemini ou Ollama local); **Python calcula todos os números** e a LLM só redige em JSON estruturado; prompt com persona, delimitadores `<dados>` e few-shot; avaliação com **8 checagens automáticas (100%) + LLM-juiz (4,9–5,0)**; base pronta para RAG no Módulo 3 | `src/interpretacao_llm/`, `reports/llm_avaliacao.csv` |
| **4. Código, testes e IaC opcional** | Pacote Python instalável (`pyproject.toml`, `venv`), suíte `pytest` rodando offline, notebooks de demonstração e IaC opcional em Terraform para OCI (bloqueada na criação de VMs por *Out of host capacity*) | `src/`, `tests/`, `notebooks/`, [`infra/oci/`](infra/oci/README.md) |

## Estrutura do repositório

| Caminho | Conteúdo |
|---|---|
| `src/triagem_mama/` | Código reaproveitado da Fase 1 (carga, split estratificado 70/15/15, pipelines e métricas) |
| `src/otimizacao_ag/` | Cromossomo híbrido, operadores genéticos, fitness paralelo com cache, laço evolutivo e MLflow |
| `src/interpretacao_llm/` | Cliente LLM desacoplado, cálculo determinístico de fatos, prompts e avaliação (8 checagens + juiz) |
| `src/api_triagem/app.py` | API FastAPI *stateless* (`/prever`, `/explicar`, `/metricas`, `/saude`, Swagger em `/docs`) |
| `scripts/` | Orquestrador (`executar_tc.py`), treino final, benchmark de paralelismo, teste de carga e gerador de diagramas |
| `notebooks/` | Demonstrações organizadas: `01-ag`, `02-llm`, `03-monitoramento-escalabilidade-api` |
| `tests/` | Testes automatizados (`pytest`, sem dependência de internet) |
| `docs/` | Relatório técnico, arquitetura + diagramas visuais (`docs/diagramas/`), roteiro de vídeo e enunciado |
| `reports/` | Resultados experimentais oficiais, trava do teste (`TESTE_JA_AVALIADO.json`), figuras e prints |
| `models/modelo_triagem.joblib` | Modelo vencedor pronto para a API |
| `k8s/` · `infra/oci/` | Manifestos Kubernetes + HPA (local) e Terraform OCI (extra opcional) |

## Como executar

Requer **Python 3.12+** (testado em 3.13).

### 1. Instalação (Windows PowerShell)

```powershell
git clone https://github.com/fernandoapaiva-dotcom/postech-fiap-fase-2-IA-algoritmos-geneticos-llm.git
cd postech-fiap-fase-2-IA-algoritmos-geneticos-llm
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.exemplo .env   # preencha sua chave da LLM (ex.: Groq gratuita)
```

*(No Linux/macOS, use `source .venv/bin/activate` e `cp .env.exemplo .env`.)*

### 2. Testes e fluxo do Tech Challenge

```powershell
pytest -v                                     # testes automatizados (offline)
python scripts/executar_tc.py tudo --rapido   # valida fluxo em pasta isolada (reports_rapido/)
python scripts/executar_tc.py tudo            # execução completa (respeita trava do teste)
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 3. API local, Docker (3 réplicas) e Kubernetes (HPA)

```powershell
# API local (Swagger em http://127.0.0.1:8000/docs — teste com exemplo_exame.json)
uvicorn api_triagem.app:app --port 8000

# Docker Compose: 3 réplicas + nginx (http://localhost:8080/docs)
docker compose up --build -d
1..9 | ForEach-Object { (Invoke-WebRequest http://localhost:8080/saude -UseBasicParsing).Headers["X-Replica"] }
docker compose down
```

Para demonstrar a **escalabilidade automática (1 → 4 → 1 réplicas)** com Kubernetes e HPA, siga [`k8s/README.md`](k8s/README.md). A configuração opcional de nuvem (OCI) está em [`infra/oci/README.md`](infra/oci/README.md).
