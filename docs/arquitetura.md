# Arquitetura e Decisões Técnicas — Tech Challenge Fase 2 (Projeto 1)

Este documento apresenta a arquitetura visual da solução, os componentes de software, as estratégias de escalabilidade e monitoramento e as decisões de arquitetura consolidadas.

> Os diagramas em `docs/diagramas/` são gerados de forma determinística por [`scripts/gerar_diagramas.py`](../scripts/gerar_diagramas.py) em **SVG** (GitHub/web) e **PNG 2×** (PDF/apresentações).

---

## 1. Visão geral da arquitetura

![Arquitetura geral da solução](diagramas/01_arquitetura_geral.svg)

A solução divide-se em dois fluxos desacoplados conectados por um artefato somente leitura (`models/modelo_triagem.joblib`):

- **Pipeline offline (otimização e experimentação):** executa o Algoritmo Genético apenas sobre o conjunto de treino (CV 5 folds com `StandardScaler` encapsulado no `Pipeline`), registra parâmetros/métricas/artefatos no MLflow, escolhe o vencedor na validação por regra fixa e avalia o conjunto de teste **uma única vez** (protegido por `reports/TESTE_JA_AVALIADO.json`).
- **Serviço online (triagem e explicação):** API FastAPI *stateless* empacotada em Docker, replicável horizontalmente (Docker Compose + nginx e Kubernetes + HPA), com separação clara entre inferência rápida (`POST /prever`, ~10 ms) e explicação clínica via LLM (`POST /explicar`, ~2–3 s).

---

## 2. Algoritmo Genético e protocolo sem *data leakage*

![Fluxo do Algoritmo Genético e protocolo experimental](diagramas/02_fluxo_ag_validacao.svg)

---

## 3. Escalabilidade automática e pipeline anti-alucinação com LLM

![Escalabilidade automática e pipeline LLM](diagramas/03_servico_escalabilidade_llm.svg)

---

## 4. Componentes do sistema

| Componente | Caminho | Responsabilidade |
|---|---|---|
| Base de dados e pipelines (Fase 1) | `src/triagem_mama/` | Carga de `data/raw/data.csv`, split estratificado 70/15/15 (`seed=42`), `ColumnTransformer` + `StandardScaler` e métricas clínicas |
| Algoritmo Genético | `src/otimizacao_ag/` | Cromossomo híbrido, operadores genéticos, fitness paralelo (`joblib`) com cache, elitismo, parada por estagnação e tracking MLflow |
| Interpretação com LLM | `src/interpretacao_llm/` | Cálculo determinístico de fatos em Python, cliente OpenAI-compatível via `.env`, prompt engineering e avaliação (8 checagens + LLM-juiz) |
| API de triagem | `src/api_triagem/app.py` | Endpoints `/prever`, `/explicar`, `/metricas` e `/saude`; validação Pydantic; logs JSON estruturados |
| Empacotamento e escala local | `Dockerfile`, `docker-compose.yml`, `deploy/nginx.conf` | Imagem slim não-root da API; demonstração de 3 réplicas atrás do nginx com resolução DNS dinâmica e header `X-Replica` |
| Escalabilidade automática (K8s) | `k8s/`, `scripts/teste_carga.py` | Deployment, Service (`localhost:8081`) e HPA (`autoscaling/v2`, CPU 50%, 1→4 réplicas) testados sob carga |
| Infraestrutura em nuvem (opcional) | `infra/oci/` | Terraform para Oracle Cloud (VCN, Load Balancer e Pool ARM 1–2 VMs com autoscaling); `Plan` validado, criação de VMs bloqueada por *Out of host capacity* |

---

## 5. Monitoramento e escalabilidade

### Observabilidade
- **Experimentos (MLflow):** cada execução gera um *run* no experimento `tc-fase2-ag` com parâmetros do AG, métricas por geração (`step` = geração) e artefatos (histórico CSV e JSON do melhor indivíduo).
- **Serviço (API):** cada requisição emite um log estruturado em JSON (`stdout`) com rota, classe prevista, latência e tokens. O endpoint `GET /metricas` expõe contagem por rota, distribuição das classes previstas (sinal de *drift*), latência média/p95 (em janela limitada) e total de tokens da LLM.
- **Qualidade das explicações:** `src/interpretacao_llm/avaliacao.py` executa 8 checagens automáticas (incluindo fidelidade numérica e aviso médico) e avaliação complementar com LLM-juiz.

### Duas cargas, duas estratégias de escala
1. **Otimização (batch, CPU-bound):** o fitness de cada indivíduo na geração é independente e paralelizado via `joblib` (`n_jobs_fitness=-1`), com ganho medido de **2,74× a 2,85×** em 6 núcleos físicos (`scripts/benchmark_paralelismo.py`).
2. **Serviço (online, HTTP):** a API é *stateless* (modelo imutável em memória, sem sessão).
   - **Escala horizontal fixa:** 3 réplicas saudáveis no Docker Compose atrás do nginx (`resolver 127.0.0.11 valid=5s`), comprovada pelo header `X-Replica`.
   - **Escala automática:** Kubernetes + HPA (`k8s/hpa.yaml`) com alvo de 50% de CPU. Sob carga (`scripts/teste_carga.py`, 30 conexões por 5 min), a CPU subiu de 2% para 399%, as réplicas escalaram automaticamente de **1 para 4** (~90 → ~260 req/s) e retornaram para **1** após o cool-down de 120 s.
   - **Ponto de atenção em produção:** `/explicar` é I/O-bound (latência da LLM externa); para escalar picos exclusivos de `/explicar` em produção, o gatilho de CPU deve ser complementado por métricas de requisições em voo / fila assíncrona (ex.: KEDA ou Prometheus Adapter).

---

## 6. Decisões de Arquitetura (Consolidadas)

Todas as decisões abaixo têm status **Aceita** e refletem a implementação atual do projeto.

| ID | Decisão | Motivação | Trade-offs e mitigações |
|---|---|---|---|
| **DA-01** | **Cromossomo híbrido** (modelo + hiperparâmetros + máscara de 30 medidas + limiar) | O modelo da Fase 1 já tinha AUC 0,999; otimizar apenas `C` traria pouco ganho. A busca conjunta permite encontrar modelos mais simples com o mesmo desempenho (12 vs. 24 medidas). | Espaço de busca grande ($2^{30}$ máscaras). Mitigado com *hotstart*, cache por indivíduo, paralelismo e parada por estagnação. |
| **DA-02** | **Fitness = F2 (CV 5 folds no treino) − $0{,}02 \times (\text{medidas}/30)$** | Mantém a mesma métrica clínica da Fase 1 (falsos negativos pesam o dobro de falsos positivos) e desempata a favor de modelos mais parcimoniosos. | Muitas avaliações nas mesmas dobras tornam o fitness em CV otimista (observado no E3). Mitigado escolhendo o vencedor na validação e travando o teste para uso único. |
| **DA-03** | **LLM desacoplada via protocolo OpenAI-compatível + fatos calculados em Python** | Permite trocar provedor só no `.env` (validado na prática ao migrar o modelo descontinuado do Groq sem alterar código) e suportar Ollama local por LGPD. Delegar todos os números ao Python reduz drasticamente alucinações. | Dependência de latência/disponibilidade de provedor externo. Mitigado com timeout explícito, `/prever` independente da LLM e degradação graciosa mantendo a triagem e o aviso médico. |
| **DA-04** | **API *stateless* em contêiner com escala horizontal (Docker + K8s HPA + OCI opcional)** | Padrão portátil para autoscaling em qualquer orquestrador local ou nuvem sem afinidade de sessão. | `/metricas` em memória reflete cada réplica; em produção multi-réplica, agrega-se via logs JSON centralizados ou Prometheus. |
