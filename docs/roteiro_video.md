# Roteiro do Vídeo de Demonstração (meta: ~13m30s · teto: 15m00s)

O enunciado exige vídeo de **até 15 minutos** (YouTube ou Vimeo, público ou não listado) cobrindo: sistema em execução, explicação dos componentes, resultados do AG e integração com LLM.

## Antes de gravar

- [ ] `mlflow ui --backend-store-uri sqlite:///mlflow.db` aberto em `http://127.0.0.1:5000` (experimento `tc-fase2-ag`).
- [ ] API rodando (`uvicorn api_triagem.app:app --port 8000` ou Docker Compose em `:8080`) com `/docs` aberto e `exemplo_exame.json` pronto para colar.
- [ ] Diagramas abertos em `docs/diagramas/` e prints de Docker/Kubernetes (Prints 7–13) ou terminal `kubectl` pronto.
- [ ] VS Code com fonte ampliada (`Ctrl +`), notificações desativadas e microfone testado.

## Roteiro (~13m30s, com 1m30s de margem)

| Tempo | Quem | O que mostrar | O que falar |
|---|---|---|---|
| 0:00–0:50 | [nome] | `README.md` + `docs/diagramas/01_arquitetura_geral.png` | Continuidade da Fase 1 (triagem de câncer de mama) e visão geral dos 3 pilares da Fase 2 |
| 0:50–2:30 | [nome] | `docs/diagramas/02_fluxo_ag_validacao.png` + `cromossomo.py` e `operadores.py` | Protocolo sem *data leakage*, cromossomo híbrido (modelo, hiperparâmetros, 30 bits, limiar), torneio, cruzamento, mutação, elitismo e *hotstart* |
| 2:30–3:45 | [nome] | Terminal rodando `executar_tc.py experimentos --rapido` (isolado em `reports_rapido/`) | Função fitness (F2 − penalidade), cache e ganho de paralelismo (2,74×–2,85×) |
| 3:45–5:45 | [nome] | `mlflow ui` (9 runs + gráfico) + `reports/figuras/convergencia_diversidade.png` | Os 3 experimentos (E1–E3), convergência vs. diversidade e o achado de sobreajuste à CV no E3 |
| 5:45–6:45 | [nome] | `reports/figuras/comparativo_teste.png` + tabela do relatório | Regra fixa na validação, trava do teste e honestidade estatística (12 vs. 24 medidas, recall 1,000, 0 FN) |
| 6:45–8:30 | [nome] | `docs/diagramas/03_servico_escalabilidade_llm.png` + Docker (`X-Replica`) e Prints 11–13 do Kubernetes HPA (ou live) | API *stateless*, balanceamento com 3 réplicas no nginx e autoscaling real de 1→4→1 pods no K8s sob carga |
| 8:30–11:15 | [nome] | `/docs` → `POST /prever` e `POST /explicar` com `exemplo_exame.json` + `GET /metricas` | Python calcula os fatos, LLM só redige (`SYSTEM_PROMPT` + `<dados>`), JSON estruturado, fallback gracioso e monitoramento |
| 11:15–12:30 | [nome] | `reports/llm_avaliacao.csv` + `avaliacao.py` | 8 checagens automáticas (100%), LLM-juiz (4,9–5,0) e comparativo com vs. sem few-shot (+21,6% tokens) |
| 12:30–13:30 | [nome] | `docs/arquitetura.md` (decisões) | Decisões técnicas (LGPD/Ollama, troca sem código no Groq), limitações e gancho de RAG para o Módulo 3 |

## Dicas finais

- Grave por blocos e junte na edição (Clipchamp/DaVinci) para manter ritmo objetivo.
- Valide o link em **aba anônima** antes da entrega para confirmar que abre sem login.
