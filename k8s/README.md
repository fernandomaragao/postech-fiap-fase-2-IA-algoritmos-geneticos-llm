# Escalabilidade Automática com Kubernetes (HPA)

Manifestos para demonstrar o **Requisito 2** (*escalabilidade automática*) no Kubernetes local do Docker Desktop, escalando de **1 a 4 réplicas** conforme a CPU (alvo: 50%). Veja a visão visual em [`docs/diagramas/03_servico_escalabilidade_llm.svg`](../docs/diagramas/03_servico_escalabilidade_llm.svg).

| Arquivo | Função |
|---|---|
| `deployment.yaml` | Pods da API (`tc-api:local`) com `requests/limits` de CPU/memória, *securityContext* e probes em `/saude` |
| `service.yaml` | LoadBalancer local expondo a API em `http://localhost:8081` |
| `hpa.yaml` | `HorizontalPodAutoscaler` (`autoscaling/v2`): 1 a 4 réplicas, alvo 50% CPU, cool-down de 120 s |
| `metrics-server-patch.json` | Patch local (`--kubelet-insecure-tls`) para o `metrics-server` no Docker Desktop *(uso apenas local)* |

## Execução (PowerShell, na raiz do repositório)

1. **Ative o Kubernetes** no Docker Desktop (*Settings → Kubernetes → Enable Kubernetes*, modo `kubeadm`) e valide com `kubectl get nodes`.
2. **Instale o `metrics-server`** (uma única vez):
   ```powershell
   kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/download/v0.7.2/components.yaml
   kubectl patch deployment metrics-server -n kube-system --type=json --patch-file k8s\metrics-server-patch.json
   kubectl top nodes
   ```
3. **Construa a imagem, crie o Secret e aplique os manifestos:**
   ```powershell
   docker build -t tc-api:local .
   kubectl create secret generic tc-llm --from-env-file=.env
   kubectl apply -f k8s\deployment.yaml -f k8s\service.yaml -f k8s\hpa.yaml
   kubectl get pods,svc,hpa
   ```
4. **Demonstre o autoscaling** (dois terminais):
   ```powershell
   # Terminal 1 — acompanhar escala automática
   kubectl get hpa tc-api --watch

   # Terminal 2 — gerar carga contra /prever
   python scripts\teste_carga.py http://localhost:8081 --minutos 5
   ```
5. **Limpeza:**
   ```powershell
   kubectl delete -f k8s\hpa.yaml -f k8s\service.yaml -f k8s\deployment.yaml
   kubectl delete secret tc-llm
   ```

## Troubleshooting rápido

| Sintoma | Ação |
|---|---|
| `ErrImageNeverPull` | Execute `docker build -t tc-api:local .` (no `kind`, rode `kind load docker-image tc-api:local`) |
| HPA em `<unknown>/50%` | Aguarde ~60 s após o patch do `metrics-server` e confira `kubectl top pods` |
| Réplicas não sobem | Aumente a carga com `--conexoes 60` |
