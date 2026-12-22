# Infraestrutura como Código — Oracle Cloud (Extra Opcional)

> **Status:** o `Plan` do Terraform foi validado e rede, Load Balancer e pool foram criados, mas o provisionamento das VMs ARM Always Free ficou bloqueado por **"Out of host capacity"**. A escalabilidade automática foi demonstrada localmente com Kubernetes + HPA ([`k8s/README.md`](../../k8s/README.md)).

Esta pasta contém a IaC opcional (Terraform + provedor `oracle/oci`) para executar a mesma imagem Docker da API atrás de um Load Balancer com autoscaling por CPU (1 a 2 VMs Ampere A1, 1 OCPU / 6 GB cada).

| Arquivo | Função |
|---|---|
| `provider.tf` · `variables.tf` · `saidas.tf` | Provedor OCI, parâmetros configuráveis e output do endereço da API |
| `rede.tf` | VCN, internet gateway, rota e security list |
| `load_balancer.tf` | Load Balancer Always Free (round-robin + health check `/saude`) |
| `computacao.tf` · `inicializacao.sh` | Instance Configuration, Instance Pool, regra de autoscaling (CPU > 60% / < 20%) e boot da API |

## Uso via OCI Resource Manager

1. Compacte `infra/oci/` em um `.zip` com os `.tf` na raiz e crie uma Stack em **Developer Services → Resource Manager → Stacks**.
2. Informe uma chave dedicada em `llm_api_key`, execute **Plan** e depois **Apply**.
3. Aguarde o health check do backend ficar **OK** e acesse `http://<endereco_api>/docs`. Ao finalizar os testes, execute **Destroy**.

> **Nota de segurança para produção:** nesta configuração acadêmica, `llm_api_key` é injetada via `user_data` e o listener usa HTTP porta 80. Em ambiente produtivo com dados reais, utilize **OCI Vault + Instance Principal**, HTTPS/TLS na porta 443 e imagem ARM pré-construída no OCIR (evitando `docker build` no boot). Como alternativa ao bloqueio de capacidade ARM gratuita, pode-se usar VMs x86 Always Free (`VM.Standard.E2.1.Micro`) ou serviços gerenciados de contêineres (Cloud Run / Container Apps).
