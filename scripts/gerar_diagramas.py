"""Gera os diagramas visuais de arquitetura do projeto em SVG (vetorial) e PNG (alta resolução).

Uso:
    python scripts/gerar_diagramas.py

Saída:
    docs/diagramas/01_arquitetura_geral.svg  (+ .png)
    docs/diagramas/02_fluxo_ag_validacao.svg (+ .png)
    docs/diagramas/03_servico_escalabilidade_llm.svg (+ .png)

Não depende de bibliotecas externas: gera SVG puro com a biblioteca padrão do Python e,
quando Edge/Chrome está disponível no sistema, exporta automaticamente versões PNG em 2x DPI
para uso direto em PDF/Word e apresentações.
"""

from __future__ import annotations

import shutil
import subprocess
from html import escape
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
SAIDA = RAIZ / "docs" / "diagramas"

FONT = "'Segoe UI', 'Inter', 'Helvetica Neue', Arial, sans-serif"
MONO = "'Cascadia Code', 'Consolas', 'Courier New', monospace"


class SvgCanvas:
    """Construtor simples e determinístico de diagramas arquiteturais em SVG."""

    def __init__(self, width: int, height: int, bg: str = "#FFFFFF"):
        self.w = width
        self.h = height
        self.bg = bg
        self.defs: list[str] = []
        self.parts: list[str] = []
        self._init_defs()

    def _init_defs(self) -> None:
        self.defs.append(
            """
            <filter id="shadow" x="-4%" y="-4%" width="108%" height="112%">
              <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0F172A" flood-opacity="0.08"/>
            </filter>
            <marker id="arrow-slate" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
            </marker>
            <marker id="arrow-blue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#1D4ED8"/>
            </marker>
            <marker id="arrow-teal" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#0F766E"/>
            </marker>
            <marker id="arrow-amber" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#B45309"/>
            </marker>
            <marker id="arrow-violet" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#6D28D9"/>
            </marker>
            """
        )

    def header(self, title: str, subtitle: str, badge: str = "") -> None:
        self.parts.append(f'<rect x="0" y="0" width="{self.w}" height="82" fill="#0F172A"/>')
        self.parts.append(
            f'<text x="36" y="37" fill="#F8FAFC" font-family="{FONT}" font-size="22" font-weight="700">{escape(title)}</text>'
        )
        self.parts.append(
            f'<text x="36" y="62" fill="#CBD5E1" font-family="{FONT}" font-size="13.5">{escape(subtitle)}</text>'
        )
        if badge:
            bw = max(140, len(badge) * 8 + 28)
            bx = self.w - bw - 32
            self.parts.append(
                f'<rect x="{bx}" y="23" width="{bw}" height="34" rx="17" fill="#1E293B" stroke="#38BDF8" stroke-width="1.2"/>'
            )
            self.parts.append(
                f'<text x="{bx + bw / 2}" y="45" text-anchor="middle" fill="#38BDF8" font-family="{FONT}" font-size="12" font-weight="600">{escape(badge)}</text>'
            )

    def section(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        title: str,
        fill: str,
        stroke: str,
        title_color: str,
        dashed: bool = False,
    ) -> None:
        dash = ' stroke-dasharray="6,4"' if dashed else ""
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{fill}" stroke="{stroke}" stroke-width="1.6"{dash}/>'
        )
        self.parts.append(
            f'<text x="{x + 18}" y="{y + 26}" fill="{title_color}" font-family="{FONT}" font-size="13.5" font-weight="700" letter-spacing="0.4">{escape(title)}</text>'
        )

    def card(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        title: str,
        lines: list[str],
        accent: str = "#2563EB",
        fill: str = "#FFFFFF",
        stroke: str = "#CBD5E1",
        tag: str = "",
        title_size: int = 14,
        line_size: float = 12.2,
    ) -> None:
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="1.3" filter="url(#shadow)"/>'
        )
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="6" rx="3" fill="{accent}"/>')
        ty = y + 27
        self.parts.append(
            f'<text x="{x + 14}" y="{ty}" fill="#0F172A" font-family="{FONT}" font-size="{title_size}" font-weight="700">{escape(title)}</text>'
        )
        if tag:
            tw = len(tag) * 6.8 + 16
            tx = x + w - tw - 10
            self.parts.append(
                f'<rect x="{tx:.1f}" y="{y + 12}" width="{tw:.1f}" height="20" rx="10" fill="{accent}" fill-opacity="0.13"/>'
            )
            self.parts.append(
                f'<text x="{tx + tw / 2:.1f}" y="{y + 25.5}" text-anchor="middle" fill="{accent}" font-family="{FONT}" font-size="10.5" font-weight="700">{escape(tag)}</text>'
            )
        cy = ty + 20
        for line in lines:
            is_mono = line.startswith("`") and line.endswith("`")
            text = line[1:-1] if is_mono else line
            font = MONO if is_mono else FONT
            color = "#334155" if not is_mono else "#0F172A"
            weight = "600" if is_mono else "400"
            size = line_size - 0.8 if is_mono else line_size
            self.parts.append(
                f'<text x="{x + 14}" y="{cy}" fill="{color}" font-family="{font}" font-size="{size}" font-weight="{weight}">{escape(text)}</text>'
            )
            cy += 18

    def pill(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        title: str,
        subtitle: str = "",
        fill: str = "#FEF3C7",
        stroke: str = "#D97706",
        title_color: str = "#92400E",
    ) -> None:
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{fill}" stroke="{stroke}" stroke-width="1.8" filter="url(#shadow)"/>'
        )
        if subtitle:
            self.parts.append(
                f'<text x="{x + w / 2}" y="{y + h / 2 - 4}" text-anchor="middle" fill="{title_color}" font-family="{FONT}" font-size="14" font-weight="700">{escape(title)}</text>'
            )
            self.parts.append(
                f'<text x="{x + w / 2}" y="{y + h / 2 + 15}" text-anchor="middle" fill="#475569" font-family="{MONO}" font-size="11.5" font-weight="600">{escape(subtitle)}</text>'
            )
        else:
            self.parts.append(
                f'<text x="{x + w / 2}" y="{y + h / 2 + 5}" text-anchor="middle" fill="{title_color}" font-family="{FONT}" font-size="13.5" font-weight="700">{escape(title)}</text>'
            )

    def arrow(
        self,
        points: list[tuple[float, float]],
        color: str = "#475569",
        marker: str = "arrow-slate",
        label: str = "",
        label_pos: tuple[float, float] | None = None,
        dashed: bool = False,
        bidirectional: bool = False,
    ) -> None:
        d = "M " + " L ".join(f"{px:.1f} {py:.1f}" for px, py in points)
        dash = ' stroke-dasharray="5,4"' if dashed else ""
        start = f' marker-start="url(#{marker})"' if bidirectional else ""
        self.parts.append(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"{dash}{start} marker-end="url(#{marker})"/>'
        )
        if label:
            lx, ly = label_pos if label_pos else (
                (points[0][0] + points[-1][0]) / 2,
                (points[0][1] + points[-1][1]) / 2 - 7,
            )
            lw = len(label) * 6.5 + 12
            self.parts.append(
                f'<rect x="{lx - lw / 2:.1f}" y="{ly - 12:.1f}" width="{lw:.1f}" height="17" rx="4" fill="#FFFFFF" fill-opacity="0.92"/>'
            )
            self.parts.append(
                f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" fill="{color}" font-family="{FONT}" font-size="11" font-weight="600">{escape(label)}</text>'
            )

    def footer(self, text: str) -> None:
        y = self.h - 34
        self.parts.append(f'<rect x="0" y="{y}" width="{self.w}" height="34" fill="#F8FAFC"/>')
        self.parts.append(f'<line x1="0" y1="{y}" x2="{self.w}" y2="{y}" stroke="#E2E8F0" stroke-width="1"/>')
        self.parts.append(
            f'<text x="36" y="{y + 21}" fill="#475569" font-family="{FONT}" font-size="11.5">{escape(text)}</text>'
        )

    def render(self) -> str:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">\n'
            f'  <defs>{"".join(self.defs)}</defs>\n'
            f'  <rect width="{self.w}" height="{self.h}" fill="{self.bg}"/>\n'
            + "\n".join(f"  {p}" for p in self.parts)
            + "\n</svg>\n"
        )


def gerar_arquitetura_geral() -> str:
    c = SvgCanvas(1440, 840)
    c.header(
        "Arquitetura da Solução — Triagem de Câncer de Mama",
        "Tech Challenge Fase 2 (Projeto 1): Algoritmo Genético, API Stateless com Escala Automática e Explicação Clínica por LLM",
        badge="POSTECH FIAP · FASE 2",
    )

    # ── CAMADA 1: OFFLINE (OTIMIZAÇÃO) ─────────────────────────────────────────
    c.section(
        28, 102, 1384, 270,
        "1. PIPELINE OFFLINE — OTIMIZAÇÃO VIA ALGORITMO GENÉTICO E TRACKING (REQUISITO 1)",
        fill="#F0F6FF", stroke="#93C5FD", title_color="#1E3A8A",
    )

    c.card(
        48, 144, 232, 196,
        "Dados (Fase 1)",
        [
            "Breast Cancer Wisconsin",
            "569 exames · 30 medidas",
            "`data/raw/data.csv`",
            "",
            "Split estratificado (seed 42):",
            "• 70% treino (397)",
            "• 15% val. · 15% teste (86)",
        ],
        accent="#2563EB", tag="Entrada",
    )

    c.card(
        320, 144, 260, 196,
        "Algoritmo Genético",
        [
            "`src/otimizacao_ag/`",
            "Cromossomo híbrido:",
            "• Modelo (LR / RF / KNN)",
            "• Hiperparâmetros + Limiar",
            "• Máscara de 30 medidas",
            "3 configs × 3 sementes",
            "Elitismo + Hotstart Fase 1",
        ],
        accent="#1D4ED8", tag="Busca",
    )

    c.card(
        620, 144, 250, 196,
        "Fitness Paralelo",
        [
            "joblib (todos os núcleos)",
            "Ganho: 2,74× a 2,85×",
            "",
            "F2 (CV 5 folds no treino)",
            "− 0,02 × (medidas / 30)",
            "",
            "Cache de indivíduos",
        ],
        accent="#0284C7", tag="CPU",
    )

    c.card(
        910, 144, 215, 196,
        "MLflow Tracking",
        [
            "`rastreamento.py`",
            "Exp.: tc-fase2-ag",
            "",
            "• Parâmetros do AG",
            "• Métricas por geração",
            "• Histórico CSV",
            "• Melhor indivíduo JSON",
        ],
        accent="#4F46E5", tag="Logs ML",
    )

    c.card(
        1165, 144, 227, 196,
        "Validação & Teste",
        [
            "Escolha na VALIDAÇÃO",
            "(regra fixa pré-definida)",
            "",
            "Vencedor: E1 · seed 2",
            "LR · 12 medidas · limiar 0,38",
            "",
            "Teste único (trava JSON)",
        ],
        accent="#0F766E", tag="Qualidade",
    )

    c.arrow([(280, 242), (320, 242)], "#1D4ED8", "arrow-blue", "treino")
    c.arrow([(580, 220), (620, 220)], "#1D4ED8", "arrow-blue", "lote")
    c.arrow([(620, 266), (580, 266)], "#0284C7", "arrow-blue", "notas")
    c.arrow([(870, 242), (910, 242)], "#4F46E5", "arrow-blue", "runs")
    c.arrow([(1125, 242), (1165, 242)], "#0F766E", "arrow-teal", "top 9")

    # ── PONTE CENTRAL: ARTEFATO DO MODELO ──────────────────────────────────────
    c.pill(
        340, 392, 760, 56,
        "Artefato Versionado (Somente Leitura) — models/modelo_triagem.joblib",
        "Pipeline (StandardScaler + LR C=0,378 balanced) · 12 features · limiar 0,38 · Recall 1,000 no teste",
        fill="#FFFBEB", stroke="#D97706", title_color="#92400E",
    )
    c.arrow([(1278, 340), (1278, 420), (1100, 420)], "#B45309", "arrow-amber", "treinar_modelo_final.py", (1190, 412))

    # ── CAMADA 2: ONLINE (SERVIÇO, ESCALA E LLM) ───────────────────────────────
    c.section(
        28, 482, 1384, 306,
        "2. SERVIÇO ONLINE — API STATELESS, ESCALABILIDADE AUTOMÁTICA E INTERPRETAÇÃO LLM (REQUISITOS 2 E 3)",
        fill="#ECFDF5", stroke="#6EE7B7", title_color="#065F46",
    )

    c.card(
        48, 524, 210, 208,
        "Médico / Hospital",
        [
            "Envia 30 medidas da",
            "citologia (PAAF) em JSON",
            "",
            "• Swagger UI (/docs)",
            "• Integração REST",
            "",
            "Decisão final é médica",
        ],
        accent="#0F766E",
    )

    c.card(
        296, 524, 232, 208,
        "Balanceador & Escala",
        [
            "Docker Compose (:8080):",
            "• nginx (3 réplicas fixas)",
            "• header X-Replica",
            "",
            "Kubernetes (:8081):",
            "• Service + HPA (CPU 50%)",
            "• 1 → 4 réplicas automático",
        ],
        accent="#059669", tag="Escala",
    )

    c.card(
        566, 524, 248, 208,
        "API FastAPI Stateless",
        [
            "`src/api_triagem/app.py`",
            "Validação Pydantic (422)",
            "",
            "• POST /prever (~10 ms)",
            "• POST /explicar (~2–3 s)",
            "• GET /saude (probes)",
            "• GET /metricas",
        ],
        accent="#0D9488", tag="N réplicas",
    )

    c.card(
        852, 524, 278, 208,
        "Fatos Python + LLM",
        [
            "`src/interpretacao_llm/`",
            "1. Python calcula prob., faixa",
            "   e top-4 fatores (zero cálculo",
            "   na LLM)",
            "2. Prompt <dados> + JSON",
            "3. Provedor via .env (Groq /",
            "   OpenAI / Gemini / Ollama)",
        ],
        accent="#7C3AED", tag="IA Gen",
    )

    c.card(
        1168, 524, 224, 208,
        "Observabilidade",
        [
            "• Logs JSON estruturados",
            "  por requisição (stdout)",
            "• Contagem por rota/classe",
            "• Latência média e p95",
            "• Consumo de tokens LLM",
            "• 8 checagens + LLM-juiz",
            "`avaliacao.py`",
        ],
        accent="#475569", tag="Monitor",
    )

    # Seta do artefato para a API (desviando do título da seção 2)
    c.arrow([(690, 448), (690, 524)], "#B45309", "arrow-amber", "carrega no boot", (760, 469))

    # Setas da camada online
    c.arrow([(258, 628), (296, 628)], "#0F766E", "arrow-teal", "HTTP")
    c.arrow([(528, 628), (566, 628)], "#059669", "arrow-teal", "dist.")
    c.arrow([(814, 604), (852, 604)], "#6D28D9", "arrow-violet", "/explicar")
    c.arrow([(852, 652), (814, 652)], "#6D28D9", "arrow-violet", "JSON")
    c.arrow([(1130, 628), (1168, 628)], "#475569", "arrow-slate", "métricas")

    # Nota inferior dentro da camada 2 sobre nuvem opcional
    c.parts.append(
        f'<text x="48" y="768" fill="#065F46" font-family="{FONT}" font-size="12" font-weight="600">'
        + escape("Extra opcional (IaC em infra/oci/): mesma imagem Docker preparada em Terraform na Oracle Cloud (Load Balancer + Pool ARM 1–2 VMs).")
        + "</text>"
    )

    c.footer(
        "Aviso clínico: sistema acadêmico de apoio à triagem — NÃO faz diagnóstico. A decisão clínica é sempre do médico.   |   Diagrama gerado por scripts/gerar_diagramas.py"
    )
    return c.render()


def gerar_fluxo_ag_validacao() -> str:
    c = SvgCanvas(1440, 780)
    c.header(
        "Algoritmo Genético e Protocolo Experimental Sem Data Leakage",
        "Codificação híbrida, operadores evolutivos, prevenção de vazamento de dados e comparativo Fase 1 × Fase 2",
        badge="REQUISITO 1 · ML & AG",
    )

    # ── FAIXA 1: DIVISÃO DOS DADOS ─────────────────────────────────────────────
    c.section(
        28, 100, 1384, 118,
        "1. PROTOCOLO DE DIVISÃO ESTRATIFICADA — 569 EXAMES (~37% MALIGNOS EM CADA CONJUNTO, SEED = 42)",
        fill="#F8FAFC", stroke="#CBD5E1", title_color="#0F172A",
    )
    # Barra proporcional 70 / 15 / 15
    bar_x, bar_y, bar_w, bar_h = 48, 144, 1344, 52
    w_tr = int(bar_w * 0.70)
    w_val = int(bar_w * 0.15)
    w_te = bar_w - w_tr - w_val

    c.parts.append(f'<rect x="{bar_x}" y="{bar_y}" width="{w_tr}" height="{bar_h}" rx="8" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.5"/>')
    c.parts.append(
        f'<text x="{bar_x + w_tr / 2}" y="{bar_y + 23}" text-anchor="middle" fill="#1E3A8A" font-family="{FONT}" font-size="14" font-weight="700">'
        'TREINO — 70% (397 exames)</text>'
    )
    c.parts.append(
        f'<text x="{bar_x + w_tr / 2}" y="{bar_y + 41}" text-anchor="middle" fill="#1E40AF" font-family="{FONT}" font-size="12">'
        'Único conjunto visto pelo AG (CV 5 folds com StandardScaler dentro do Pipeline)</text>'
    )

    vx = bar_x + w_tr + 6
    c.parts.append(f'<rect x="{vx}" y="{bar_y}" width="{w_val - 6}" height="{bar_h}" rx="8" fill="#FEF3C7" stroke="#D97706" stroke-width="1.5"/>')
    c.parts.append(
        f'<text x="{vx + (w_val - 6) / 2}" y="{bar_y + 23}" text-anchor="middle" fill="#92400E" font-family="{FONT}" font-size="13.5" font-weight="700">'
        'VALIDAÇÃO — 15% (86)</text>'
    )
    c.parts.append(
        f'<text x="{vx + (w_val - 6) / 2}" y="{bar_y + 41}" text-anchor="middle" fill="#92400E" font-family="{FONT}" font-size="11.5">'
        'Escolha por regra fixa</text>'
    )

    tx = vx + w_val
    c.parts.append(f'<rect x="{tx}" y="{bar_y}" width="{w_te}" height="{bar_h}" rx="8" fill="#FEE2E2" stroke="#DC2626" stroke-width="1.5"/>')
    c.parts.append(
        f'<text x="{tx + w_te / 2}" y="{bar_y + 23}" text-anchor="middle" fill="#991B1B" font-family="{FONT}" font-size="13.5" font-weight="700">'
        'TESTE — 15% (86)</text>'
    )
    c.parts.append(
        f'<text x="{tx + w_te / 2}" y="{bar_y + 41}" text-anchor="middle" fill="#991B1B" font-family="{FONT}" font-size="11.5">'
        '1 única vez (trava JSON)</text>'
    )

    # ── FAIXA 2: ANATOMIA DO CROMOSSOMO HÍBRIDO ────────────────────────────────
    c.section(
        28, 236, 1384, 134,
        "2. ANATOMIA DO CROMOSSOMO HÍBRIDO — CADA INDIVÍDUO REPRESENTA UM PIPELINE COMPLETO",
        fill="#EEF2FF", stroke="#A5B4FC", title_color="#312E81",
    )
    c.card(48, 276, 230, 76, "Gene: Modelo", ["Categórico: LR | RF | KNN"], accent="#4F46E5", tag="1 gene")
    c.card(298, 276, 380, 76, "Genes: Hiperparâmetros", ["LR (log10 C, weight) · RF (trees, depth, leaf) · KNN (k, w)"], accent="#4338CA", tag="7 genes")
    c.card(698, 276, 420, 76, "Genes: Máscara de Medidas (30 bits)", ["Bit 1 = usa medida · Bit 0 = descarta (mín. 1 ativa)"], accent="#0284C7", tag="30 bits")
    c.card(1138, 276, 254, 76, "Gene: Limiar de Decisão", ["Real contínuo: 0,10 a 0,70"], accent="#0F766E", tag="1 gene")

    # ── FAIXA 3: CICLO EVOLUTIVO ───────────────────────────────────────────────
    c.section(
        28, 388, 1384, 198,
        "3. LAÇO EVOLUTIVO (ATÉ 15 GERAÇÕES · PARADA POR ESTAGNAÇÃO = 8 GERAÇÕES · 3 CONFIGS × 3 SEMENTES)",
        fill="#F0FDF4", stroke="#86EFAC", title_color="#14532D",
    )
    c.card(48, 426, 200, 114, "1. População Inicial", ["Indivíduos aleatórios", "+ Hotstart (campeão", "da Fase 1: LR 24 feat.)"], accent="#16A34A")
    c.card(284, 426, 240, 114, "2. Fitness Paralelo", ["F2 (CV 5 folds no treino)", "− 0,02 × (medidas / 30)", "Cache + joblib paralelo"], accent="#0284C7")
    c.card(560, 426, 200, 114, "3. Elitismo + Torneio", ["Top 2 passam intactos", "Seleção por torneio k=3", "(evita pressão fraca)"], accent="#2563EB")
    c.card(796, 426, 240, 114, "4. Cruzamento (0,9)", ["Uniforme: categ./int./bits", "Aritmético: reais (C, limiar)", "Sempre válido entre modelos"], accent="#7C3AED")
    c.card(1072, 426, 320, 114, "5. Mutação + Reparo", ["Gaussiana c/ clip (reais/inteiros)", "Bit-flip 5% na máscara + troca modelo", "Garante ≥ 1 medida ativa"], accent="#D97706")

    c.arrow([(248, 483), (284, 483)], "#15803D", "arrow-teal")
    c.arrow([(524, 483), (560, 483)], "#0284C7", "arrow-blue")
    c.arrow([(760, 483), (796, 483)], "#2563EB", "arrow-blue")
    c.arrow([(1036, 483), (1072, 483)], "#6D28D9", "arrow-violet")
    c.arrow(
        [(1232, 540), (1232, 568), (404, 568), (404, 540)],
        "#B45309", "arrow-amber", "nova geração (até 15 ou paciência = 8)", (818, 563), dashed=True,
    )

    # ── FAIXA 4: RESULTADO COMPARATIVO NO TESTE ────────────────────────────────
    c.section(
        28, 602, 1384, 136,
        "4. RESULTADO OFICIAL NO CONJUNTO DE TESTE (86 EXAMES · 32 MALIGNOS — AVALIADO UMA ÚNICA VEZ)",
        fill="#FFFBEB", stroke="#FCD34D", title_color="#78350F",
    )
    c.card(
        48, 636, 405, 88,
        "Baseline — Fase 1 (GridSearch + Limiar)",
        ["LR · 24 medidas · limiar 0,33", "Recall 0,969 · F2 0,969 · 1 FN · 1 FP"],
        accent="#64748B", tag="Original",
    )
    c.card(
        490, 636, 440, 88,
        "Vencedor — Fase 2 (AG E1 · seed 2)",
        ["LR (C=0,378, balanced) · 12 medidas · limiar 0,38", "Recall 1,000 · F2 0,988 · 0 FN · 2 FP (metade das medidas)"],
        accent="#059669", fill="#F0FDF4", stroke="#10B981", tag="Otimizado",
    )
    c.card(
        966, 636, 426, 88,
        "Achados Críticos de Rigor Científico",
        ["• E3 (pop 30, mut. forte) sobreajustou à CV (pior val.)", "• Diferença no teste = 1 exame (não conclusiva estatist.)"],
        accent="#B45309", tag="Honestidade",
    )
    c.arrow([(453, 680), (490, 680)], "#059669", "arrow-teal")

    c.footer(
        "Regra de escolha na validação (definida antes): maior Recall (M) → maior F2 → menos medidas → maior fitness em CV.   |   scripts/gerar_diagramas.py"
    )
    return c.render()


def gerar_servico_escalabilidade_llm() -> str:
    c = SvgCanvas(1440, 810)
    c.header(
        "Escalabilidade Automática e Pipeline Anti-Alucinação com LLM",
        "Demonstração de réplicas (Docker + nginx), autoscaling real (Kubernetes HPA) e separação entre cálculo Python e redação LLM",
        badge="REQUISITOS 2 & 3 · ESCALA + LLM",
    )

    # ── METADE SUPERIOR: ESCALABILIDADE ────────────────────────────────────────
    c.section(
        28, 100, 630, 300,
        "A. ESCALA HORIZONTAL FIXA — DOCKER COMPOSE (LOCAL)",
        fill="#F0F9FF", stroke="#7DD3FC", title_color="#0C4A6E",
    )
    c.card(
        48, 146, 215, 194,
        "Balanceador nginx",
        [
            "`deploy/nginx.conf`",
            "Porta pública :8080",
            "",
            "• DNS dinâmico Docker",
            "  (resolver 127.0.0.11)",
            "• Header X-Replica",
            "• Round-robin validado",
        ],
        accent="#0284C7", tag="Proxy",
    )
    c.card(322, 146, 314, 56, "api-1 (172.19.0.2:8000)", ["FastAPI stateless · healthcheck /saude OK"], accent="#0D9488", title_size=13, line_size=11.5)
    c.card(322, 215, 314, 56, "api-2 (172.19.0.3:8000)", ["FastAPI stateless · healthcheck /saude OK"], accent="#0D9488", title_size=13, line_size=11.5)
    c.card(322, 284, 314, 56, "api-3 (172.19.0.4:8000)", ["FastAPI stateless · healthcheck /saude OK"], accent="#0D9488", title_size=13, line_size=11.5)

    c.arrow([(263, 210), (322, 174)], "#0284C7", "arrow-blue")
    c.arrow([(263, 243), (322, 243)], "#0284C7", "arrow-blue")
    c.arrow([(263, 276), (322, 312)], "#0284C7", "arrow-blue")
    c.parts.append(
        f'<text x="48" y="378" fill="#0C4A6E" font-family="{FONT}" font-size="11.8">'
        "Comprovado nos Prints 7–9: 9 chamadas ao /saude distribuídas entre os 3 IPs internos."
        "</text>"
    )

    c.section(
        682, 100, 730, 300,
        "B. ESCALABILIDADE AUTOMÁTICA — KUBERNETES + HPA (TESTADO EM CARGA)",
        fill="#ECFDF5", stroke="#6EE7B7", title_color="#065F46",
    )
    c.card(
        702, 146, 200, 145,
        "Carga & Service",
        [
            "`teste_carga.py`",
            "30 conexões · 5 min",
            "",
            "`Service tc-api`",
            "localhost:8081",
        ],
        accent="#059669", tag="Tráfego",
    )
    c.card(
        938, 146, 224, 145,
        "Deployment tc-api",
        [
            "Início: 1 pod (2% CPU)",
            "Pico: 4 pods (399% CPU)",
            "Vazão: ~90 → ~260 req/s",
            "0 reinícios sob carga",
            "Pós-carga: volta a 1 pod",
        ],
        accent="#0F766E", tag="1 → 4 pods",
    )
    c.card(
        1196, 146, 196, 145,
        "HPA + metrics",
        [
            "`k8s/hpa.yaml`",
            "Alvo: 50% de CPU",
            "Medição a cada ~15 s",
            "Scale-down: janela",
            "de estabilização 120 s",
        ],
        accent="#047857", tag="Auto",
    )
    c.arrow([(902, 218), (938, 218)], "#059669", "arrow-teal")
    c.arrow([(1196, 196), (1162, 196)], "#047857", "arrow-teal", "escala")
    c.arrow([(1162, 244), (1196, 244)], "#475569", "arrow-slate", "CPU %", dashed=True)
    c.parts.append(
        f'<text x="702" y="330" fill="#065F46" font-family="{FONT}" font-size="11.8">'
        "Comprovado nos Prints 10–13 (Docker Desktop kubeadm). Limite de 4 réplicas = limite do PC."
        "</text>"
    )
    c.parts.append(
        f'<text x="702" y="354" fill="#475569" font-family="{FONT}" font-size="11.5">'
        "Nuvem opcional (IaC): Terraform OCI em infra/oci/ (Load Balancer + Pool ARM 1–2 VMs; bloqueado por falta de capacidade gratuita)."
        "</text>"
    )

    # ── METADE INFERIOR: PIPELINE ANTI-ALUCINAÇÃO LLM ──────────────────────────
    c.section(
        28, 422, 1384, 336,
        "C. PIPELINE DE INTERPRETAÇÃO CLÍNICA — PYTHON CALCULA OS FATOS, A LLM APENAS REDIGE",
        fill="#FAF5FF", stroke="#C4B5FD", title_color="#4C1D95",
    )

    c.card(
        48, 466, 248, 220,
        "1. Entrada & Validação",
        [
            "Payload JSON (30 medidas)",
            "",
            "Pydantic valida:",
            "• Valores finitos (sem NaN/Inf)",
            "• Medidas ≥ 0 (domínio físico)",
            "• id_exame sanitizado (regex)",
            "",
            "Inválido → HTTP 422",
        ],
        accent="#6D28D9", tag="Guard 1",
    )

    c.card(
        336, 466, 270, 220,
        "2. Motor de Fatos",
        [
            "`modelo_triagem.joblib`",
            "",
            "Calcula determinísticamente:",
            "• Probabilidade (<0,01 a >0,99)",
            "• Classe (limiar 0,38) e faixa",
            "• Top-4 medidas (coef × z em LR)",
            "",
            "POST /prever retorna aqui (~10 ms)",
        ],
        accent="#0F766E", tag="Python",
    )

    c.card(
        646, 466, 330, 220,
        "3. Prompt Engineering & LLM",
        [
            "`src/interpretacao_llm/explicador.py`",
            "",
            "• SYSTEM_PROMPT: persona médica, regras",
            "• Delimitadores <dados>...</dados>",
            "  (sem id_exame externo — LGPD/segurança)",
            "• Temperatura 0,2 + JSON estrito",
            "• Provedor via .env (Groq / OpenAI / Ollama)",
            "• Timeout configurável + reuso de cliente",
        ],
        accent="#7C3AED", tag="POST /explicar",
    )

    c.card(
        1016, 466, 376, 220,
        "4. Resposta, Qualidade & Fallback",
        [
            "JSON estruturado para o médico:",
            "  { resumo, fatores[], recomendacao, aviso }",
            "",
            "Avaliação (avaliacao.py):",
            "• 8 checagens automáticas (números fiéis, aviso,",
            "  classe coerente, faixa de atenção, tamanho)",
            "• LLM-juiz (fidelidade, clareza, utilidade, cautela)",
            "Falha da LLM → mantém triagem + aviso médico",
        ],
        accent="#B45309", tag="Guard 2",
    )

    c.arrow([(296, 576), (336, 576)], "#6D28D9", "arrow-violet")
    c.arrow([(606, 576), (646, 576)], "#7C3AED", "arrow-violet", "Fatos")
    c.arrow([(976, 576), (1016, 576)], "#B45309", "arrow-amber", "JSON")

    c.parts.append(
        f'<text x="48" y="726" fill="#4C1D95" font-family="{FONT}" font-size="12" font-weight="600">'
        + escape("Base para o Módulo 3: o bloco <dados> desacoplado permite injetar trechos de protocolos/laudos via RAG sem alterar o contrato da API.")
        + "</text>"
    )

    c.footer(
        "Segurança clínica: /prever independe da LLM e qualquer falha externa degrada graciosamente mantendo a probabilidade e o aviso médico.   |   scripts/gerar_diagramas.py"
    )
    return c.render()


def encontrar_navegador() -> Path | None:
    candidatos = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    ]
    for p in candidatos:
        if p.exists():
            return p
    for cmd in ("msedge", "chrome", "google-chrome", "chromium"):
        found = shutil.which(cmd)
        if found:
            return Path(found)
    return None


def exportar_png(svg_path: Path, width: int, height: int, browser: Path | None) -> bool:
    if not browser:
        return False
    png_path = svg_path.with_suffix(".png")
    html_tmp = svg_path.with_suffix(".tmp.html")
    svg_text = svg_path.read_text(encoding="utf-8")
    html_tmp.write_text(
        f"<!doctype html><html><head><meta charset='utf-8'>"
        f"<style>html,body{{margin:0;padding:0;background:#fff;overflow:hidden;}}</style>"
        f"</head><body>{svg_text}</body></html>",
        encoding="utf-8",
    )
    try:
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            f"--window-size={width},{height}",
            f"--screenshot={png_path}",
            html_tmp.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return res.returncode == 0 and png_path.exists()
    finally:
        html_tmp.unlink(missing_ok=True)


def main() -> None:
    SAIDA.mkdir(parents=True, exist_ok=True)
    browser = encontrar_navegador()
    diagramas = [
        ("01_arquitetura_geral.svg", gerar_arquitetura_geral(), 1440, 840),
        ("02_fluxo_ag_validacao.svg", gerar_fluxo_ag_validacao(), 1440, 780),
        ("03_servico_escalabilidade_llm.svg", gerar_servico_escalabilidade_llm(), 1440, 810),
    ]
    for nome, conteudo, w, h in diagramas:
        svg_path = SAIDA / nome
        svg_path.write_text(conteudo, encoding="utf-8")
        ok_png = exportar_png(svg_path, w, h, browser)
        status_png = f"+ {svg_path.with_suffix('.png').name}" if ok_png else "(PNG não gerado: navegador ausente)"
        print(f"OK: {svg_path.relative_to(RAIZ)} {status_png}")


if __name__ == "__main__":
    main()
