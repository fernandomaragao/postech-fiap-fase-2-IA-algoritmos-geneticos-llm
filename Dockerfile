# Imagem da API de triagem (Requisito 2). Stateless: escala horizontalmente no Compose ou Kubernetes.
FROM python:3.13-slim

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-cache-dir --no-deps .

COPY models/modelo_triagem.joblib models/modelo_triagem.joblib

# Executa como usuário sem privilégios de root
RUN useradd --create-home --shell /usr/sbin/nologin appuser && chown -R appuser:appuser /app
USER appuser

ENV LOG_LEVEL=INFO
ENV UVICORN_WORKERS=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/saude')"
CMD ["sh", "-c", "uvicorn api_triagem.app:app --host 0.0.0.0 --port 8000 --workers ${UVICORN_WORKERS:-1} --proxy-headers"]
