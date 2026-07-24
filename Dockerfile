FROM python:3.11-slim

WORKDIR /app

# Install only the serving deps (no torch/transformers in the image)
COPY requirements.txt .
RUN pip install --no-cache-dir \
    scikit-learn pandas joblib fastapi "uvicorn[standard]" pydantic

COPY src/ src/
COPY models/sentiment_model.joblib models/
COPY models/metrics.json models/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
