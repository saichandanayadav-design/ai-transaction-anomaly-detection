FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt && useradd --create-home --uid 10001 demo
COPY risk/ ./risk/
COPY data/ ./data/
COPY dashboard.py .
COPY .streamlit/config.toml ./.streamlit/config.toml
RUN chown demo:demo /app
USER demo
EXPOSE 8000 8501
CMD ["python","-m","uvicorn","risk.api:app","--host","0.0.0.0","--port","8000"]
