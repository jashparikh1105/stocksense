# Container image for Hugging Face Spaces (Docker SDK), Render, Railway, or any server.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
# libgomp is needed by XGBoost on slim images
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as user 1000
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt
COPY --chown=user . .
USER user

ENV PORT=8501
EXPOSE 8501
HEALTHCHECK CMD curl --fail http://localhost:${PORT}/_stcore/health || exit 1
CMD streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0
