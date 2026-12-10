# Hugging Face Space (Docker SDK) for the backend API.
# The GitHub Action .github/workflows/deploy-backend.yml copies this file into the Space
# with REF set to the pushed commit, so every push to main rebuilds the Space.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

ARG REPO=lucifer1642/nextgen2
ARG REF=main
WORKDIR /app
# Code + small model files (configs, thresholds, fusion model, plots) from GitHub
RUN curl -fsSL "https://github.com/${REPO}/archive/${REF}.tar.gz" | tar xz --strip-components=1 \
    && pip install --no-cache-dir -r requirements.txt \
    && python scripts/fetch_models.py

# Spaces run the container as uid 1000
ENV MPLCONFIGDIR=/tmp/matplotlib
RUN mkdir -p storage && useradd -m -u 1000 app && chown -R app /app
USER app

EXPOSE 8000
CMD ["python", "nextgen.py", "serve", "--host", "0.0.0.0", "--port", "8000"]
