FROM python:3.12-slim-bookworm AS build
RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
ARG INCLUDE_MODEL=1
RUN mkdir -p /models && if [ "$INCLUDE_MODEL" = "1" ]; then \
    curl -fsSL --retry 2 --max-time 180 https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip -o /tmp/vosk.zip \
    && echo '961d5ff98a17f4aa6de69864d0aa71fa5bac682301d2b5d17a3f24c5c99a46d4  /tmp/vosk.zip' | sha256sum -c - \
    && python -m zipfile -e /tmp/vosk.zip /models \
    && rm /tmp/vosk.zip; \
    fi
RUN python -m venv /opt/pult
WORKDIR /build
COPY pyproject.toml README.md ./
COPY ds_pult ./ds_pult
RUN /opt/pult/bin/pip install --no-cache-dir .

FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libopus0 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --create-home pult
COPY --from=build /opt/pult /opt/pult
COPY --from=build /models /models
ENV PATH="/opt/pult/bin:$PATH" VOSK_MODEL_DIR="/models/vosk-model-small-ru-0.22" PYTHONUNBUFFERED=1
WORKDIR /home/pult
USER pult
ENTRYPOINT ["python", "-m", "ds_pult"]
