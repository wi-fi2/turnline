# Hugging Face Spaces (Docker SDK): builds the web client, installs the server, bakes in the models.
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npx tsc --noEmit && npx vite build --outDir /static

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 && rm -rf /var/lib/apt/lists/*
# Spaces run the container as uid 1000.
RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH \
    TURNLINE_HOME=/home/user/app/data \
    OMP_NUM_THREADS=2
WORKDIR /home/user/app
COPY --chown=user pyproject.toml README.md LICENSE ./
COPY --chown=user src ./src
COPY --chown=user --from=web /static ./src/turnline/static
COPY --chown=user recordings ./recordings
# Bakes in the LJ Speech Piper voice (public-domain data). The lessac voice the live benchmarks used
# is not baked in: its training data is under a research-only, no-redistribution licence (tts.py).
RUN pip install --no-cache-dir --user ".[speech]" && turnline fetch-models --whisper base --voice ljspeech
EXPOSE 7860
# With a GROQ_API_KEY secret the agent answers live (and records); without one it runs the keyless
# demo, which answers from recorded replies and says so on the page. Traces keep timings only:
# visitors' transcripts and the replies are not logged (no --log-text).
CMD ["sh", "-c", "turnline serve --host 0.0.0.0 --port 7860 --trust-proxy --voice ljspeech --traces /tmp/turns.jsonl --llm-mode $([ -n \"$GROQ_API_KEY\" ] && echo auto || echo demo)"]
