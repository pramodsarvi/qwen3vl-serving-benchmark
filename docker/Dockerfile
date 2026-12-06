# Benchmark image: the repo's code at one commit + the exact tested Python environment.
# Model weights, data and results stay outside the image (mounted by docker/run.sh).
#   docker/build.sh            # tags qwen3vl-bench:<commit> and :latest
#   docker/run.sh orchestrator/ramp.sh    # see docker/run.sh for mounts and env vars
# Needs on the host: NVIDIA driver >= 580 (CUDA 13.0) and the NVIDIA Container Toolkit.
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 \
    HF_HOME=/root/.cache/huggingface
# redis-server: the orchestrator's job queue; ffmpeg: prepare_data.py; git: run-info.txt records the commit;
# build-essential: Triton / FlashInfer compile kernels at first use
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git ffmpeg redis-server build-essential \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv

WORKDIR /app
# 1. Python environment first (cached unless the lock changes): same path as setup.sh makes on the host,
#    so every script's .venv/bin/python works unchanged.
COPY docker/requirements.lock docker/requirements.lock
RUN uv python install 3.12.16 \
    && uv venv .venv --python 3.12.16 \
    && VIRTUAL_ENV=/app/.venv uv pip install --no-deps -r docker/requirements.lock \
    && rm -rf /root/.cache/uv

# 2. Optional DALI environment for blog/decode/ (kept apart from the serving packages)
ARG WITH_DALI=1
RUN if [ "$WITH_DALI" = 1 ]; then \
        uv venv dali --python 3.12.16 \
        && VIRTUAL_ENV=/app/dali uv pip install --extra-index-url https://pypi.nvidia.com \
             nvidia-dali-cuda130==2.4.0 pillow \
        && rm -rf /root/.cache/uv; fi

# 3. The code (with .git, so results record the exact commit)
COPY . /app
RUN git config --global --add safe.directory /app && chmod +x docker/entrypoint.sh *.sh orchestrator/run.sh
ENV PATH=/app/.venv/bin:$PATH

ENTRYPOINT ["/app/docker/entrypoint.sh"]
CMD ["bash"]
