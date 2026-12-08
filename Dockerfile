# syntax=docker/dockerfile:1
# =============================================================================
# Qwen4-35B-A3B llama.cpp CUDA 服务镜像 — 目标平台: NVIDIA DGX Spark (GB10)
# linux/arm64。基础镜像 tag 已于 2026-12-08 在 Docker Hub 核实存在 arm64 变体:
#   nvidia/cuda:13.0.2-devel-ubuntu24.04 / :13.0.2-runtime-ubuntu24.04
# sm_121 自 CUDA 12.9 起支持(CUDA 12.9.0 Release Notes);本镜像用已核实 arm64 的 13.0.2。
# =============================================================================
ARG CUDA_VER=13.0.2
ARG UBUNTU_VER=ubuntu24.04

FROM --platform=linux/arm64 nvidia/cuda:${CUDA_VER}-devel-${UBUNTU_VER} AS builder
ARG LLAMA_CPP_REF=master
# 官方 dgx-spark-playbooks 用 121a-real; llama.cpp CMake 会把 12x 自动重写为 12xa(SASS 相同)
ARG CMAKE_CUDA_ARCHITECTURES=121a-real
ARG LLAMA_REPO=https://github.com/ggml-org/llama.cpp

RUN apt-get update && apt-get install -y --no-install-recommends \
      git ca-certificates cmake ninja-build g++ libcurl4-openssl-dev libssl-dev libnuma-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN --mount=type=cache,target=/root/.git \
    git clone ${LLAMA_REPO} llama.cpp \
    && git -C llama.cpp checkout ${LLAMA_CPP_REF} \
    && git -C llama.cpp rev-parse HEAD > /src/LLAMA_BUILD_INFO

# 官方 DGX Spark llama.cpp playbook 用 GGML_NATIVE=ON + 架构 121(排障文档)
RUN cmake -S llama.cpp -B build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_SHARED_LIBS=OFF \
      -DGGML_NATIVE=ON \
      -DGGML_CUDA=ON \
      -DGGML_CURL=ON \
      -DGGML_RPC=ON \
      -DGGML_CUDA_GRAPHS=ON \
      -DCMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES} \
    && cmake --build build --config Release -j "$(nproc)" \
         --target llama-cli llama-mtmd-cli llama-server llama-gguf-split

FROM --platform=linux/arm64 nvidia/cuda:${CUDA_VER}-runtime-${UBUNTU_VER} AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
      curl libgomp1 libcurl4 libnuma1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -r -u 1000 -m llama

COPY --from=builder /src/LLAMA_BUILD_INFO /opt/LLAMA_BUILD_INFO
COPY --from=builder /src/llama.cpp/build/bin/llama-cli        /usr/local/bin/
COPY --from=builder /src/llama.cpp/build/bin/llama-mtmd-cli   /usr/local/bin/
COPY --from=builder /src/llama.cpp/build/bin/llama-server     /usr/local/bin/
COPY --from=builder /src/llama.cpp/build/bin/llama-gguf-split /usr/local/bin/
COPY scripts/ /opt/qwen4/scripts/

ENV PORT=8080 \
    QWEN_LLAMA_SERVER=/usr/local/bin/llama-server \
    QWEN_MODELS_DIR=/models \
    QWEN_LLAMA_DIR=/opt/llama-unused
USER llama
EXPOSE 8080
# 统一内存机器首启加载 40GB+ 模型很慢,start_period 在 compose 里放宽
HEALTHCHECK --interval=30s --timeout=10s --retries=20 --start-period=900s \
  CMD curl -fsS "http://127.0.0.1:${PORT}/health" || exit 1

# 默认复用仓库脚本(采样/engram/MTP 参数与裸机完全一致)
ENTRYPOINT ["/bin/bash", "/opt/qwen4/scripts/03-serve-llamacpp.sh"]
CMD []