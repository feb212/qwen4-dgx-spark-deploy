#!/usr/bin/env bash
# =============================================================================
# 04-serve-vllm.sh — 用 vLLM 部署 Qwen4-35B-A3B-FP8 (OpenAI 兼容 :8000)
# 默认走容器(VLLM_IMAGE)，--local 直接用本机 `vllm` 命令。
# ⚠️ vLLM/GB10 组合的必需启动参数尚未完全核实: 先按本脚本默认启动,失败时
#    单机不需要 --enforce-eager(官方单机 recipe 用 CUDA graphs; 上游 vllm#46253 仅对
#    跨机 TP 建议加)。若 graph capture 出问题再用 --extra "--enforce-eager" 排查。
#
# 用法:
#   scripts/04-serve-vllm.sh                    # 容器 + FP8 本地权重
#   scripts/04-serve-vllm.sh --local --extra "--enforce-eager"
#   scripts/04-serve-vllm.sh --dry-run
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${REPO_ROOT}/.env" ]]; then
  set -a; # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"; set +a
fi

MODELS_DIR="${QWEN_MODELS_DIR:-${HOME}/models/qwen4}"
FP8_DIR="${MODELS_DIR}/fp8"
FP8_REPO="${QWEN_FP8_REPO:-Qwen/Qwen4-35B-A3B-FP8}"
# 默认 = NVIDIA 官方 dgx-spark-playbooks 128GB 线现 pin 的 NGC 镜像(2026-12-08 核实)。
# 分档官方镜像: 64GB 线官方 playbook 直接用上游 vllm/vllm-openai:v0.28.0(即上游有发 arm64,
# B4 已解决); 128GB b12x 线 eugr/spark-vllm-b12x:nightly-20261015; 64GB Nemotron 线
# eugr/spark-vllm:nightly-20261016; 早期 tag 回退 nvcr.io/nvidia/vllm:26.05-py3。
VLLM_IMAGE="${VLLM_IMAGE:-nvcr.io/nvidia/vllm:26.10.pre1-py3}"
PORT="${VLLM_PORT:-8000}"
# 0.70 = NVIDIA vLLM Release Notes 对统一内存平台(DGX Spark/Jetson)的官方建议;
# 官方 playbook 同步脚本实测: NGC 27B 线 0.60, 64GB/b12x 线 0.8(合理区间 0.6~0.8)
GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.70}"
MAX_LEN="${VLLM_MAX_MODEL_LEN:-262144}"
EXTRA="${VLLM_EXTRA_ARGS:-}"
LOCAL=0
DRY_RUN=0
USE_REMOTE_REPO=0

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die() { printf 'ERROR: %s\n' "$1" >&2; if [[ $# -gt 1 ]]; then printf 'HINT : %s\n' "$2" >&2; fi; exit 1; }

usage() {
  cat <<'EOF'
vLLM 路线部署 Qwen4-35B-A3B-FP8(DGX Spark / GB10, linux/arm64)。

选项:
  --local            不用容器,直接运行本机 vllm(需 pip 安装且支持 GB10)
  --port N           端口(默认 $VLLM_PORT)
  --max-len N        max-model-len(默认 $VLLM_MAX_MODEL_LEN; 原生 1048576)
  --gpu-mem-util F   gpu-memory-utilization(默认 $VLLM_GPU_MEM_UTIL)
                     注意: 统一内存机器上该值语义与独显不同,先小后大验证
  --repo             直接从 HF 拉 FP8_REPO 而非本地 --fp8 目录(需网络)
  --extra "ARGS"     追加任意 vllm serve 参数(引号包裹),如 "--enforce-eager"
  --dry-run          只打印命令
  -h|--help          帮助

已知注意项(务必阅读 docs/UNVERIFIED.md):
  * tokenizer: Qwen4 官方推荐 reference 实现(依赖 tiktoken + trust_remote_code),
    与 tokenizer-compat/ 的 jinja 模板 token id 可能不同 —— 本脚本已默认加
    --trust-remote-code;
  * attention 后端: sm_12x 上 cuDNN SDPA 有 head_dim<=128 限制(pytorch#181379, open),
    而 Qwen4 全注意力层 head_dim=256(官方 config.json 核实) —— 别强制 cuDNN 后端;
    NVIDIA 官方 playbook 启用 --enable-flashinfer-autotune, 建议显式走 FlashInfer 系;
    另注意 vllm#61007: FlashInfer FP8 GEMM 走 cuDNN 路径会挂, Cutlass 内核可避开;
  * --enforce-eager 单机不需要(官方单机脚本直接跑 CUDA graphs, compilation-config
    max_cudagraph_capture_size=64), 跨机 TP=2 才需要(上游 vllm#46253);
  * 官方 playbook 单机同步脚本参数组(可对照): --async-scheduling --max-num-seqs 8
    --enable-flashinfer-autotune --kv-cache-dtype fp8; docker 侧 --network host
    --shm-size=16g --ulimit memlock=-1;
  * 上游 vllm/vllm-openai:v0.28.0 为官方 64GB recipe 引用镜像(arm64 可用已由官方 playbook
    证实); 拉取失败时先核对 tag, 再考虑 NGC/社区镜像。
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --local)          LOCAL=1; shift ;;
    --port)           PORT="$2"; shift 2 ;;
    --max-len)        MAX_LEN="$2"; shift 2 ;;
    --gpu-mem-util)   GPU_MEM_UTIL="$2"; shift 2 ;;
    --repo)           USE_REMOTE_REPO=1; shift ;;
    --extra)          EXTRA="$2"; shift 2 ;;
    --dry-run)        DRY_RUN=1; shift ;;
    -h|--help)        usage; exit 0 ;;
    *) die "未知参数: $1" "运行 $0 --help 查看用法" ;;
  esac
done

MODEL_ARG="${FP8_REPO}"
if [[ ${USE_REMOTE_REPO} -eq 0 ]]; then
  if [[ -d "${FP8_DIR}" && -n "$(ls -A "${FP8_DIR}" 2>/dev/null)" ]]; then
    MODEL_ARG="${FP8_DIR}"
  else
    die "本地 FP8 目录不存在或为空: ${FP8_DIR}" "先运行: scripts/02-download-model.sh --fp8 ；或加 --repo 从 HF 在线拉取"
  fi
fi

SERVE=(vllm serve "${MODEL_ARG}"
  --trust-remote-code
  --served-model-name qwen4-35b-a3b
  --max-model-len "${MAX_LEN}"
  --gpu-memory-utilization "${GPU_MEM_UTIL}"
  --host 0.0.0.0 --port "${PORT}"
)
# shellcheck disable=SC2206
if [[ -n "${EXTRA}" ]]; then SERVE+=(${EXTRA}); fi

if [[ ${LOCAL} -eq 1 ]]; then
  command -v vllm >/dev/null 2>&1 || die "本机未安装 vllm" "pip install -U vllm (arm64+GB10 可用性未核实,失败请走容器或源码构建)"
  if [[ ${DRY_RUN} -eq 1 ]]; then log "命令: ${SERVE[*]}"; exit 0; fi
  log "本机启动 vllm serve: ${SERVE[*]}"
  exec "${SERVE[@]}"
fi

command -v docker >/dev/null 2>&1 || die "未安装 docker" "DGX OS 自带 nvidia-container-toolkit;确认 'docker info' 可见 GPU"
TTY_FLAG="-i"; [[ -t 1 ]] && TTY_FLAG="-it"
DOCKER=(docker run --rm "${TTY_FLAG}"
  --gpus all --ipc=host
  -e HF_HOME="${MODELS_DIR}/.cache/hf"
  -v "${MODELS_DIR}:${MODELS_DIR}"
  -p "${PORT}:8000"
  --name qwen4-vllm
  "${VLLM_IMAGE}"
)
if [[ ${DRY_RUN} -eq 1 ]]; then log "命令: ${DOCKER[*]} ${SERVE[*]}"; exit 0; fi
log "容器启动 vllm: image=${VLLM_IMAGE}"
exec "${DOCKER[@]}" "${SERVE[@]}"