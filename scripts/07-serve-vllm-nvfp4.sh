#!/usr/bin/env bash
# =============================================================================
# 07-serve-vllm-nvfp4.sh — RadixArk NVFP4 路线部署 Qwen4-35B-A3B(vLLM, :8000)
#
# 社区配方(prestonlogan/Qwen4-35B-Single-DGX-Spark v1.7.0)+ 本仓库用户
# 2026-12-08 真机部署实录(128GB gx10, driver 580.178.04)验证过的启动组合:
#   * NVFP4 在线量化检查点(~44GB, tokenizer 内置)
#   * KV cache 强制 BF16(auto): NVFP4 KV 需 CAKE QSA kernel,该镜像未给 sm_121a 构建
#   * engram(20B) 磁盘卸载 --engram-config {"disk_offload":true}(真机已验证)
#   * MoE 走 Marlin W4A16; 关闭 FlashInfer autotune(加快启动,启动更快但首次推理略慢)
#   * GPU_MEMORY_UTILIZATION 默认 0.60,>0.68 直接拒绝启动(GB10 硬冻结红线,真机实测)
#   * 首启 2-3 分钟 CuTe-DSL sm_121a 内核编译属正常;内核缓存持久化后重启不再重编译
#
# 与参考仓库的差异(有意为之):
#   * DFlash2 drafter(k=3,真机 142.9 tok/s 档)需要对 pin 镜像做源码补丁,
#     工具链在参考仓库内 —— 本脚本用 --spec dflash 时直接给出指引,不复制其代码。
#   * --spec mtp 用模型自带 2B MTP 头(参考配方提供 JSON),但本套件未真机验证。
#
# 用法:
#   scripts/02-download-model.sh --radixark        # 先下载(~45GB)
#   scripts/07-serve-vllm-nvfp4.sh                 # 容器后台启动 + 健康等待
#   scripts/07-serve-vllm-nvfp4.sh --spec mtp      # 启用 MTP 投机解码(未真机验证)
#   scripts/07-serve-vllm-nvfp4.sh --foreground    # 前台运行(调试)
#   scripts/07-serve-vllm-nvfp4.sh --dry-run
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${REPO_ROOT}/.env" ]]; then
  set -a; # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"; set +a
fi

MODELS_DIR="${QWEN_MODELS_DIR:-${HOME}/models/qwen4}"
MODEL_PATH="${RADIXARK_MODEL_PATH:-${MODELS_DIR}/radixark-nvfp4}"
MODEL_ID="${RADIXARK_MODEL_ID:-RadixArk/Qwen4-35B-A3B-NVFP4}"
MODEL_REV="${RADIXARK_MODEL_REVISION:-7d83fac3c8f038eebf69d6373e332853fb5001a7}"
IMAGE="${RADIXARK_IMAGE:-vllm/vllm-openai:qwen4-arm64-cu132@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67}"
PORT="${RADIXARK_PORT:-8000}"
UTIL="${RADIXARK_GPU_MEM_UTIL:-0.60}"
UTIL_CAP="${RADIXARK_UTIL_HARD_CAP:-0.68}"
MAX_LEN="${RADIXARK_MAX_MODEL_LEN:-262144}"
KV_DTYPE="${RADIXARK_KV_CACHE_DTYPE:-auto}"
INDEXER_KV_DTYPE="${RADIXARK_INDEXER_KV_DTYPE:-bf16}"
ENGRAM_OFFLOAD="${RADIXARK_ENGRAM_DISK_OFFLOAD:-true}"
MOE_BACKEND="${RADIXARK_MOE_BACKEND:-marlin}"
NO_AUTOTUNE="${RADIXARK_DISABLE_FLASHINFER_AUTOTUNE:-1}"
PREFIX_CACHING="${RADIXARK_ENABLE_PREFIX_CACHING:-1}"
KERNEL_CACHE="${RADIXARK_KERNEL_CACHE:-${HOME}/.cache/qwen4-vllm-kernel}"
SPEC="${RADIXARK_SPECULATIVE:-off}"
EXTRA="${RADIXARK_EXTRA_ARGS:-}"
CONTAINER_NAME="${RADIXARK_CONTAINER_NAME:-qwen4-vllm-nvfp4}"
WAIT_TIMEOUT="${RADIXARK_WAIT_TIMEOUT:-1800}"
FOREGROUND=0
DRY_RUN=0
NO_CACHE_DROP=0

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die() { printf 'ERROR: %s\n' "$1" >&2; if [[ $# -gt 1 ]]; then printf 'HINT : %s\n' "$2" >&2; fi; exit 1; }

usage() {
  cat <<EOF
RadixArk NVFP4 路线(vLLM, OpenAI 兼容 :${PORT})。

选项:
  --port N            端口(默认 ${PORT})
  --gpu-mem-util F    GPU 内存利用率(默认 ${UTIL}; >${UTIL_CAP} 拒绝启动,ALLOW_HIGH_UTIL=1 可覆盖)
  --max-len N         max-model-len(默认 ${MAX_LEN})
  --spec MODE         off(默认)|mtp(模型自带 MTP 头,未真机验证)|dflash(转参考仓库工具链)
  --model-path DIR    NVFP4 检查点目录(默认 ${MODEL_PATH};需含 config.json)
  --image REF         镜像(默认 digest-pinned ${IMAGE:0:60}...)
  --foreground        前台运行容器(调试用;默认后台 + restart=unless-stopped)
  --no-cache-drop     跳过启动前 page-cache 清理(不推荐)
  --wait-timeout N    健康等待秒数(默认 ${WAIT_TIMEOUT};首启含内核编译 2-3 分钟属正常)
  --dry-run           只打印命令
  -h|--help           帮助

安全红线(真机部署实录 2026-12-08):
  * GPU_MEMORY_UTILIZATION > ${UTIL_CAP} 在 128GB GB10 上可能整机硬冻结(不是 OOM,
    表现为系统无响应需强制断电)。脚本默认拒绝,勿轻易调高。
  * KV cache 必须 BF16(${KV_DTYPE}): 该镜像未给 sm_121a 构建 CAKE QSA(NVFP4 KV) kernel。
  * driver 580.178.04 为真机验证线;其它版本未验证(UNVERIFIED B22)。

启动后自检:
  scripts/06-healthcheck.sh --url http://127.0.0.1:${PORT} --timeout 120
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port)           PORT="$2"; shift 2 ;;
    --gpu-mem-util)   UTIL="$2"; shift 2 ;;
    --max-len)        MAX_LEN="$2"; shift 2 ;;
    --spec)           SPEC="$2"; shift 2 ;;
    --model-path)     MODEL_PATH="$2"; shift 2 ;;
    --image)          IMAGE="$2"; shift 2 ;;
    --foreground)     FOREGROUND=1; shift ;;
    --no-cache-drop)  NO_CACHE_DROP=1; shift ;;
    --wait-timeout)   WAIT_TIMEOUT="$2"; shift 2 ;;
    --dry-run)        DRY_RUN=1; shift ;;
    -h|--help)        usage; exit 0 ;;
    *) die "未知参数: $1" "运行 $0 --help 查看用法" ;;
  esac
done

# ---------- 前置检查 ----------
command -v docker >/dev/null 2>&1 || die "未安装 docker" "DGX OS 自带;确认 'docker info' 可见 GPU 且已装 nvidia-container-toolkit"
if command -v nvidia-smi >/dev/null 2>&1; then
  DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)"
  case "${DRIVER:-}" in
    580.*) log "driver ${DRIVER}: 真机验证线(2026-12-08 实录)" ;;
    "")    log "警告: 读不到 driver 版本(nvidia-smi 异常?);继续但请自行确认" ;;
    *)     log "警告: driver ${DRIVER} 非 580.x 真机验证线;CUDA graph vLLM 在其它 driver 上未验证(UNVERIFIED B22)" ;;
  esac
else
  log "警告: 本机无 nvidia-smi;若为容器外宿主机请确认 GPU 可用"
fi

# ---------- GB10 硬冻结保护线 ----------
if [[ "${UTIL}" != *[!0-9.]* || -z "${UTIL}" ]]; then
  die "RADIXARK_GPU_MEM_UTIL 非数值: ${UTIL}" ".env 中应为 0~1 的小数,如 0.60"
fi
if awk -v u="${UTIL}" -v c="${UTIL_CAP}" 'BEGIN { exit !(u > c) }'; then
  if [[ "${ALLOW_HIGH_UTIL:-0}" != "1" ]]; then
    die "拒绝启动: GPU_MEMORY_UTILIZATION=${UTIL} > ${UTIL_CAP}" \
        "128GB GB10 统一内存上超过 ${UTIL_CAP} 可能整机硬冻结(真机实测,非 OOM)。改回 <=${UTIL_CAP};确需覆盖: ALLOW_HIGH_UTIL=1 $0 ..."
  fi
  log "ALLOW_HIGH_UTIL=1: 无视 ${UTIL_CAP} 红线(util=${UTIL}),后果自负"
fi

# ---------- 投机解码模式 ----------
SPEC_ARG=()
MTP_JSON='{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"fp8"}'
case "${SPEC}" in
  off|none|false|0) SPEC="off" ;;
  mtp)
    log "启用 MTP 投机解码(k=1,模型自带 2B MTP 头)。注意: 本套件未真机验证此模式"
    SPEC_ARG=(--speculative-config "${MTP_JSON}") ;;
  dflash)
    die "DFlash2 drafter 模式不在本脚本内实现" \
        "它需要对 pin 镜像做源码补丁(工具链在 prestonlogan/Qwen4-35B-Single-DGX-Spark 的 tools/ 内)。请直接用该仓库的 start.sh,或保持 --spec off/mtp" ;;
  *) die "未知 --spec: ${SPEC}" "可选 off | mtp | dflash" ;;
esac

# ---------- 模型解析 ----------
USE_OFFLINE=0
if [[ -f "${MODEL_PATH}/config.json" ]]; then
  MODEL_ARG="${MODEL_PATH}"
  USE_OFFLINE=1
  log "使用本地检查点: ${MODEL_PATH}"
else
  MODEL_ARG="${MODEL_ID}"
  log "本地无检查点,容器内从 HF 在线拉取 ${MODEL_ID} @ ${MODEL_REV}(~44GB)"
  log "建议先宿主机下载: scripts/02-download-model.sh --radixark --mirror"
fi

# ---------- vllm serve 参数(与参考仓库 serve.sh 逐项对齐) ----------
SERVE=(vllm serve "${MODEL_ARG}"
  --served-model-name "${RADIXARK_SERVED_MODEL_NAME:-Qwen4-35B-A3B}"
  --host 0.0.0.0 --port "${PORT}"
  --trust-remote-code
  --dtype bfloat16
  --kv-cache-dtype "${KV_DTYPE}"
  --gpu-memory-utilization "${UTIL}"
  --max-model-len "${MAX_LEN}"
  --enable-auto-tool-choice
  --tool-call-parser qwen4
  --reasoning-parser qwen4
)
[[ -n "${INDEXER_KV_DTYPE}" ]] && SERVE+=(--attention-config.indexer_kv_dtype "${INDEXER_KV_DTYPE}")
if [[ "${ENGRAM_OFFLOAD}" = "true" || "${ENGRAM_OFFLOAD}" = "1" ]]; then
  SERVE+=(--engram-config '{"disk_offload":true}')
fi
if [[ "${NO_AUTOTUNE}" = "1" || "${NO_AUTOTUNE}" = "true" ]]; then
  SERVE+=(--disable-flashinfer-autotune)
fi
if [[ "${PREFIX_CACHING}" = "1" || "${PREFIX_CACHING}" = "true" ]]; then
  SERVE+=(--enable-prefix-caching)
fi
if [[ -n "${MOE_BACKEND}" && "${MOE_BACKEND}" != "auto" ]]; then
  SERVE+=(--moe-backend "${MOE_BACKEND}")
fi
# 在线量化目标层(参考仓库默认值;置 RADIXARK_TARGET_QUANT_CONFIG="" 可关闭)
TQC_DEFAULT='{"targets":{"re:.*\\.linear_attn\\.(in_proj_qkvz|out_proj)$":"nvfp4_weight_only","re:.*\\.mlp\\.shared_expert\\.(gate_up_proj|down_proj)$":"nvfp4_weight_only","re:.*\\.self_attn\\.(qkv_proj|o_proj)$":"fp8_per_channel"}}'
TQC="${RADIXARK_TARGET_QUANT_CONFIG-${TQC_DEFAULT}}"
if [[ -n "${TQC}" ]]; then
  SERVE+=(--quantization-config "${TQC}")
fi
if [[ ${#SPEC_ARG[@]} -gt 0 ]]; then SERVE+=("${SPEC_ARG[@]}"); fi
if [[ -n "${EXTRA}" ]]; then
  # shellcheck disable=SC2206
  read -r -a extra <<< "${EXTRA}"; SERVE+=("${extra[@]}")
fi
if [[ ${USE_OFFLINE} -eq 0 ]]; then
  SERVE+=(--revision "${MODEL_REV}")
fi

# ---------- page-cache 清理(参考仓库 start.sh 同款防冻结措施) ----------
drop_page_cache() {
  [[ ${NO_CACHE_DROP} -eq 1 ]] && { log "跳过 page-cache 清理(--no-cache-drop)"; return 0; }
  sync
  if docker image inspect busybox:1 >/dev/null 2>&1; then
    if docker run --rm --privileged busybox:1 sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null; then
      log "已清理 page-cache(降低统一内存冻结风险)"
    else
      log "警告: drop_caches 失败(继续启动)"
    fi
  else
    log "提示: 无 busybox:1 镜像,跳过 cache 清理(docker pull busybox:1 可启用防冻结清理)"
  fi
}

# ---------- 启动 ----------
RUN_ARGS=(
  --gpus all
  --ipc=host
  -p "${PORT}:8000"
  -v "${MODELS_DIR}:${MODELS_DIR}"
  -v "${KERNEL_CACHE}:/root/.cache/vllm"
  -e HF_HOME="${MODELS_DIR}/.cache/hf"
  -e HF_HUB_DISABLE_XET=1
  --name "${CONTAINER_NAME}"
)
[[ ${USE_OFFLINE} -eq 1 ]] && RUN_ARGS+=(-e HF_HUB_OFFLINE=1)
if [[ ${FOREGROUND} -eq 1 ]]; then
  TTY_FLAG="-i"; [[ -t 1 ]] && TTY_FLAG="-it"
  RUN_ARGS+=(--rm "${TTY_FLAG}")
else
  RUN_ARGS+=(-d --restart unless-stopped)
fi

if [[ ${DRY_RUN} -eq 1 ]]; then
  log "DRY-RUN,将执行:"
  printf 'docker run %q ' "${RUN_ARGS[@]}"
  printf '%q ' "${SERVE[@]}"
  printf '\n'
  exit 0
fi

log "启动 ${CONTAINER_NAME}(端口 ${PORT}, util=${UTIL}, max_len=${MAX_LEN}, kv=${KV_DTYPE}, spec=${SPEC})"
drop_page_cache
# 清理同名残留容器(幂等)
docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
docker run "${RUN_ARGS[@]}" "${IMAGE}" "${SERVE[@]}"

if [[ ${FOREGROUND} -eq 1 ]]; then
  log "前台运行中;Ctrl-C 停止。另开终端自检: scripts/06-healthcheck.sh --url http://127.0.0.1:${PORT} --timeout 120"
  exit 0
fi

# ---------- 健康等待 ----------
log "等待服务就绪(首启含 CuTe-DSL sm_121a 内核编译,2-3 分钟属正常;超时 ${WAIT_TIMEOUT}s)..."
WAITED=0
until curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
  RUNNING_NAMES="$(docker ps --format '{{.Names}}' || true)"
  if ! grep -qx "${CONTAINER_NAME}" <<< "${RUNNING_NAMES}"; then
    die "容器 ${CONTAINER_NAME} 已退出" "查看日志: docker logs --tail 50 ${CONTAINER_NAME}(常见: 检查点缺失/util 过高/kernel 缓存不可写)"
  fi
  if [[ ${WAITED} -ge ${WAIT_TIMEOUT} ]]; then
    die "健康等待超时(${WAIT_TIMEOUT}s)" "docker logs ${CONTAINER_NAME} | tail -50;若为 util>0.68 的硬冻结前兆请重启整机并调低 UTIL"
  fi
  sleep 10; WAITED=$((WAITED + 10))
  if (( WAITED % 60 == 0 )); then
    log "仍在等待...(${WAITED}s / ${WAIT_TIMEOUT}s)"
  fi
done

log "服务就绪。OpenAI 兼容端点: http://127.0.0.1:${PORT}/v1"
log "模型名: ${RADIXARK_SERVED_MODEL_NAME:-Qwen4-35B-A3B}"
log "完整冒烟: scripts/06-healthcheck.sh --url http://127.0.0.1:${PORT} --timeout 120"