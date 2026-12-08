#!/usr/bin/env bash
# =============================================================================
# 03-serve-llamacpp.sh — 启动 llama.cpp OpenAI 兼容服务 (llama-server)
# 默认: UD-Q8_K_XL + engram mmap 卸载 + MTP 投机解码(n-max=2) + 官方采样参数
#
# 用法:
#   scripts/03-serve-llamacpp.sh                      # Q8, thinking, :8080
#   scripts/03-serve-llamacpp.sh --no-thinking --ctx 131072 --port 8080
#   scripts/03-serve-llamacpp.sh --quant UD-Q6_K_XL --engram resident
#   scripts/03-serve-llamacpp.sh --moe-cache-mib 4096 --dry-run
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${REPO_ROOT}/.env" ]]; then
  set -a; # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"; set +a
fi

MODELS_DIR="${QWEN_MODELS_DIR:-${HOME}/models/qwen4}"
ENGRAM_DIR="${QWEN_ENGRAM_DIR:-${MODELS_DIR}/engram}"
LLAMA_DIR="${QWEN_LLAMA_DIR:-${HOME}/llama.cpp}"
LLAMA_SERVER="${QWEN_LLAMA_SERVER:-${LLAMA_DIR}/build/bin/llama-server}"
QUANT="${QWEN_QUANT:-UD-Q8_K_XL}"
HOST="${QWEN_HOST:-0.0.0.0}"
PORT="${QWEN_PORT:-8080}"
CTX="${QWEN_CTX:-262144}"
THINKING="${QWEN_THINKING:-thinking}"
ENGRAM_MODE="${QWEN_ENGRAM_MODE:-ssd}"
MTP="${QWEN_MTP:-2}"
MOE_CACHE_MIB="${QWEN_MOE_CACHE_MIB:-0}"
NGL="${QWEN_NGL:-99}"
EXTRA="${QWEN_EXTRA_ARGS:-}"
MODEL_FILE="${MODEL_FILE:-}"
DRY_RUN=0
LOG_FILE="${QWEN_LOG_FILE:-}"

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die() { printf 'ERROR: %s\n' "$1" >&2; if [[ $# -gt 1 ]]; then printf 'HINT : %s\n' "$2" >&2; fi; exit 1; }

usage() {
  cat <<'EOF'
启动 llama-server（OpenAI 兼容 API）。前台运行，适合 systemd 直接调用。

选项:
  --quant NAME         GGUF 量化目录名        (默认 $QWEN_QUANT)
  --model FILE         直接指定 gguf 文件路径(覆盖 --quant 自动查找)
  --ctx N              上下文长度             (默认 $QWEN_CTX; 原生上限 1048576)
  --port N             端口                   (默认 $QWEN_PORT)
  --host ADDR          监听地址               (默认 $QWEN_HOST)
  --thinking           thinking 采样: temp=1.0 top_p=0.95 top_k=20 min_p=0 presence=0
  --no-thinking        non-thinking 采样: temp=0.7 top_p=0.8 top_k=20 min_p=0 presence=1.5
                       (两组均为 Qwen4 官方推荐值)
  --engram MODE        ssd=mmap+lazy+CPU 卸载(官方推荐,省 30%+ 内存) | resident=常驻
  --mtp N              MTP 投机解码 draft 数, 0=关闭 (官方推荐 2)
  --moe-cache-mib N    MoE 专家缓存 MiB, 0=关闭 (显存吃紧时解码约可 2x, 见文档)
  --ngl N              卸载到 GPU 的层数      (默认 99=全放)
  --log FILE           将服务器日志同时写入文件
  --dry-run            只打印最终命令,不启动
  -h|--help            显示本帮助

环境变量: 见仓库根 .env.example (QWEN_* 系列)
提示: 输出上限建议按请求传 max_tokens(final<=131072, reasoning<=262144, 官方建议)。
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quant)         QUANT="$2"; shift 2 ;;
    --quant=*)       QUANT="${1#*=}"; shift ;;
    --model)         MODEL_FILE="$2"; shift 2 ;;
    --ctx)           CTX="$2"; shift 2 ;;
    --port)          PORT="$2"; shift 2 ;;
    --host)          HOST="$2"; shift 2 ;;
    --thinking)      THINKING=thinking; shift ;;
    --no-thinking)   THINKING=no-thinking; shift ;;
    --engram)        ENGRAM_MODE="$2"; shift 2 ;;
    --mtp)           MTP="$2"; shift 2 ;;
    --moe-cache-mib) MOE_CACHE_MIB="$2"; shift 2 ;;
    --ngl)           NGL="$2"; shift 2 ;;
    --log)           LOG_FILE="$2"; shift 2 ;;
    --dry-run)       DRY_RUN=1; shift ;;
    -h|--help)       usage; exit 0 ;;
    *) die "未知参数: $1" "运行 $0 --help 查看用法" ;;
  esac
done

[[ -x "${LLAMA_SERVER}" ]] \
  || die "找不到可执行文件 ${LLAMA_SERVER}" "先运行 scripts/01-install-llama-cpp.sh，或用 QWEN_LLAMA_SERVER 指定路径"

# ---------- 定位 GGUF ----------
if [[ -z "${MODEL_FILE}" ]]; then
  QDIR="${MODELS_DIR}/gguf/${QUANT}"
  [[ -d "${QDIR}" ]] || die "模型目录不存在: ${QDIR}" "先运行: scripts/02-download-model.sh --quant ${QUANT}"
  # 排除 mmproj；多分片时取排序后第一片
  MODEL_FILE="$(find "${QDIR}" -maxdepth 1 -name '*.gguf' ! -name 'mmproj*' | sort | head -1)"
  [[ -n "${MODEL_FILE}" ]] || die "${QDIR} 下没有 gguf 文件" "检查 02-download-model.sh 是否成功; 或 --model 指定完整路径"
fi
[[ -f "${MODEL_FILE}" ]] || die "模型文件不存在: ${MODEL_FILE}"

MMPROJ="${MMPROJ:-}"
if [[ -z "${MMPROJ}" && "${QWEN_VISION:-0}" == "1" ]]; then
  cand="$(dirname "${MODEL_FILE}")/mmproj-BF16.gguf"
  [[ -f "${cand}" ]] && MMPROJ="${cand}"
fi

# ---------- 组装参数 ----------
CMD=("${LLAMA_SERVER}"
  --model "${MODEL_FILE}"
  --host "${HOST}" --port "${PORT}"
  --ctx-size "${CTX}"
  --n-gpu-layers "${NGL}"
)

# 采样参数: Qwen4 官方推荐两组(见 README「采样与思考」)
if [[ "${THINKING}" == "no-thinking" ]]; then
  CMD+=(--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0 --presence-penalty 1.5 --repeat-penalty 1.0
        --chat-template-kwargs '{"enable_thinking": false}')
elif [[ "${THINKING}" == "thinking" ]]; then
  CMD+=(--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0)
else
  die "非法 --thinking 值: ${THINKING}" "取值 thinking | no-thinking"
fi
# 小量化(UD-IQ1_S/IQ1_M/IQ2_XXS)官方建议 min_p=0.01 + presence_penalty=1.5 抑制复读
if [[ "${QUANT}" =~ UD-IQ1|UD-IQ2 ]]; then
  CMD+=(--min-p 0.01 --presence-penalty 1.5)
  log "检测到小量化 ${QUANT}: 已按官方建议追加 min_p=0.01 presence_penalty=1.5"
fi

# engram: 官方推荐卸载到 SSD(mmap + lazy + per_layer_token_embd 放 CPU, 省 30%+ 内存)
case "${ENGRAM_MODE}" in
  ssd)      CMD+=(--load-mode mmap --lazy-mode on --override-tensor "per_layer_token_embd=CPU") ;;
  resident) log "engram 常驻模式(仅 128GB 版建议; 64GB 版勿用)" ;;
  *) die "非法 --engram 值: ${ENGRAM_MODE}" "取值 ssd | resident" ;;
esac

# MTP 投机解码(unsloth 文档推荐 n-max 2; NVIDIA 官方 llama.cpp playbook 示例用默认 3;
# 两者均为公开来源, 收益差异见 README §5.2。确切接线需真机确认,见 docs/UNVERIFIED.md)
if [[ "${MTP}" != "0" ]]; then
  CMD+=(--spec-type draft-mtp --spec-draft-n-max "${MTP}")
  DRAFT="$(find "${MODELS_DIR}/MTP" -maxdepth 1 -name '*.gguf' 2>/dev/null | sort | head -1 || true)"
  if [[ -n "${DRAFT}" ]]; then CMD+=(--model-draft "${DRAFT}"); fi
fi

# MoE 专家缓存
if [[ "${MOE_CACHE_MIB}" != "0" ]]; then
  CMD+=(--moe-cache-mib "${MOE_CACHE_MIB}")
fi

[[ -n "${MMPROJ}" ]] && CMD+=(--mmproj "${MMPROJ}")

# shellcheck disable=SC2206
if [[ -n "${EXTRA}" ]]; then CMD+=(${EXTRA}); fi

log "模型: ${MODEL_FILE}"
log "量化=${QUANT} thinking=${THINKING} ctx=${CTX} engram=${ENGRAM_MODE} mtp=${MTP} moe_cache=${MOE_CACHE_MIB}"
log "命令: ${CMD[*]}"
if [[ ${DRY_RUN} -eq 1 ]]; then exit 0; fi

# ---------- 启动并打印实际载入内存 ----------
if [[ -n "${LOG_FILE}" ]]; then
  mkdir -p "$(dirname "${LOG_FILE}")"
  "${CMD[@]}" 2>&1 | tee -a "${LOG_FILE}" &
  SERVER_PID=${PIPESTATUS[0]}
else
  "${CMD[@]}" &
  SERVER_PID=$!
fi

cleanup() { kill "${SERVER_PID}" 2>/dev/null || true; wait "${SERVER_PID}" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

# 等待 /health 就绪(统一内存 + 大模型,首启给足 600s)
log "等待服务就绪 (http://${HOST}:${PORT}/health, 最长 600s)..."
ready=0
for _ in $(seq 1 600); do
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then ready=1; break; fi
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    die "llama-server 启动即退出" "查看上方日志; 常见原因见 docs/TROUBLESHOOTING.md(OOM / CUDA arch / Qwen4 支持缺失)"
  fi
  sleep 1
done
if [[ ${ready} -eq 0 ]]; then
  die "等待 /health 超时" "检查显存/内存占用与模型完整性; 见 docs/TROUBLESHOOTING.md"
fi

# 实际载入内存: 进程 RSS + GPU 占用
if [[ -r "/proc/${SERVER_PID}/status" ]]; then
  RSS_KB="$(awk '/^VmRSS:/{print $2}' "/proc/${SERVER_PID}/status" || echo '?')"
  log "llama-server 进程 RSS: ${RSS_KB} KiB"
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader \
    | sed 's/^/[mem] GPU: /' >&2 || true
fi
log "服务就绪: OpenAI 兼容端点 http://${HOST}:${PORT}/v1  (健康检查: scripts/06-healthcheck.sh)"

wait "${SERVER_PID}"