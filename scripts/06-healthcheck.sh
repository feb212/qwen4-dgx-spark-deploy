#!/usr/bin/env bash
# =============================================================================
# 06-healthcheck.sh — 探活: /v1/models + 一次最小 chat completion
# 退出码: 0=健康 1=服务不可达 2=models 异常 3=补全异常
#
# 用法:
#   scripts/06-healthcheck.sh
#   scripts/06-healthcheck.sh --url http://127.0.0.1:8000 --retries 5
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${REPO_ROOT}/.env" ]]; then
  set -a; # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"; set +a
fi

URL="${QWEN_HEALTH_URL:-http://127.0.0.1:${QWEN_PORT:-8080}}"
TIMEOUT="${QWEN_HEALTH_TIMEOUT:-30}"
RETRIES=1
MODEL="${QWEN_BENCH_MODEL:-}"

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die() { local code=1; if [[ "$1" =~ ^[0-9]+$ ]]; then code="$1"; shift; fi; printf 'UNHEALTHY: %s\n' "$1" >&2; if [[ $# -gt 1 ]]; then printf 'HINT   : %s\n' "$2" >&2; fi; exit "${code}"; }

usage() {
  cat <<'EOF'
健康检查: 1) GET /v1/models 返回 200 且含 data 数组
          2) POST /v1/chat/completions 最小请求(max_tokens=8)返回非空内容

选项:
  --url URL        服务地址(默认 $QWEN_HEALTH_URL 或 http://127.0.0.1:8080)
  --model NAME     指定模型 id(默认取 /v1/models 第一个)
  --timeout N      单次请求超时秒(默认 30; 大模型首 token 可能很慢,建议放宽)
  --retries N      失败重试次数,间隔 3s(默认 1)
  -h|--help        帮助
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --url)     URL="$2"; shift 2 ;;
    --model)   MODEL="$2"; shift 2 ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    --retries) RETRIES="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) die 1 "未知参数: $1" "运行 $0 --help 查看用法" ;;
  esac
done

command -v curl >/dev/null 2>&1 || die 1 "缺少 curl" "sudo apt-get install -y curl"

URL="${URL%/}"
attempt=0
while :; do
  attempt=$((attempt + 1))
  log "尝试 ${attempt}/${RETRIES}: ${URL}"

  # 1) /v1/models
  MODELS_JSON="$(curl -fsS --max-time "${TIMEOUT}" "${URL}/v1/models" 2>/dev/null || true)"
  if [[ -z "${MODELS_JSON}" ]]; then
    die 1 "GET ${URL}/v1/models 失败" "确认服务在跑(systemctl status qwen4-llamacpp 或 docker compose ps);端口见 .env"
  fi
  if ! grep -q '"data"' <<< "${MODELS_JSON}"; then
    die 2 "/v1/models 返回异常 JSON" "响应前 200 字符: ${MODELS_JSON:0:200}"
  fi
  if [[ -z "${MODEL}" ]]; then
    MODEL="$(printf '%s' "${MODELS_JSON}" | sed -n 's/.*"id"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -1)"
  fi
  [[ -n "${MODEL}" ]] || die 2 "无法从 /v1/models 提取模型 id" "${MODELS_JSON:0:200}"
  log "模型: ${MODEL}"

  # 2) 最小 chat completion
  REQ="$(printf '{"model":"%s","messages":[{"role":"user","content":"ping"}],"max_tokens":8,"stream":false}' "${MODEL}")"
  RESP="$(curl -fsS --max-time "${TIMEOUT}" -H 'Content-Type: application/json' -d "${REQ}" "${URL}/v1/chat/completions" 2>/dev/null || true)"
  if [[ -z "${RESP}" ]]; then
    die 3 "chat completion 请求失败/超时" "首 token 可能很慢: 加大 --timeout;或看服务日志是否 OOM"
  fi
  if ! grep -Eq '"content"[[:space:]]*:[[:space:]]*"[^"]' <<< "${RESP}"; then
    die 3 "chat completion 未返回内容" "响应前 300 字符: ${RESP:0:300};采样参数/复读问题见 docs/TROUBLESHOOTING.md"
  fi
  log "OK: /v1/models 与 chat completion 均正常"
  exit 0
done