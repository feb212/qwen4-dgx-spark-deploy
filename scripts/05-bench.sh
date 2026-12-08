#!/usr/bin/env bash
# =============================================================================
# 05-bench.sh — 冒烟测试 + 吞吐测量 (tok/s, TTFT)，输出一行 CSV 便于回归
# 对比 MTP 开/关: 分别用 03-serve --mtp 2 / --mtp 0 起服务,各跑一次本脚本,
# 用 --label 区分,CSV 会并排对比。
#
# 用法:
#   scripts/05-bench.sh --label mtp-on
#   scripts/05-bench.sh --url http://127.0.0.1:8080 --runs 3 --max-tokens 512
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${REPO_ROOT}/.env" ]]; then
  set -a; # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"; set +a
fi

URL="${QWEN_BENCH_URL:-http://127.0.0.1:${QWEN_PORT:-8080}}"
MODEL="${QWEN_BENCH_MODEL:-}"
RUNS=3
MAX_TOKENS=256
WARMUP=1
LABEL="run"
CSV_FILE="${QWEN_BENCH_CSV:-bench-results.csv}"
PROMPT="${QWEN_BENCH_PROMPT:-请用中文写一段 300 字左右的说明文字，介绍 NVIDIA DGX Spark 的定位与典型用途。}"

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die() { printf 'ERROR: %s\n' "$1" >&2; if [[ $# -gt 1 ]]; then printf 'HINT : %s\n' "$2" >&2; fi; exit 1; }

usage() {
  cat <<'EOF'
对 OpenAI 兼容服务做冒烟测试并测量解码吞吐与 TTFT。

选项:
  --url URL          服务地址(默认 $QWEN_BENCH_URL 或 http://127.0.0.1:8080)
  --model NAME       模型名(默认取 /v1/models 第一个)
  --runs N           正式测量次数(默认 3, 之前自动 warmup 1 次)
  --max-tokens N     每次生成长度(默认 256)
  --label STR        标签(mtp-on/mtp-off/UD-Q8_K_XL 等),写入 CSV
  --csv FILE         CSV 输出路径(默认 $QWEN_BENCH_CSV 或 bench-results.csv,追加)
  --prompt TEXT      覆盖提示词
  -h|--help          帮助

输出: 人类可读结果 + 追加一行 CSV:
  date,label,url,model,runs,max_tokens,avg_tok_s,avg_ttft_ms
依赖: curl, python3 (DGX OS 自带)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --url)        URL="$2"; shift 2 ;;
    --model)      MODEL="$2"; shift 2 ;;
    --runs)       RUNS="$2"; shift 2 ;;
    --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
    --label)      LABEL="$2"; shift 2 ;;
    --csv)        CSV_FILE="$2"; shift 2 ;;
    --prompt)     PROMPT="$2"; shift 2 ;;
    -h|--help)    usage; exit 0 ;;
    *) die "未知参数: $1" "运行 $0 --help 查看用法" ;;
  esac
done

command -v curl >/dev/null 2>&1 || die "缺少 curl"
command -v python3 >/dev/null 2>&1 || die "缺少 python3" "DGX OS: sudo apt-get install -y python3"

# ---------- 冒烟: /v1/models ----------
log "冒烟测试: ${URL}/v1/models"
MODELS_JSON="$(curl -fsS --max-time 30 "${URL}/v1/models")" \
  || die "无法访问 ${URL}/v1/models" "服务是否在跑? 试 scripts/06-healthcheck.sh; 端口/防火墙见 TROUBLESHOOTING.md"
if [[ -z "${MODEL}" ]]; then
  MODEL="$(printf '%s' "${MODELS_JSON}" | python3 -c 'import sys,json;print(json.load(sys.stdin)["data"][0]["id"])')" \
    || die "解析 /v1/models 失败: ${MODELS_JSON}"
fi
log "使用模型: ${MODEL}"

# ---------- 测量 ----------
measure_once() {
  URL="$URL" MODEL="$MODEL" MAX_TOKENS="$MAX_TOKENS" PROMPT="$PROMPT" python3 - <<'PY'
import json, os, sys, time, urllib.request
url = os.environ["URL"].rstrip("/") + "/v1/chat/completions"
body = {
    "model": os.environ["MODEL"],
    "messages": [{"role": "user", "content": os.environ["PROMPT"]}],
    "max_tokens": int(os.environ["MAX_TOKENS"]),
    "stream": True,
    "stream_options": {"include_usage": True},
}
req = urllib.request.Request(url, data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.perf_counter(); ttft = None; tokens = 0; content_len = 0
with urllib.request.urlopen(req, timeout=600) as r:
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if obj.get("usage"):
            tokens = obj["usage"].get("completion_tokens", tokens)
        for ch in obj.get("choices", []):
            delta = (ch.get("delta") or {}).get("content") or ""
            if delta:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                content_len += len(delta)
total = time.perf_counter() - t0
if tokens == 0:
    tokens = max(1, int(content_len / 2))  # usage 缺失时按 CJK ~2 字符/token 粗估
    print("# WARN: server 未返回 usage, tok/s 为估算值", file=sys.stderr)
if content_len == 0:
    print("SMOKE FAIL: 返回内容为空", file=sys.stderr); sys.exit(3)
print(f"{tokens}\t{total:.3f}\t{(ttft or total)*1000:.1f}")
PY
}

log "warmup x${WARMUP} ..."
for _ in $(seq 1 "${WARMUP}"); do measure_once >/dev/null || die "warmup 失败: 服务无内容返回" "先跑 scripts/06-healthcheck.sh 定位"; done

tps_list=(); ttft_list=()
log "测量 x${RUNS} (max_tokens=${MAX_TOKENS}) ..."
for i in $(seq 1 "${RUNS}"); do
  IFS=$'\t' read -r tokens total ttft_ms < <(measure_once) \
    || die "第 ${i} 轮测量失败"
  tps="$(python3 -c "print(round(${tokens}/${total},1))")"
  tps_list+=("${tps}"); ttft_list+=("${ttft_ms}")
  log "  run ${i}: tokens=${tokens} wall=${total}s tok/s=${tps} ttft=${ttft_ms}ms"
done

AVG_TPS="$(printf '%s\n' "${tps_list[@]}" | python3 -c 'import sys;v=[float(x) for x in sys.stdin];print(round(sum(v)/len(v),1))')"
AVG_TTFT="$(printf '%s\n' "${ttft_list[@]}" | python3 -c 'import sys;v=[float(x) for x in sys.stdin];print(round(sum(v)/len(v),1))')"
log "平均: ${AVG_TPS} tok/s | TTFT ${AVG_TTFT} ms"

CSV_DIR="$(dirname "${CSV_FILE}")"; mkdir -p "${CSV_DIR}"
if [[ ! -f "${CSV_FILE}" ]]; then
  echo "date,label,url,model,runs,max_tokens,avg_tok_s,avg_ttft_ms" > "${CSV_FILE}"
fi
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ),${LABEL},${URL},${MODEL},${RUNS},${MAX_TOKENS},${AVG_TPS},${AVG_TTFT}" >> "${CSV_FILE}"
log "已追加 CSV 一行 -> ${CSV_FILE}"
log "回归对比示例: column -s, -t < ${CSV_FILE}"