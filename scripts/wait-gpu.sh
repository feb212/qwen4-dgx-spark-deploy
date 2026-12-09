#!/usr/bin/env bash
# =============================================================================
# wait-gpu.sh — 等待 NVIDIA GPU 在宿主机可见(供 systemd 单元 ExecStartPre 使用)
#
# 背景: DGX Spark 冷启动时 nvidia-persistenced / nvidia 驱动模块可能晚于
# 其他服务就绪。容器若在 GPU 可见前启动,会直接报 "could not choose GPU"。
# 超时(默认 300s)后退出非零,由 systemd Restart=on-failure 重试。
#
# 用法: scripts/wait-gpu.sh [超时秒数]
# =============================================================================
set -euo pipefail

TIMEOUT="${1:-300}"
INTERVAL=5
WAITED=0

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }

if ! command -v nvidia-smi >/dev/null 2>&1; then
  log "nvidia-smi 不存在;请确认已安装 NVIDIA 驱动(dgx 自带)"
  exit 1
fi

while true; do
  if nvidia-smi --query-gpu=name --format=csv,noheader >/dev/null 2>&1; then
    log "GPU 可见: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
    exit 0
  fi
  if [[ ${WAITED} -ge ${TIMEOUT} ]]; then
    log "超时(${TIMEOUT}s): GPU 仍不可见"
    exit 1
  fi
  sleep "${INTERVAL}"; WAITED=$((WAITED + INTERVAL))
  if (( WAITED % 30 == 0 )); then
    log "等待 GPU...(${WAITED}s / ${TIMEOUT}s)"
  fi
done