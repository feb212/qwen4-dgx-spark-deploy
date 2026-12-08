#!/usr/bin/env bash
# =============================================================================
# 01-install-llama-cpp.sh — 在 DGX Spark (GB10, linux/arm64) 上从源码构建
# llama.cpp CUDA 后端。幂等：重复执行会跳过未变更的构建。
#
# 用法:  scripts/01-install-llama-cpp.sh [--dir DIR] [--ref REF] [--arch N]
#                                        [--jobs N] [--rebuild] [--help]
# 依赖: git, cmake, ninja(推荐), gcc/g++, nvcc(需支持 GB10 的 CUDA 版本,
#       版本依据见 docs/UNVERIFIED.md)
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${REPO_ROOT}/.env" ]]; then
  set -a; # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"; set +a
fi

LLAMA_DIR="${QWEN_LLAMA_DIR:-${HOME}/llama.cpp}"
LLAMA_REF="${QWEN_LLAMA_REF:-master}"
# 官方 dgx-spark-playbooks 用 121a-real; llama.cpp CMake 会把 12x 自动重写为 12xa,
# 所以 121 与 121a-real 最终 SASS 相同, 仅编译速度不同。构建报错时官方排障建议退回 121。
# 三种形态(nvcc 文档原文规则): sm_121(基线, 拿不到 arch-specific 指令) / sm_121a(仅该 CC,
# 可用 arch-specific 指令, FP4 类 kernel 推断需要它) / sm_121f(家族内前向兼容:
# "PTX for .target sm_XYf can be compiled to sm_XZ, sm_XZf, sm_XZa where Z >= Y" 且同家族;
# "sm_XYa can only be compiled to sm_XYa")。详见 docs/UNVERIFIED.md A 节。
CUDA_ARCH="${QWEN_CUDA_ARCH:-121a-real}"
JOBS="${QWEN_BUILD_JOBS:-$(nproc)}"
LLAMA_REPO_URL="${QWEN_LLAMA_REPO_URL:-https://github.com/ggml-org/llama.cpp}"
REBUILD=0

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die() { printf 'ERROR: %s\n' "$1" >&2; if [[ $# -gt 1 ]]; then printf 'HINT : %s\n' "$2" >&2; fi; exit 1; }

usage() {
  cat <<'EOF'
从源码构建 llama.cpp（CUDA 后端，面向 NVIDIA DGX Spark / GB10）。

选项:
  --dir DIR       源码/构建目录            (默认 $QWEN_LLAMA_DIR)
  --ref REF       git 分支/tag/commit      (默认 $QWEN_LLAMA_REF)
                  注意: Qwen4 支持自 upstream PR #33626 起，需较新的 master 或其后 tag
  --arch N        CMAKE_CUDA_ARCHITECTURES (默认 $QWEN_CUDA_ARCH; GB10=sm_121,
                  官方 playbook 用 121a-real, 构建报错可退回 121)
  --jobs N        并行编译数               (默认 nproc)
  --rebuild       强制重新配置并编译
  -h|--help       显示本帮助

环境变量(可写入仓库根目录 .env):
  QWEN_LLAMA_DIR QWEN_LLAMA_REF QWEN_CUDA_ARCH QWEN_BUILD_JOBS QWEN_LLAMA_REPO_URL
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dir)     LLAMA_DIR="$2"; shift 2 ;;
    --ref)     LLAMA_REF="$2"; shift 2 ;;
    --arch)    CUDA_ARCH="$2"; shift 2 ;;
    --jobs)    JOBS="$2"; shift 2 ;;
    --rebuild) REBUILD=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "未知参数: $1" "运行 $0 --help 查看用法" ;;
  esac
done

# ---------- 前置检查 ----------
for bin in git cmake; do
  command -v "$bin" >/dev/null 2>&1 \
    || die "缺少 $bin" "DGX OS 上: sudo apt-get update && sudo apt-get install -y build-essential cmake git"
done
command -v nvcc >/dev/null 2>&1 \
  || die "未找到 nvcc，无法构建 CUDA 后端" \
         "sm_121 自 CUDA 12.9 起支持(CUDA 12.9.0 Release Notes)；DGX OS 7.6.0 自带 CUDA 13.0.3；也可用 NGC 容器内工具链"

# sm_121 需要 CUDA >= 12.9; 低于此版本给出可操作警告(不阻断, 部分定制版可能可用)
NVCC_VER="$(nvcc --version | grep -oE 'release [0-9.]+' | head -1 | awk '{print $2}')"
if [[ -n "${NVCC_VER:-}" ]]; then
  NVCC_MAJOR="${NVCC_VER%%.*}"
  NVCC_REST="${NVCC_VER#*.}"; NVCC_MINOR="${NVCC_REST%%.*}"
  if [[ "${NVCC_MAJOR}" == "12" && "${NVCC_MINOR}" =~ ^[0-8]$ ]]; then
    log "警告: nvcc ${NVCC_VER} 低于 12.9, 官方 release notes 显示 sm_121 自 12.9 才支持, 构建很可能失败"
  fi
fi

CUDA_MAJOR="$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\)\..*/\1/p' | head -1 || true)"
if [[ -z "${CUDA_MAJOR}" ]]; then
  die "无法解析 nvcc 版本" "确认 CUDA Toolkit 安装完整（nvcc --version 能正常输出）"
fi
log "nvcc 主版本: ${CUDA_MAJOR}"

BUILD_DIR="${LLAMA_DIR}/build"
BIN_DIR="${BUILD_DIR}/bin"
STAMP="${BUILD_DIR}/.qwen4-build-stamp"
TARGETS=(llama-cli llama-mtmd-cli llama-server llama-gguf-split)

# ---------- 获取源码(幂等) ----------
mkdir -p "${LLAMA_DIR}"
if [[ -d "${LLAMA_DIR}/.git" ]]; then
  log "更新已有仓库 ${LLAMA_DIR} -> ${LLAMA_REF}"
  git -C "${LLAMA_DIR}" fetch --all --tags --prune
  git -C "${LLAMA_DIR}" checkout --force "${LLAMA_REF}" \
    || die "checkout ${LLAMA_REF} 失败" "确认 ref 存在: git -C ${LLAMA_DIR} tag | tail"
  if [[ "${LLAMA_REF}" == "master" || "${LLAMA_REF}" == "main" ]]; then
    git -C "${LLAMA_DIR}" reset --hard "origin/${LLAMA_REF}"
  fi
else
  log "克隆 ${LLAMA_REPO_URL} -> ${LLAMA_DIR}"
  git clone "${LLAMA_REPO_URL}" "${LLAMA_DIR}"
  git -C "${LLAMA_DIR}" checkout --force "${LLAMA_REF}"
fi
HEAD_SHA="$(git -C "${LLAMA_DIR}" rev-parse HEAD)"
log "当前 commit: ${HEAD_SHA}"

# ---------- 幂等判断 ----------
all_bins_exist=1
for t in "${TARGETS[@]}"; do
  [[ -x "${BIN_DIR}/${t}" ]] || all_bins_exist=0
done
if [[ ${REBUILD} -eq 0 && ${all_bins_exist} -eq 1 && -f "${STAMP}" \
      && "$(cat "${STAMP}")" == "${HEAD_SHA}:${CUDA_ARCH}" ]]; then
  log "构建已是最新 (commit=${HEAD_SHA:0:12}, arch=${CUDA_ARCH})，跳过。如需重编请加 --rebuild"
  exit 0
fi

# ---------- 配置 & 编译 ----------
GEN=()
if command -v ninja >/dev/null 2>&1; then GEN=(-G Ninja); fi
log "配置 CMake (CUDA arch=${CUDA_ARCH})"
cmake -S "${LLAMA_DIR}" -B "${BUILD_DIR}" "${GEN[@]}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF \
  -DGGML_NATIVE=ON \
  -DGGML_CUDA=ON \
  -DGGML_CURL=ON \
  -DGGML_RPC=ON \
  -DGGML_CUDA_GRAPHS=ON \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}"

log "编译目标: ${TARGETS[*]} (-j ${JOBS})，GB10 20 核上通常需要 10~30 分钟"
cmake --build "${BUILD_DIR}" --config Release -j "${JOBS}" --target "${TARGETS[@]}"

printf '%s:%s' "${HEAD_SHA}" "${CUDA_ARCH}" > "${STAMP}"

# ---------- 结果校验 ----------
missing=()
for t in "${TARGETS[@]}"; do
  [[ -x "${BIN_DIR}/${t}" ]] || missing+=("${t}")
done
if [[ ${#missing[@]} -gt 0 ]]; then
  die "以下产物缺失: ${missing[*]}" \
      "若 nvcc 报 unsupported architecture '${CUDA_ARCH}'，说明 CUDA Toolkit 过旧不支持 GB10，升级后加 --rebuild 重试"
fi

log "构建完成:"
for t in "${TARGETS[@]}"; do log "  ${BIN_DIR}/${t}"; done
log "提示: 请确认 ${LLAMA_REF} 已包含 ggml-org/llama.cpp#33626（Qwen4 支持）或更新提交"
log "下一步: scripts/02-download-model.sh --quant UD-Q8_K_XL"
