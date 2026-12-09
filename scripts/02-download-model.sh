#!/usr/bin/env bash
# =============================================================================
# 02-download-model.sh — 下载 Qwen4-35B-A3B 权重（GGUF / FP8 / mmproj / engram）
# 幂等：huggingface_hub 自带断点续传与 etag 校验；重复执行只补缺失文件。
#
# 用法:
#   scripts/02-download-model.sh --quant UD-Q8_K_XL        # GGUF 单目录
#   scripts/02-download-model.sh --quant UD-Q8_K_XL --vision --engram-on-ssd
#   scripts/02-download-model.sh --fp8                      # vLLM 用 FP8 safetensors
#   scripts/02-download-model.sh --radixark                 # vLLM 用 RadixArk NVFP4(社区配方,真机已验证)
#   scripts/02-download-model.sh --quant UD-Q4_K_XL --mirror # 走 hf-mirror.com
#   scripts/02-download-model.sh --quant UD-Q4_K_XL --modelscope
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
GGUF_REPO="${QWEN_GGUF_REPO:-unsloth/Qwen4-35B-A3B-GGUF}"
FP8_REPO="${QWEN_FP8_REPO:-Qwen/Qwen4-35B-A3B-FP8}"
# RadixArk NVFP4 路线(社区配方; revision 与参考仓库 prestonlogan/Qwen4-35B-Single-DGX-Spark pin 一致)
RADIXARK_REPO="${RADIXARK_MODEL_ID:-RadixArk/Qwen4-35B-A3B-NVFP4}"
RADIXARK_REV="${RADIXARK_MODEL_REVISION:-7d83fac3c8f038eebf69d6373e332853fb5001a7}"
RADIXARK_DFLASH_REPO="${RADIXARK_DFLASH_ID:-RadixArk/Qwen4-35B-A3B-Dflash2}"
RADIXARK_DFLASH_REV="${RADIXARK_DFLASH_REVISION:-cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7}"
QUANT="${QWEN_QUANT:-UD-Q8_K_XL}"
DO_QUANT=0
DO_FP8=0
DO_RADIXARK=0
DO_VISION="${QWEN_VISION:-0}"
DO_ENGRAM=0
MIRROR="${USE_MIRROR:-0}"
MODELSCOPE="${USE_MODELSCOPE:-0}"

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die() { printf 'ERROR: %s\n' "$1" >&2; if [[ $# -gt 1 ]]; then printf 'HINT : %s\n' "$2" >&2; fi; exit 1; }

usage() {
  cat <<'EOF'
下载 Qwen4-35B-A3B 权重。至少指定 --quant 或 --fp8 之一。

选项:
  --quant NAME      下载 GGUF 指定量化目录 (${GGUF_REPO} 下,如 UD-Q8_K_XL/Q8_0/BF16)
  --fp8             下载官方 FP8 safetensors (${QWEN_FP8_REPO}, vLLM 路线)
  --radixark        下载 RadixArk NVFP4 检查点(~44GB)+ DFlash2 drafter(~0.8GB)
                    (社区配方, scripts/07 真机已验证路线; revision 已 pin)
                    ⚠️ 勿再下载 Qwen/Qwen4-35B-A3B BF16 全量仓库(113.7GB)——
                    NVFP4 检查点已内置 tokenizer(真机部署实录坑 #8)
  --vision          附带下载 mmproj 视觉投影器(mmproj-BF16.gguf, 约 0.9GB, 图生文用)
  --engram-on-ssd   额外下载 engram/ 与 MTP/ 目录到 $QWEN_ENGRAM_DIR
                    (engram 走 mmap 时需要; 128GB 版可常驻也可卸载, 建议统一落 NVMe)
  --mirror          使用 https://hf-mirror.com 镜像(中国网络环境)
  --modelscope      使用 ModelScope CLI 下载(是否已同步该模型未核实,见 docs/UNVERIFIED.md)
  --dir DIR         模型根目录(默认 $QWEN_MODELS_DIR)
  -h|--help         显示本帮助

示例:
  scripts/02-download-model.sh --quant UD-Q8_K_XL --vision --engram-on-ssd
  scripts/02-download-model.sh --fp8 --mirror

依赖: pip install -U 'huggingface_hub[cli]'  (提供 `hf` 命令; 旧版为 huggingface-cli)
      --modelscope 需要: pip install -U modelscope
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quant)         DO_QUANT=1; QUANT="$2"; shift 2 ;;
    --quant=*)       DO_QUANT=1; QUANT="${1#*=}"; shift ;;
    --fp8)           DO_FP8=1; shift ;;
    --radixark)      DO_RADIXARK=1; shift ;;
    --vision)        DO_VISION=1; shift ;;
    --engram-on-ssd) DO_ENGRAM=1; shift ;;
    --mirror)        MIRROR=1; shift ;;
    --modelscope)    MODELSCOPE=1; shift ;;
    --dir)           MODELS_DIR="$2"; shift 2 ;;
    -h|--help)       usage; exit 0 ;;
    *) die "未知参数: $1" "运行 $0 --help 查看用法" ;;
  esac
done

if [[ ${DO_QUANT} -eq 0 && ${DO_FP8} -eq 0 && ${DO_RADIXARK} -eq 0 ]]; then
  die "未指定下载内容" "至少加 --quant UD-Q8_K_XL / --fp8 / --radixark；见 $0 --help"
fi

if [[ ${MIRROR} -eq 1 ]]; then
  export HF_ENDPOINT="https://hf-mirror.com"
  log "使用镜像 HF_ENDPOINT=${HF_ENDPOINT}"
fi
[[ -n "${HF_TOKEN:-}" ]] && export HF_TOKEN

mkdir -p "${MODELS_DIR}"

# ---------- ModelScope 路线(可选) ----------
if [[ ${MODELSCOPE} -eq 1 && ${DO_RADIXARK} -eq 1 ]]; then
  die "ModelScope 路线不支持 --radixark" "RadixArk 检查点必须按 revision pin 下载以保证可复现;请去掉 --modelscope,走默认 HF/hf-mirror 路线"
fi
if [[ ${MODELSCOPE} -eq 1 ]]; then
  command -v modelscope >/dev/null 2>&1 \
    || die "未安装 modelscope CLI" "pip install -U modelscope"
  warn_modelscope() {
    log "警告: ModelScope 上是否存在 ${1} 未核实(见 docs/UNVERIFIED.md)。失败时请改用默认 HF/hf-mirror 路线。"
  }
  if [[ ${DO_QUANT} -eq 1 ]]; then
    warn_modelscope "${GGUF_REPO}"
    modelscope download --model "${GGUF_REPO}" "${QUANT}/*" \
      --local_dir "${MODELS_DIR}/gguf/${QUANT}"
    [[ ${DO_VISION} -eq 1 ]] && modelscope download --model "${GGUF_REPO}" "mmproj-BF16.gguf" \
      --local_dir "${MODELS_DIR}/gguf/${QUANT}"
    if [[ ${DO_ENGRAM} -eq 1 ]]; then
      modelscope download --model "${GGUF_REPO}" "engram/*" --local_dir "${ENGRAM_DIR}"
      modelscope download --model "${GGUF_REPO}" "MTP/*" --local_dir "${MODELS_DIR}/MTP"
    fi
  fi
  if [[ ${DO_FP8} -eq 1 ]]; then
    warn_modelscope "${FP8_REPO}"
    modelscope download --model "${FP8_REPO}" --local_dir "${MODELS_DIR}/fp8"
  fi
  log "ModelScope 下载完成: ${MODELS_DIR}"
  exit 0
fi

# ---------- HuggingFace 路线(默认) ----------
if command -v hf >/dev/null 2>&1; then
  HF_CMD=(hf download)
elif command -v huggingface-cli >/dev/null 2>&1; then
  HF_CMD=(huggingface-cli download)
else
  die "未找到 hf / huggingface-cli 命令" \
      "pip install -U 'huggingface_hub[cli]'  （国内可加 -i https://pypi.tuna.tsinghua.edu.cn/simple）"
fi

hf_get() { # repo allow_patterns... -> local_dir 末位参数
  local repo="$1"; shift
  local out="$1"; shift
  log "hf download ${repo} -> ${out}"
  # --max-workers: 多文件并发; hf 默认支持断点续传(incomplete 缓存 + etag)
  "${HF_CMD[@]}" "${repo}" "$@" --local-dir "${out}"
}

verify_sha() { # 目录内若存在 SHA256SUMS 则校验
  local dir="$1"
  if [[ -f "${dir}/SHA256SUMS" ]]; then
    log "校验 SHA256SUMS: ${dir}"
    ( cd "${dir}" && sha256sum -c SHA256SUMS ) \
      || die "SHA256 校验失败: ${dir}" "删除损坏文件后重跑本脚本即可断点续传"
  else
    log "提示: ${dir} 无 SHA256SUMS，依赖 hf 的 etag 校验"
  fi
}

if [[ ${DO_QUANT} -eq 1 ]]; then
  QDIR="${MODELS_DIR}/gguf/${QUANT}"
  mkdir -p "${QDIR}"
  hf_get "${GGUF_REPO}" "${QDIR}" --include "${QUANT}/*.gguf" "${QUANT}/*.safetensors" "*.md"
  if [[ ${DO_VISION} -eq 1 ]]; then
    hf_get "${GGUF_REPO}" "${QDIR}" --include "mmproj-BF16.gguf"
    [[ -f "${QDIR}/mmproj-BF16.gguf" ]] || die "未找到 mmproj-BF16.gguf" "确认 ${GGUF_REPO} 仓库中该文件名(另有 F16/F32 版本)"
  fi
  if [[ ${DO_ENGRAM} -eq 1 ]]; then
    mkdir -p "${ENGRAM_DIR}" "${MODELS_DIR}/MTP"
    hf_get "${GGUF_REPO}" "${ENGRAM_DIR}" --include "engram/*"
    hf_get "${GGUF_REPO}" "${MODELS_DIR}/MTP" --include "MTP/*"
    verify_sha "${ENGRAM_DIR}" || true
  fi
  verify_sha "${QDIR}"
  log "GGUF 就绪: ${QDIR}"
  du -sh "${QDIR}" >&2 || true
fi

if [[ ${DO_FP8} -eq 1 ]]; then
  FDIR="${MODELS_DIR}/fp8"
  mkdir -p "${FDIR}"
  hf_get "${FP8_REPO}" "${FDIR}"
  verify_sha "${FDIR}"
  log "FP8 就绪: ${FDIR}"
  du -sh "${FDIR}" >&2 || true
fi

if [[ ${DO_RADIXARK} -eq 1 ]]; then
  RDIR="${MODELS_DIR}/radixark-nvfp4"
  mkdir -p "${RDIR}"
  # revision pin: 与参考仓库 prestonlogan/Qwen4-35B-Single-DGX-Spark 一致,保证可复现
  log "下载 ${RADIXARK_REPO} @ ${RADIXARK_REV} (~44GB, 11 分片; tokenizer 已内置)"
  "${HF_CMD[@]}" "${RADIXARK_REPO}" --revision "${RADIXARK_REV}" --local-dir "${RDIR}"
  # DFlash2 drafter 仅 --spec dflash/参考仓库配方需要; 本套件 07 脚本默认 off/mtp
  if [[ "${RADIXARK_WITH_DFLASH:-1}" = "1" ]]; then
    DDIR="${MODELS_DIR}/radixark-dflash2"
    mkdir -p "${DDIR}"
    log "下载 ${RADIXARK_DFLASH_REPO} @ ${RADIXARK_DFLASH_REV} (~0.8GB)"
    "${HF_CMD[@]}" "${RADIXARK_DFLASH_REPO}" --revision "${RADIXARK_DFLASH_REV}" --local-dir "${DDIR}"
  fi
  [[ -f "${RDIR}/config.json" ]] || die "NVFP4 检查点缺少 config.json: ${RDIR}" "检查 HF_ENDPOINT/网络后重跑(hf 自带断点续传)"
  verify_sha "${RDIR}"
  log "RadixArk NVFP4 就绪: ${RDIR}"
  du -sh "${RDIR}" >&2 || true
fi

log "全部完成。NVMe 占用:"
du -sh "${MODELS_DIR}" 2>/dev/null >&2 || true
