# =============================================================================
# Qwen4-35B-A3B @ DGX Spark — 常用入口
# 先 cp .env.example .env 再使用。`make help` 查看全部目标。
# =============================================================================
SHELL := /bin/bash
.DEFAULT_GOAL := help

ifneq (,$(wildcard .env))
include .env
export
endif

SCRIPTS := scripts
COMPOSE ?= docker compose

.PHONY: help lint build pull-quant pull-fp8 pull-nvfp4 up up-vllm up-nvfp4 up-webui down logs ps serve serve-nvfp4 bench health health-vllm install-llama clean

help: ## 显示本帮助
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

lint: ## bash -n 语法检查全部脚本
	@for f in $(SCRIPTS)/*.sh; do bash -n $$f && echo "OK $$f"; done

install-llama: ## 在 Spark 本机源码构建 llama.cpp CUDA 后端
	bash $(SCRIPTS)/01-install-llama-cpp.sh

pull-quant: ## 下载 GGUF 量化(QWEN_QUANT)+vision/engram(按 .env 开关)
	bash $(SCRIPTS)/02-download-model.sh --quant $(or $(QWEN_QUANT),UD-Q8_K_XL) \
		$(if $(filter 1,$(QWEN_VISION)),--vision,) $(if $(filter 1,$(QWEN_ENGRAM_ON_SSD)),--engram-on-ssd,)

pull-fp8: ## 下载官方 FP8 safetensors (vLLM 路线)
	bash $(SCRIPTS)/02-download-model.sh --fp8

pull-nvfp4: ## 下载 RadixArk NVFP4 检查点(~44GB)+ DFlash2 drafter(路线 B)
	bash $(SCRIPTS)/02-download-model.sh --radixark $(if $(filter 1,$(USE_MIRROR)),--mirror,)

serve: ## 前台启动 llama.cpp server (OpenAI 兼容 :8080)
	bash $(SCRIPTS)/03-serve-llamacpp.sh

serve-nvfp4: ## 启动 RadixArk NVFP4 路线(scripts/07, 带 util>0.68 硬冻结保护线)
	bash $(SCRIPTS)/07-serve-vllm-nvfp4.sh

build: ## 构建 llama.cpp 服务镜像 (linux/arm64 + CUDA)
	$(COMPOSE) build llama-server

up: ## 启动 llama.cpp 服务(compose)
	$(COMPOSE) up -d llama-server

up-vllm: ## 启动 vLLM profile(FP8)
	$(COMPOSE) --profile vllm up -d vllm

up-nvfp4: ## 启动 RadixArk NVFP4 路线(compose; 需先 make pull-nvfp4)
	$(COMPOSE) --profile nvfp4 up -d vllm-nvfp4
	@echo "首启含 sm_121a 内核编译 2-3 分钟属正常; 就绪后: make health-vllm"

up-webui: ## 启动 llama-server + Open WebUI profile
	$(COMPOSE) --profile webui up -d

down: ## 停止并移除容器
	$(COMPOSE) down

logs: ## 跟随 llama-server 日志
	$(COMPOSE) logs -f llama-server

ps: ## 查看 compose 状态与健康
	$(COMPOSE) ps

health: ## 对 :8080 做健康检查
	bash $(SCRIPTS)/06-healthcheck.sh

health-vllm: ## 对 NVFP4 vLLM 端点做健康检查
	bash $(SCRIPTS)/06-healthcheck.sh --url http://127.0.0.1:$(or $(RADIXARK_PORT),8000) --timeout 120

bench: ## 冒烟 + tok/s + TTFT, 结果追加 bench-results.csv
	bash $(SCRIPTS)/05-bench.sh --label manual

clean: ## 清理构建缓存(不删模型)
	$(COMPOSE) down -v --remove-orphans
	@echo "如需删模型: rm -rf $${QWEN_MODELS_DIR:-$$HOME/models/qwen4}"