# Qwen4-35B-A3B on NVIDIA DGX Spark — 可复现部署套件

在 **NVIDIA DGX Spark**（GB10 Grace Blackwell，20 核 Grace CPU + Blackwell GPU，1 PFLOP FP4，
128GB coherent unified memory，另有 64GB OEM 版；**linux/arm64 / DGX OS**）上部署
**Qwen/Qwen4-35B-A3B**（35B 总参 / 激活 3B MoE + 20B engram + 2B MTP，原生 1M 上下文，Apache-2.0）
的完整脚本、容器与文档。

> ⚠️ 本文所有性能数字均标注来源；凡未核实项集中列在 [docs/UNVERIFIED.md](docs/UNVERIFIED.md)，
> **RTX Spark ≠ DGX Spark**，两者数据绝不混用。故障排查见 [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)。

---

## TL;DR — 三条命令跑通（llama.cpp 路线）

```bash
cp .env.example .env && vi .env            # 选量化档位/内存策略
bash scripts/02-download-model.sh --quant UD-Q8_K_XL --vision --engram-on-ssd
bash scripts/03-serve-llamacpp.sh          # OpenAI 兼容 API: http://<spark-ip>:8080/v1
```

冒烟测试：`bash scripts/06-healthcheck.sh`；吞吐测试：`bash scripts/05-bench.sh`。
（llama.cpp 未装时先 `bash scripts/01-install-llama-cpp.sh`，或用 `make up` 走容器。）

### 路线 B — RadixArk NVFP4 + vLLM（社区配方，**本仓库用户真机已验证**）

```bash
bash scripts/02-download-model.sh --radixark --mirror   # NVFP4 检查点 ~44GB + DFlash2 drafter
bash scripts/07-serve-vllm-nvfp4.sh                     # OpenAI 兼容 API: http://<spark-ip>:8000/v1
```

带 **GPU_MEMORY_UTILIZATION > 0.68 拒绝启动** 的 GB10 硬冻结保护线（真机实测，见 TROUBLESHOOTING 0.1）。
真机实录（2026-12-08，128GB gx10）：DFlash2 k=3 栈 **142.9 tok/s**（代码生成 512 token），功能自检 9/9。
DFlash2 模式需参考仓库 [prestonlogan/Qwen4-35B-Single-DGX-Spark](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark)
的镜像补丁工具链，本套件的 `07` 脚本默认 `--spec off`（纯 NVFP4）或 `--spec mtp`（未真机验证）。

---

## 1. 目标硬件与系统

| 项 | 规格 |
|---|---|
| 芯片 | NVIDIA GB10 Grace Blackwell（20 核 Grace CPU + Blackwell GPU） |
| 算力 | 1 PFLOP FP4 |
| 内存 | 128GB coherent unified memory（LPDDR5x 256-bit @4266，**带宽 ~273 GB/s**，CPU/GPU 共享；另有 64GB OEM 版，官方自 2026-10 起支持）。来源：NVIDIA DGX Spark 规格页 / Release Notes |
| 架构 | **linux/arm64 (aarch64)** —— x86 二进制/镜像一律不可用 |
| CUDA | GB10 = **计算能力 12.1 / sm_121**。注意：这是**多来源交叉印证**的结论（CUDA GPUs 表 + Ollama GPU 支持表 + NVIDIA 官方 playbook 构建用 `-DCMAKE_CUDA_ARCHITECTURES=121a-real`），CUDA Release Notes 全文并不出现 "GB10" 字样。**sm_121 自 CUDA 12.9 起才支持**（CUDA 12.9.0 Release Notes），CUDA 12.8 及更早无法编译 GB10 内核。`sm_121` / `sm_121a` / `sm_121f` 三种形态务必区分，见 docs/UNVERIFIED.md A 节 |
| 系统 | **DGX OS 7.6.0**：Ubuntu 24.04 基座，ARM64 内核 7.0.0-1019，驱动 580.178.04，CUDA Toolkit 13.0.3，TensorRT 10.14.1（来源：docs.nvidia.com/dgx 系统文档 + NVIDIA 论坛确认）。真机核对：`cat /etc/dgx-release` |
| 网络 | **ConnectX-7，2× QSFP 端口 @200Gb/s（Ethernet/RoCE）**，官方支持最多 4 台组集群（集群成熟度见 §10） |
| 存储 | 本地 NVMe（engram 卸载依赖它） |

官方入口：[DGX Spark 产品页](https://www.nvidia.com/en-us/products/workstations/dgx-spark/) ·
[docs.nvidia.com/dgx](https://docs.nvidia.com/dgx) ·
[NVIDIA dgx-spark-playbooks](https://github.com/NVIDIA/dgx-spark-playbooks) ·
[论坛 GB10 板块](https://forums.developer.nvidia.com/)

## 2. 内存预算（关键决策表）

GGUF 权重占用（**不含** 20B engram；来源：unsloth 官方文档，2026-12-04 更新）：

| 量化档 | 权重体积 | 128GB 版 | 64GB 版 |
|---|---|---|---|
| UD-Q8_K_XL / Q8_0（8-bit） | **~41GB** | ✅ 主推（engram 可常驻） | ⚠️ 勉强，需 engram 落 SSD + 小 ctx |
| 6-bit（UD-Q6_K 等） | 29–31GB | ✅ 宽裕 | ✅ **64GB 版主推** |
| 5-bit | 26–28GB | ✅ | ✅ |
| 4-bit（UD-Q4_K_XL 等） | 21–25GB | ✅（追求速度可换 Q8） | ✅ 宽裕 |
| 3-bit | 17–19GB | ✅ | ✅ |
| 2-bit | 12–16GB | ✅（易复读，见采样参数） | ✅ |
| 1-bit | 10–11GB | ✅（易复读） | ✅ |

- **engram（20B n-gram embedding，位于 layer 2）**：unsloth 官方称卸载到 SSD
  （`--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`）可**省 30%+ 内存**。
  128GB 版可常驻（`QWEN_ENGRAM_MODE=resident`），64GB 版务必 `ssd`。
- **KV cache 另算**：原生 1M 上下文全开不现实，脚本默认 `QWEN_CTX=262144`；
  长 ctx 建议 KV 量化（llama.cpp `-ctk/-ctv f8_e4m3`，见 TROUBLESHOOTING 1.6）。
- **RadixArk NVFP4 路线（路线 B）预算**（来源：参考仓库 v1.7.0 + 用户 2026-12-08 真机部署实录）：
  检查点实际装载 **~56.8B 参数**（主干 35B + engram 20.5B + MTP 头 2B）；
  NVFP4 权重目录 ~44GB（11 分片，tokenizer 内置）+ DFlash2 drafter ~0.8GB；
  KV cache（BF16，`--kv-cache-dtype auto`）在 262,144 ctx 下可容纳 **~1.85M token**（真机实测口径）。
  `--gpu-memory-utilization` **保持 0.60，勿超 0.68**（GB10 硬冻结红线，真机实测）。
  ⚠️ **勿下载 `Qwen/Qwen4-35B-A3B` BF16 全量仓库（113.7GB）**——NVFP4 检查点已自带 tokenizer（真机坑 #8）。
- **统一内存提醒**：`nvidia-smi` 在 Spark 上少报可用显存（NVIDIA known-issues），
  规划内存请看 `/proc/meminfo`。
- FP8 官方 safetensors 仓库实际体积未核实（UNVERIFIED B15），vLLM 路线按 ~40GB 级别预留。

## 3. 方案对比（怎么选）

| 方案 | 优势 | 劣势 | 适用场景 |
|---|---|---|---|
| **llama.cpp**（本套件默认） | GGUF 量化档最全（1~8bit 自由选）；engram SSD 卸载 + MTP 投机解码官方支持；单用户延迟最优；资源占用可控 | 吞吐型/并发场景弱；需源码构建（arm64+CUDA） | **个人 agent 盒子、单用户交互、64GB 版** |
| **vLLM** | 官方支持 `qwen4_moe`；OpenAI 接口成熟；FP8 权重官方路线；**唯一有 DGX Spark 官方 tok/s 的方案（43.08 tok/s，见 §8）**；NVIDIA 官方 dgx-spark-playbooks 现 pin NGC 镜像 `nvcr.io/nvidia/vllm:26.10.pre1-py3`（**128GB 线推荐**——PyTorch 官方 pip 轮子不含 sm_121，NGC 是 NVIDIA 确认路线；26.05 为 playbook 早期 tag）。**分档官方镜像**：64GB 线官方 playbook 直接用上游 `vllm/vllm-openai:v0.28.0`；128GB Flash-Next/b12x 线 `eugr/spark-vllm-b12x:nightly-20261015`；64GB Nemotron 线 `eugr/spark-vllm:nightly-20261016` | 内存 profiling 在 UMA 上要手动压 `--gpu-memory-utilization`（官方脚本实测 0.6~0.8，NGC notes 建议 0.7）；NGC 拉取可能需 API key | **多用户服务、API 网关、128GB 版** |
| **路线 B：RadixArk NVFP4 + vLLM**（`scripts/07`） | 社区配方（prestonlogan 仓库 v1.7.0）+ **本仓库用户 2026-12-08 真机部署实录验证**：NVFP4 在线量化检查点（~44GB，tokenizer 内置）、engram 磁盘卸载 `--engram-config {"disk_offload":true}`、KV 强制 BF16、Marlin W4A16 MoE、prefix caching、qwen4 tool/reasoning parser；参考口径代码生成 **103.3 tok/s**（标准 vLLM 档）、fast 档 203.9、DFlash2 k=3 真机 **142.9**（见 §8）；digest-pin 镜像可复现 | 需 digest-pin 社区镜像（拉取大）；util>0.68 硬冻结红线；DFlash2 模式需参考仓库的镜像补丁工具链；`--spec mtp` 未真机验证 | **128GB 版追求 vLLM 吞吐、单用户高交互**（首选路线之一） |
| **SGLang** | 官方 cookbook 有 Qwen4 专页；Radix 前缀缓存（但混合 mamba 模型前缀缓存不生效，NVIDIA playbook 提示）；2×Spark TP2 有社区实测（58.5 tok/s，sglang#36796） | GB10 上 SM100-only kernel 不可用要选对 backend；FP4 KV 反而劣化 | 需要前缀复用/agent 工作流的高阶用户 |
| **Ollama** | 一条命令最省心；CUDA 加速属实（CC 12.1 在官方支持表） | 不支持 NVFP4；社区报告版本升级易不稳甚至整机冻结；常驻服务不可控 | 快速尝鲜、演示 |
| **Unsloth NVFP4 / TensorRT-LLM** | FP4 吃满 GB10 的 1 PFLOP FP4；TRT-LLM 有官方 Spark playbook（镜像 `nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc13` 单机 / `1.3.0rc5` 多机）与 NVFP4 量化路线 | Qwen4 的 NVFP4 GGUF 成熟度存疑（llama.cpp NVFP4 刚合并、有 open bug）；**TRT-LLM 官方验证矩阵止于 Qwen3/Qwen3.6 系列（不含 Qwen4）**，Qwen4 需自担风险且无公开 tok/s；编译链重 | 追求极限吞吐且能折腾 |

> **MLX 未列入**：`pip install mlx[cuda]` 已提供 Linux CUDA 后端（不再是 Apple 独占），排除它的正确理由是
> **GB10 上零公开数据、未针对 sm_121 调优、GGUF 仅支持 import 不能导出**（ml-explore/mlx README，2026-12-08 核实）。

## 4. 量化选型建议

- **128GB 版日常**：`UD-Q8_K_XL`（41GB）+ engram 常驻 + `QWEN_CTX=262144` + MTP 2。
- **128GB 要超长上下文**：Q8 + engram 落 SSD + KV `f8_e4m3`，把省下的钱全给 KV。
- **64GB 版**：`UD-Q6_K`（29–31GB）+ `QWEN_ENGRAM_MODE=ssd` + `QWEN_CTX` 先 65536 起步。
- **vLLM 路线**：官方 FP8 仓库（`scripts/02-download-model.sh --fp8`）。
- **128GB 版 vLLM 追求吞吐（推荐）**：RadixArk NVFP4（`--radixark` + `scripts/07`），真机已验证。
- **不建议**：1~2bit 档在 Qwen4 上易复读（官方建议 `min_p=0.01` + `presence_penalty=1.5`，
  脚本已对 1~2bit 自动叠加），除非内存极端受限。

## 5. 两个必须理解的优化：engram 与 MTP

### 5.1 engram（20B n-gram embedding）→ 可卸载到 SSD
Qwen4 在 layer 2 挂了 10M 级 bigram/trigram 的 n-gram embedding 表（engram，20B 参数）。
它是**查表**而非计算，天然适合 mmap 按需页入。unsloth 官方组合：

```
--load-mode mmap --lazy-mode on --override-tensor per_layer_token_embd=CPU
```

官方称省 30%+ 内存。代价：冷启动/首次命中变慢（NVMe 页错误）。128GB 机器建议常驻换延迟，
64GB 机器建议落 SSD 换容量。脚本用 `QWEN_ENGRAM_MODE=resident|ssd` 一键切换。

**vLLM 侧对应做法（待验证）**：NVIDIA 官方 playbook 的 b12x/Flash-Next 线把同类大嵌入表
（PLE 表）放磁盘：`-e VLLM_PLE_TABLE_MEMORY=disk -e B12X_DISK_BACKEND=io_uring
-e CUTE_DSL_ARCH=sm_121a`（来源：dgx-spark-playbooks `playbook-vllm` 同步脚本，
已核实存在）。该机制面向 Qwen3.8-Flash-Next 的 PLE 层，**能否用于 Qwen4 的 engram 未验证**，
见 docs/UNVERIFIED.md B31。

**vLLM 侧已验证做法（路线 B）**：RadixArk NVFP4 配方自带 engram 磁盘卸载开关——
`--engram-config '{"disk_offload":true}'`（20B engram 放 NVMe，统一内存只留主干 + KV）。
本仓库用户 2026-12-08 真机部署实录确认该参数在 sm_121a + vLLM 0.1.dev26393 上**实际可用**；
`scripts/07` 默认开启（`RADIXARK_ENGRAM_DISK_OFFLOAD=true`）。与上面 b12x 环境变量是**不同机制**，
勿混用。

### 5.2 MTP（2B 多 token 预测投机解码）
模型自带 2B MTP 头，llama.cpp 用 `--spec-type draft-mtp --spec-draft-n-max N` 开启。
unsloth 推荐 **N=2**（本套件默认）；NVIDIA 官方 llama.cpp playbook 示例用 N=3
（llama.cpp 该参数默认值即 3）。多轮保留推理可加
`--chat-template-kwargs '{"preserve_thinking": true}'`（官方 playbook 同款）。
**注意**：公开实测来自 **RTX Spark 128GB**（≠ DGX Spark，只能看趋势）：

| 配置（RTX Spark，UD-Q4_K_XL，thinking off） | tok/s |
|---|---|
| 无 draft | 62.8 |
| n-max 1 | 81.3（1.29x） |
| n-max 3 | 84.9（1.35x） |

（来源：unsloth 文档，2026-12-04。**DGX Spark 上 llama.cpp 的公开 tok/s：未找到**——
请用 `scripts/05-bench.sh --label mtp0 / --label mtp2` 自测对比。）
MTP 与 KV 同在统一内存中占内存（llama.cpp#28115），OOM 时先降 n-max。

## 6. 采样与思考参数（官方，脚本已内置）

| 模式 | temperature | top_p | top_k | min_p | presence | rep_pen |
|---|---|---|---|---|---|---|
| Thinking（默认） | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 1.0 |
| Non-thinking | 0.7 | 0.80 | 20 | 0.0 | **1.5** | 1.0 |
| 小量化（≤2bit）追加 | — | — | — | **0.01** | **1.5** | 1.0 |

- `reasoning_effort` ∈ {`xhigh`,`high`(默认),`low`,`off`}；`enable_thinking=False` ⇔ `off`。
- `preserve_thinking` 默认开启：多轮对话保留推理内容。
- 输出上限建议：reasoning 262,144 / 最终答案 131,072。
- **tokenizer 坑**：官方推荐 reference 实现（依赖 `tiktoken`，需 `trust_remote_code=True`）；
  仓库 `tokenizer-compat/` 的 jinja 模板仅向后兼容，**token id 可能不同**，别混用。
  官方实现区分 control/regular token id，而 jinja 模板不保证一致——**社区 GGUF 若经
  jinja 模板转换，token 计数与模板行为都可能与官方偏差**（影响 token 计费/截断/特殊 token
  行为），选型时优先选注明使用 reference tokenizer 的转换版本。

## 7. 各脚本与用法

| 脚本 | 作用 | 例子 |
|---|---|---|
| `01-install-llama-cpp.sh` | 源码构建 CUDA 后端（幂等，pin 版本） | `bash scripts/01-install-llama-cpp.sh --ref b4xxx --arch 121 --rebuild` |
| `02-download-model.sh` | hf 下载封装（断点续传/校验/国内镜像） | `--quant UD-Q6_K --vision --engram-on-ssd --mirror` / `--fp8` / `--modelscope` |
| `03-serve-llamacpp.sh` | llama.cpp server（OpenAI :8080） | `--no-thinking --ctx 131072 --moe-cache-mib 8192 --dry-run` |
| `04-serve-vllm.sh` | vLLM FP8（默认 NGC 镜像，或 --local） | `--gpu-mem-util 0.7 --extra "--enforce-eager"` |
| `05-bench.sh` | 冒烟 + tok/s + TTFT → CSV | `--label mtp-off --runs 3` |
| `06-healthcheck.sh` | /v1/models + 最小 chat | `--retries 60` |
| `07-serve-vllm-nvfp4.sh` | **RadixArk NVFP4 路线（路线 B，真机已验证）**：util>0.68 拒启、page-cache 清理、健康等待 | `--spec off\|mtp --foreground --dry-run` |
| `wait-gpu.sh` | 等 GPU 可见（systemd ExecStartPre） | 一般由 service 单元调用 |

可变项全部走 `.env`（见 `.env.example`）：量化档、ctx、engram 模式、MTP、端口、镜像站开关等。
`make help` 列出所有入口（build/up/down/logs/bench/pull-quant…）。

### 容器（docker compose）
```bash
docker compose up -d llama-server          # 自建 arm64 CUDA 镜像(基础镜像 arm64 已核实)
docker compose --profile vllm  up -d       # vLLM(默认 NGC nvcr.io/nvidia/vllm:26.10.pre1-py3, 官方 playbook 现 pin)
docker compose --profile nvfp4 up -d vllm-nvfp4   # 路线 B(需先 make pull-nvfp4; 推荐 scripts/07 启动,带硬冻结保护线)
docker compose --profile webui up -d       # + Open WebUI :3000
```
compose 已带：healthcheck（首启宽限 900s——统一内存冷加载 40GB+ 很慢）、
`--gpus all`、shm、模型目录只读挂载、HF 缓存卷。

### systemd 常驻（agent 盒子）
```bash
sudo cp systemd/qwen4-llamacpp.service /etc/systemd/system/   # 先按注释替换 <DIR>
sudo systemctl enable --now qwen4-llamacpp
journalctl -u qwen4-llamacpp -f
# 路线 B 常驻(真机验证过的三层持久化: 容器 restart=unless-stopped + systemd + 健康等待):
sudo cp systemd/qwen4-vllm-nvfp4.service /etc/systemd/system/ && sudo systemctl enable --now qwen4-vllm-nvfp4
```
含 `MemoryHigh/MemoryMax`（统一内存防整机 OOM 冻结）、`LimitMEMLOCK`、restart 策略、journal 日志。

## 8. 已知性能数据（全部标注来源）

| 平台 | 模型/配置 | tok/s | 来源 |
|---|---|---|---|
| **DGX Spark 128GB（真机）** | Qwen4-35B-A3B RadixArk NVFP4 + **DFlash2 k=3** 投机解码, vLLM, 代码生成(512 token 输出) | **142.9 decode** | **本仓库用户 2026-12-08 部署实录**（gx10-3428, driver 580.178.04, 功能自检 9/9；复现工具链在参考仓库） |
| **DGX Spark 128GB** | Qwen4-35B-A3B RadixArk NVFP4, 标准 vLLM 档（agent/代码/散文 三任务） | 103.3 / 109.1 / 91.6 | 参考仓库 [prestonlogan/Qwen4-35B-Single-DGX-Spark](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark) v1.7.0 基准（社区真机） |
| DGX Spark 128GB | 同上, fast 档（DFlash2 生效, 三任务） | 149.2 / 203.9 / 129.0 | 同上 |
| DGX Spark 128GB | 同上, 8 并发标准档聚合吞吐 | 288.4（聚合） | 同上 |
| DGX Spark 128GB | 同上, v1.0.0 最小配置（无 engram 卸载/无 Marlin 等） | 32.8 / 33.3 / 33.5 | 同上（说明配方参数对性能影响巨大） |
| **DGX Spark 128GB** | Qwen4-35B-A3B FP8, vLLM, 并发1, out 8192, ctx 1M, driver 580.159.03/CUDA 13.2.1 | **43.08 decode** | NVIDIA `nvidia/local-ai-inference-recipes`（2026-12-04；官方附「AI 辅助生成需自行验证」免责声明） |
| DGX Spark 128GB | Qwen3.6-35B-A3B（同尺寸参考）, vLLM | 124.4 | 同上 |
| DGX Spark 128GB | Qwen3.8-Flash-Next FP4（b12x 线）, vLLM | 37.77 decode | 同上站点 aiperf 结果（decode_tokens_per_second_mean） |
| 2×DGX Spark TP2 | 社区 SGLang 实测 | 58.5 | sglang#36796（社区） |
| ⚠️ **RTX Spark** 128GB | llama.cpp UD-Q4_K_XL + MTP | 62.8→84.9 | unsloth 文档（**非 DGX Spark**，仅趋势参考） |
| DGX Spark | llama.cpp Qwen4 | **未找到公开数据** | 用 `scripts/05-bench.sh` 自测 |

NVIDIA 官方口径：并发=1、SPEED-Bench 编码、8192 输出 token；与高并发聚合吞吐不可直接对比。
**TTFT（首 token 延迟）：所有平台均未找到公开数据**——请用 `scripts/05-bench.sh` 自测。

## 9. 中国网络环境下载加速

```bash
bash scripts/02-download-model.sh --quant UD-Q8_K_XL --mirror      # hf-mirror.com
bash scripts/02-download-model.sh --fp8 --modelscope               # ModelScope
bash scripts/02-download-model.sh --radixark --mirror              # RadixArk NVFP4(路线 B)
```
- 下载慢/xet 404：`export HF_HUB_DISABLE_XET=1`（hf-mirror 官方与 NVIDIA playbook 均提及）。
- gated 仓库：hf-mirror 不能登录，先在 huggingface.co 拿 token 再 `hf download --token`。
- GitHub 直连超时：clone 换代理前缀 `https://ghfast.top/https://github.com/...`（参考仓库真机做法）。
- Docker Hub 拉不动（路线 B 镜像 ~20GB+）：`/etc/docker/daemon.json` 加 `registry-mirrors`
  （如 `https://docker.m.daocloud.io`）或给 dockerd 配 HTTPS 代理后 `systemctl restart docker`；
  **containerd snapshotter 模式下镜像 blob 在 `/var/lib/containerd`，与 docker 目录不同**。
- **拉取中途勿打断**：vLLM 镜像层大，中断后重拉不续传；`docker pull` 失败先查代理再重试。
- pip 慢：`-i https://pypi.tuna.tsinghua.edu.cn/simple`；DGX OS 24.04 受 PEP 668 保护，
  系统 pip 需 `--break-system-packages`（或 venv）。

## 10. 附录：两台 Spark 组集群（实验级）

官方支持最多 4 台 ConnectX-7（2× QSFP @200Gb/s，**Ethernet/RoCE 模式，非原生 InfiniBand**）互联。
以下均按 NVIDIA dgx-spark-playbooks（spark-clustering / connect-two-sparks / nccl）核实结果改写：

- **直连拓扑**：官方 playbook 明确记录 **2、3、4 台直连环（ring）均无需交换机**；交换机是
  可选项（2 台以上时官方给出 MikroTik CRS804/CRS812 等 200GbE 交换机指引），**并非"4 台必须上交换机"**。
  建议节点数为 2 的幂、128GB→约 200B 参数口径等说法见 docs/UNVERIFIED.md（存疑/营销口径）。
- **线缆**：官方 playbook 指定 QSFP112 DAC 线缆并须工作在 **Ethernet 模式**；批准型号
  Amphenol NJAAKK-N911 / Luxshare LMTQF022-SD-R。
- **组网硬性要求**：每台 2 个 ConnectX 口各挂 2×PCIe Gen5 ×4，两台之间每对线含 4 个接口；
  `netplan` 需为两个口配**互相隔离的子网**（playbook 提供 `40-cx7.yaml` 示例）。环型拓扑还需
  `NCCL_IB_SUBNET_AWARE_ROUTING=1` + `NCCL_NET_PLUGIN=none`（官方 NCCL playbook）。
- **NCCL 需源码编译**：官方 playbook pin **v2.30.7-1**，`NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"`。
  社区流传的「NCCL 2.30u1 才修好 3-Spark ring」「DGX OS 7.4.x 引入多机性能回退、必须升 7.6.0」
  **均未找到一手来源**（docs/UNVERIFIED.md B24/B25）。
- **最成熟路线：[eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker)**（社区，GitHub 高星、持续维护，2026-12 活跃）——NVIDIA 官方 `dgx-spark-playbooks` 的 vLLM 集群 playbook 本身就委托给它。要求**各节点内存规格一致**（128G 与 64G 不能混组）。
- NVIDIA 官方 playbook 路线：2×Spark TP=2「可用但脆弱（brittle）」，3~4 台仅有指导文档；**跨机 TP 必须 `--enforce-eager`**（vllm#46253 上游建议；单机不需要）。
- 其它路线成熟度：TensorRT-LLM 有官方多机 playbook（`tensorrt-llm/release:1.3.0rc5`，235B 双机示例），
  但**验证矩阵不含 Qwen4**；llama.cpp RPC 分布式为实验性。
- 已知坑：设备显存不能被 IB 直接注册（vllm#60844）、GB10 缺 SM100-only kernel、官方 NGC 镜像缺 ray（playbook 有 sed 补丁）。
- **DGX Spark 集群公开带宽/吞吐实测：未找到官方数据**（UNVERIFIED）。

**成熟度结论：实验级。** 生产多机请等官方 playbook 更新，从 2×Spark + eugr 镜像起步。

## 11. 目录结构

```
├── README.md / .env.example / Makefile / Dockerfile / docker-compose.yml
├── scripts/01..07.sh + wait-gpu.sh
├── systemd/qwen4-llamacpp.service · qwen4-vllm-nvfp4.service
└── docs/TROUBLESHOOTING.md · docs/UNVERIFIED.md
```

## 12. 参考链接
- 模型：[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
- 路线 B：[RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [prestonlogan/Qwen4-35B-Single-DGX-Spark](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark)（社区配方+真机基准；DFlash2 补丁工具链在其 `tools/`）
- 官方 recipe：[SGLang cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B) · [vLLM recipes](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) · [TokenSpeed](https://lightseek.org/tokenspeed/recipes/models#qwen4-35b-a3b)
- llama.cpp 支持：[PR ggml-org/llama.cpp#33626](https://github.com/ggml-org/llama.cpp/pull/33626)（需最新 master）
- CUDA/GB10：[CUDA GPUs 计算能力表](https://developer.nvidia.com/cuda/gpus) · [CUDA 12.9.0 Release Notes（sm_121 起始版本）](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/)
- DGX Spark：[NVIDIA dgx-spark-playbooks](https://github.com/NVIDIA/dgx-spark-playbooks)（llama.cpp / vLLM 单机与集群 playbook） · [local-ai-inference-recipes](https://github.com/nvidia/local-ai-inference-recipes) · [DGX Spark known issues](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html) · [DGX OS 文档](https://docs.nvidia.com/dgx)
- 多机集群：[eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker)（官方 playbook 委托的社区镜像）
- 镜像站：[hf-mirror.com](https://hf-mirror.com/) · [ModelScope 下载文档](https://www.modelscope.cn/docs/models/download)