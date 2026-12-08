# 故障排查（症状 → 原因 → 处置）

> 平台默认：NVIDIA DGX Spark（GB10，linux/arm64，DGX OS，统一内存）。
> 所有引用来源见文末与 [UNVERIFIED.md](UNVERIFIED.md)。

## 1. GB10 / Blackwell 兼容性

### 1.1 vLLM 启动时报内存不足 / "No available memory for the cache blocks" / 断言失败
- **症状**：权重明明只占 40GB 左右，vLLM 却在 KV cache 分配阶段 OOM 或断言失败；`nvidia-smi` 显示的可用显存与预期不符。
- **原因**：GB10 是统一内存架构（UMA），`cudaMemGetInfo` 在 Spark 上会**少报**可分配内存（NVIDIA 官方 known-issues 已确认，见 docs.nvidia.com/dgx/dgx-spark/known-issues.html），vLLM 显存 profiling 因此误判（社区 issue：vllm-project/vllm#56824 等）。
- **处置**：
  1. 压低 `--gpu-memory-utilization`（NVIDIA DGX Spark playbook 建议 0.6~0.8，不要照搬独显的 0.95）；
  2. 限制 `--max-model-len`、`--max-num-seqs`（社区验证可行组合：16384 / 32）；
  3. 释放页缓存：`sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'`（NVIDIA llama.cpp playbook 官方建议）；
  4. 用 `/proc/meminfo` 而不是 `nvidia-smi` 判断真实空闲内存。

### 1.2 `VLLM_ENABLE_STARTUP_PLAN=1` 导致启动失败
- **症状**：设置了该环境变量后初始化直接失败。
- **原因**：该特性依赖 NVML 显存查询，GB10 的 NVML 不支持相应显存查询路径（社区 AEON 仓库记录）。
- **处置**：在 Spark 上不要设置此变量。

### 1.3 CUDA graph 捕获失败 / 随机卡死（多机时高发）
- **症状**：启动阶段 graph capture 报错，或 decode 时 Triton `load_binary` "operation not permitted" 进而整机驱动锁死需硬重启（sglang#40948，已关闭）。
- **原因**：CUDA graph 在 Spark 上较脆弱；跨机 TP 时问题集中（上游 vLLM 对多 Spark 场景给出的规避就是 enforce-eager，vllm#46253）。
- **处置**：**单机不要**盲目加 `--enforce-eager`（官方单机 recipe 使用 CUDA graphs；有社区实测加它单流吞吐约 -26%）；**跨机 TP=2** 时加 `--enforce-eager`。
### 1.4 `no kernel image is available for execution on the device`
- **症状**：自己编译的 llama.cpp / 扩展在 Spark 上一跑就报此错。
- **原因**：编译时没带 GB10 的 CUDA 架构标志。GB10 在 CUDA 里是 **sm_121 / 计算能力 12.1**（来源：developer.nvidia.com/cuda/gpus；NVIDIA dgx-spark-playbooks 构建用 `-DCMAKE_CUDA_ARCHITECTURES=121a-real`）。**sm_121 自 CUDA 12.9 才引入**，更旧的 Toolkit 连 `121` 都不认识。
- **处置**：用本仓库 `scripts/01-install-llama-cpp.sh`（默认 `121a-real`）重新构建；x86 预编译二进制不可在 Spark 使用，必须找 linux/arm64 构建。

### 1.7 ctx=262144 时 `invalid argument` / 启动失败（llama.cpp）
- **症状**：默认参数直接起不来，或在 262144 上下文配置下 CUDA 报 invalid argument。
- **原因**：社区在 GB10 上报告过 262144 ctx 触发的 bug（ggml-org/llama.cpp#27871）；另有 FA 偶发错误 #28112、cublasGemmEx #28377 等 sm_121 专项问题。
- **处置**：先升级到最新 master 复测（CI 已有 GB10 runner）；仍复现则 `QWEN_CTX=262143`（或 196608）绕开，并用 `--extra "-fa off"` 对照排除 flash-attention 路径；把结果回填 UNVERIFIED B21。

### 1.8 `pip install vllm/torch` 后警告 "capability (8.0)-(12.0)" / 巨慢 / kernel 报错
- **原因**：**PyTorch 官方 pip 轮子不含 sm_121**（aarch64 稳定轮子 kernel 表只到 12.0，来源：download.pytorch.org/whl 官方兼容表），pip 装出来的内核在 GB10 上要么 PTX JIT 要么不可用。
- **处置**：vLLM/SGLang 走 **NGC 容器**（`nvcr.io/nvidia/vllm:26.05-py3`，NVIDIA 官方 playbook 同款路线）；坚持 pip/源码则在 Spark 本机源码编译并设 `TORCH_CUDA_ARCH_LIST=12.1a`。

### 1.9 Triton 报 "unrecognized SM_121a architecture / Missing LLVM patches"
- **处置**：官方 vLLM playbook 的排障条目——用其提供补丁的 Triton 构建或直接用 NGC 镜像（内含已修版本）。

### 1.5 MoE/注意力报 DeepGEMM / SM100-only kernel 缺失
- **症状**：某些模型/后端在 GB10 上初始化失败，日志提到 DeepGEMM、DSA、MLA、SM100 门控。
- **原因**：不少新 kernel（DeepGEMM、trtllm-gen 系）只对 SM100（数据中心 Blackwell）编译，SM121 被排除（sglang#42364、#40286、vllm#43507 等）。
- **处置**：SGLang 用 `--attention-backend flashinfer`；vLLM 让自动选择生效（社区在 SM121 上验证过 `TRITON_ATTN`），不要手工强制 SM100-only 的 backend。

### 1.6 KV cache 用 FP4 反而变慢 / 结果错乱
- **症状**：`--kv-cache-dtype` 设成 fp4 后吞吐下降（SGLang #36797 实测比 fp8_e4m3 差约 29%）或输出异常。
- **原因**：SM121 上 FP4 KV 路径不成熟；上游 vLLM 的 NVFP4-KV 数学在 GB10 上有正确性问题（#44389 相关）。
- **处置**：KV cache 用 **fp8_e4m3**（SGLang：`--kv-cache-dtype fp8_e4m3`；llama.cpp：`-ctk f8_e4m3 -ctv f8_e4m3` 或 `q8_0`）。

## 2. arm64 镜像与容器

### 2.1 `docker pull` vLLM 镜像在 Spark 上找不到匹配平台
- **症状**：`no matching manifest for linux/arm64/v8`。
- **原因**：并非所有上游镜像都发 arm64；`vllm/vllm-openai` 的 arm64 tag 可用性**未核实**（见 UNVERIFIED B4）。
- **处置**：优先 NVIDIA NGC —— 本套件默认即用官方 playbook 同款 `nvcr.io/nvidia/vllm:26.05-py3`（拉取可能需 NGC API key）；或本仓库 Dockerfile 自建（基础镜像 `nvidia/cuda:13.0.2-devel-ubuntu24.04` 的 arm64 变体已于 2026-12-08 在 Docker Hub API 核实存在）。

### 2.2 容器内 nvidia-smi 正常但 torch 看不到 GB10
- **处置**：确认 `--gpus all` + `--platform linux/arm64` + 宿主驱动为 DGX OS 自带版本（7.6.0 = 580.178.04）；CUDA 镜像工具链必须 **≥ 12.9**（sm_121 自 12.9 支持，CUDA 12.9.0 Release Notes；本套件用已核实 arm64 的 13.0.2）。

## 3. engram / 统一内存

### 3.1 加载模型时 OOM（dmesg 见 oom-kill）
- **症状**：Q8 权重 + 常驻 engram + KV 超出内存，内核杀掉 llama-server / vLLM worker。
- **原因**：20B engram embedding 常驻 + 41GB Q8 权重 + 长上下文 KV 三者叠加。
- **处置**（按序尝试）：
  1. `--engram ssd`：engram 卸载到 NVMe（脚本已内置 `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`，unsloth 官方称省 30%+ 内存）；
  2. 调小 `QWEN_CTX`（262144 → 131072/65536）；
  3. KV 量化（llama.cpp `-ctk/-ctv f8_e4m3`）；
  4. 降一档量化（Q8 → Q6_K）；
  5. 加载前 `drop_caches`。

### 3.2 首 token 等待很久（几十秒~几分钟）
- **原因**：统一内存下 mmap 冷读 40GB+ 权重走 NVMe。
- **处置**：`--engram resident`（128GB 机器可以）；systemd 常驻服务避免反复重载；确认 NVMe 健康。

### 3.3 `--lazy-mode on` 报参数错误
- **原因**：lazy 模式必须搭配 mmap（llama.cpp 源码语义：`on` requires mmap）。
- **处置**：保持脚本默认的 `--load-mode mmap`，不要改成 `--load-mode none` 又开 lazy。

## 4. 输出质量

### 4.1 小量化（UD-IQ1_S / UD-IQ1_M / UD-IQ2_XXS）复读、循环
- **处置**：官方建议叠加 `min_p=0.01` + `presence_penalty=1.5`（脚本对 1~2bit 档已自动加上）；仍复读则升一档量化。

### 4.2 思考模式不生效 / 多轮丢推理
- **处置**：thinking 模式必须用官方采样参数（脚本已内置 temperature=1.0/top_p=0.95/top_k=20）；多轮保留推理需 `preserve_thinking`（默认开启，可经 `--chat-template-kwargs '{"preserve_thinking": true}'` 显式传入，NVIDIA playbook 同款写法）；`enable_thinking=false` 等价 `reasoning_effort=off`。

### 4.3 换 tokenizer 后结果异常
- **原因**：官方推荐 reference tokenizer（依赖 `tiktoken`，`trust_remote_code=True`）；`tokenizer-compat/` 里的 jinja chat template 仅向后兼容，**token id 可能不同**。
- **处置**：vLLM/SGLang 路线务必 `--trust-remote-code`；不要混用 tokenizer-compat 模板与 reference 权重。

## 5. 下载与网络（中国网络环境）

### 5.1 HF 下载报 `xet-read-token` 404 / 速度极慢
- **处置**：`export HF_HUB_DISABLE_XET=1` 回退普通 HTTP（hf-mirror 官方文档与 NVIDIA playbook 都提到此坑）；或 `--mirror` 走 hf-mirror.com；或 `--modelscope` 走 ModelScope。

### 5.2 gated 仓库镜像站登录失败
- **原因**：hf-mirror 不支持登录。
- **处置**：先在 huggingface.co 拿 token，再 `hf download --token hf_xxx`。

## 6. Ollama 特有

### 6.1 升级后模型反复加载/整机卡死
- **原因**：社区报告特定版本升级会不稳定甚至冻结系统（ollama#19927）；BF16 MoE 反复逐出重载（#16610）。
- **处置**：DGX Spark 上生产建议锁版本；长期常驻服务用 llama.cpp + systemd（本仓库方案）而不是 Ollama。

### 6.2 加载 NVFP4-GGUF 直接断言崩溃
- **原因**：Ollama 尚未支持 NVFP4（ollama#16056 open）。
- **处置**：NVFP4 权重请走 llama.cpp（PR #19769 已合并）/ TensorRT-LLM / vLLM(ModelOpt) / SGLang(ModelOpt)。

## 7. 基准测试对不上

- NVIDIA 官方 tok/s 全部是 **并发=1、SPEED-Bench 编码题、8192 输出 token**，且官方对每份 performance.yaml 附有「AI 辅助生成、需自行验证」免责声明；与其他吞吐表（如高并发聚合）不可直接比。
- **RTX Spark ≠ DGX Spark**：unsloth 的 MTP 实测（62.8→84.9 tok/s）是 RTX Spark 平台数据，只能当趋势参考。
- llama.cpp 在 **DGX Spark** 上的公开 tok/s：截至 2026-12-08 **未找到公开数据**——请用 `scripts/05-bench.sh` 自测。

## 8. 其它易踩的坑

- **性能突然掉一半 / 像被限速**：论坛报告过 USB-C 供电 bug 导致降频——把供电线**两端都拔掉**重插（forums.developer.nvidia.com #365083）。
- **别拿 SM120 资料套 GB10**：SM120 是消费级 Blackwell（RTX 50 系），SM121 也不是数据中心 SM100；网上流传的「Blackwell 228KB 共享内存」是 SM100 的数字，**sm_120/121 实际是 99KB**，kernel 行为预期要按 99KB 算。
- **NGC 26.05 镜像缺 ray**（集群 playbook 场景）：NVIDIA 官方 playbook 用 sed 补丁绕过，自行部署多机时注意。
- **engram 目录名**：unsloth 仓库 `engram/`、`MTP/` 下确切文件名未逐一核实（UNVERIFIED B7），脚本用 `find` 自动探测，失败时先 `hf download --dry-run` 看文件树。