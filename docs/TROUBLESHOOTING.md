# 故障排查（症状 → 原因 → 处置）

> 平台默认：NVIDIA DGX Spark（GB10，linux/arm64，DGX OS，统一内存）。
> 所有引用来源见文末与 [UNVERIFIED.md](UNVERIFIED.md)。
> 第 0 章来自**本仓库用户 2026-12-08 真机部署实录**（128GB gx10，Ubuntu 24.04.5，
> kernel 7.0.0-1025-nvidia，driver 580.178.04，Docker 29.6.2，RadixArk NVFP4 路线）。

## 0. 路线 B（RadixArk NVFP4 + vLLM）真机实测坑

### 0.1 ⚠️ 整机硬冻结：GPU_MEMORY_UTILIZATION 超过 ~0.68（红线，非 OOM）
- **症状**：`scripts/07` 或手改 util 后启动，机器**整机无响应**（不是进程 OOM，是系统级冻结），
  只能强制断电重启。128GB GB10 统一内存机器上复现过。
- **原因**：统一内存平台上 vLLM 的显存 profiling + KV 预分配把 CPU/GPU 共享内存吃穿，
  内核没有干净的 OOM-kill 路径，直接卡死。用户真机实测：**0.60 稳定，>0.68 触发冻结线**。
- **处置**：
  1. `RADIXARK_GPU_MEM_UTIL` 保持 **0.60**；`scripts/07` 已内置 **>0.68 拒绝启动**
     （`RADIXARK_UTIL_HARD_CAP` 可调红线，覆盖需 `ALLOW_HIGH_UTIL=1`）。
  2. 冻结重启后先 `sync; echo 3 > /proc/sys/vm/drop_caches`（或 `make` 里对应的 cache-drop）
     再重新拉起；`scripts/07` 每次启动前自动做（busybox 容器方式，参考仓库同款）。
  3. 不要靠 systemd `MemoryMax` 兜底——cgroup 限额在 UMA 上触发 OOM-kill 同样破坏推理状态。

### 0.2 首启 2–3 分钟无输出（CuTe-DSL sm_121a 内核编译）
- **症状**：容器启动后日志长时间停在编译/加载阶段，`/health` 迟迟不返回。
- **原因**：该 vLLM 镜像（0.1.dev26393+gf247de72b）的 Qwen4 sparse attention / MoE 走
  CuTe-DSL JIT，**首启要现场编译 sm_121a 内核**，2–3 分钟属正常（真机实录）。
- **处置**：等；`scripts/07` 默认健康等待 1800s（`RADIXARK_WAIT_TIMEOUT` 可调）。
  内核缓存挂在 `/root/.cache/vllm`（`RADIXARK_KERNEL_CACHE`），**持久化后重启不再重编译**；
  真机实录：内核缓存生效时整机重启到服务健康 **~3 分钟**。缓存目录被清则回到 2–3 分钟。

### 0.3 误下 113.7GB BF16 全量仓库（真机坑 #8）
- **症状**：磁盘暴涨 ~113GB，服务却起不来/极慢。
- **原因**：`hf download Qwen/Qwen4-35B-A3B` 是 **BF16 全量**（主干 35B + engram 20.5B +
  MTP 2B ≈ 56.8B 参数，113.7GB）——路线 B 根本不需要它；NVFP4 检查点（~44GB）**已内置 tokenizer**。
- **处置**：删掉 BF16 目录；改用 `scripts/02-download-model.sh --radixark`
  （已 pin revision：NVFP4 `7d83fac3...`，DFlash2 `cb9d9b21...`，勿改）。

### 0.4 重启后服务不再自启（RESTART=no 坑 → 三层持久化）
- **症状**：机器重启后 API 不响应；或容器被手动 `--restart=no` 起过一次后不再自拉起。
- **原因**：单靠一层（docker restart / systemd / 手工）都不保险。真机验证的组合：
  1. **容器层** `restart=unless-stopped`（崩溃/重启自动拉起）；
  2. **systemd 层** `qwen4-vllm-nvfp4.service`（`Restart=on-failure`，`RestartSec=60`，
     `ExecStartPre=wait-gpu.sh` 等 GPU 就绪，`TimeoutStartSec=1800`）；
  3. **脚本层** `scripts/07` 自带健康等待 + 同名容器幂等清理。
- **处置**：`sudo cp systemd/qwen4-vllm-nvfp4.service /etc/systemd/system/ &&
  sudo systemctl enable --now qwen4-vllm-nvfp4`（先按注释替换 `<DIR>` 与 `.env`）。
  真机实录：该组合下重启恢复 ~3 分钟（内核缓存生效时）。

### 0.5 driver / OS 版本组合
- **真机已验证可用**（2026-12-08 实录）：driver **580.178.04** + Ubuntu 24.04.5
  （kernel 7.0.0-1025-nvidia）+ CUDA-graph vLLM 全程稳定。
- 与 README §1 的 DGX OS 7.6.0（driver 580.178.04）一致——**580.x 是跑 CUDA graph vLLM
  的安全线**；「590.x 在 GB10 上有 CUDAGraph capture 死锁」仍是未经一手来源证实的传闻
  （UNVERIFIED B22），不要据此降级/升级驱动，除非你踩到了对应症状。
- **处置**：`nvidia-smi` 确认 driver ≥580；`scripts/07` 会在 driver 非 580.x 时打印警告（不拦截）。

### 0.6 路线 B 镜像/检查点在国内拉取
- vLLM 镜像 ~20GB+、NVFP4 检查点 ~44GB：GitHub 直连超时换 `https://ghfast.top/` 前缀；
  Docker Hub 配 `registry-mirrors` 或 dockerd HTTPS 代理；HF 用 `--mirror`（hf-mirror.com）。
- **containerd snapshotter 模式下镜像 blob 在 `/var/lib/containerd`**（与 `/var/lib/docker` 不同），
  排查磁盘占用别找错地方。
- **拉取中途勿打断**：大层中断后不续传，重来成本极高。
- DGX OS（24.04 基座）系统 pip 受 PEP 668 保护：`--break-system-packages` 或用 venv。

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
- **处置**：**单机不要**盲目加 `--enforce-eager`（官方单机 recipe 使用 CUDA graphs，playbook 编译配置为 `max_cudagraph_capture_size: 64`；有社区实测加它单流吞吐约 -26%）；**跨机 TP=2** 时加 `--enforce-eager`。
- 社区另流传「驱动 590.x 在 GB10 统一内存上有 CUDAGraph capture 死锁、跑 CUDA graph 必须 580.x」——**未找到一手来源**（且论坛有反例：vllm:26.04 镜像要求驱动 ≥595.58 compat），见 UNVERIFIED B22；不要据此主动降级驱动。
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
- **处置**：vLLM/SGLang 走 **NGC 容器**（`nvcr.io/nvidia/vllm:26.10.pre1-py3`，NVIDIA 官方 playbook 现 pin；64GB 线官方引用上游 `vllm/vllm-openai:v0.28.0`）；坚持 pip/源码则在 Spark 本机源码编译并设 `TORCH_CUDA_ARCH_LIST=12.1a`。

### 1.9 Triton 报 "unrecognized SM_121a architecture / Missing LLVM patches"
- **处置**：官方 vLLM playbook 的排障条目——用其提供补丁的 Triton 构建或直接用 NGC 镜像（内含已修版本）。

### 1.5 MoE/注意力报 DeepGEMM / SM100-only kernel 缺失
- **症状**：某些模型/后端在 GB10 上初始化失败，日志提到 DeepGEMM、DSA、MLA、SM100 门控。
- **原因**：不少新 kernel（DeepGEMM、trtllm-gen 系）只对 SM100（数据中心 Blackwell）编译，SM121 被排除（sglang#42364、#40286、vllm#43507 等）。
- **处置**：SGLang 用 `--attention-backend flashinfer`；vLLM 让自动选择生效（社区在 SM121 上验证过 `TRITON_ATTN`），不要手工强制 SM100-only 的 backend。
- **head_dim=256 特别注意**：sm_12x 上 **cuDNN SDPA 只支持 head_dim≤128**（pytorch#181379，open：白名单含 sm_121 但 head_dim 上限 128，仅 sm_90 放行 256），而 **Qwen4 全注意力层 head_dim=256**（官方 config.json 核实）——强制 cuDNN 后端会静默回退 MATH 变慢。NVIDIA 官方 playbook 启用 `--enable-flashinfer-autotune`，建议显式走 FlashInfer 系后端。

### 1.6 KV cache 用 FP4 反而变慢 / 结果错乱
- **症状**：`--kv-cache-dtype` 设成 fp4 后吞吐下降（SGLang #36797 实测比 fp8_e4m3 差约 29%）或输出异常。
- **原因**：SM121 上 FP4 KV 路径不成熟；上游 vLLM 的 NVFP4-KV 数学在 GB10 上有正确性问题（#44389 相关）。
- **处置**：KV cache 用 **fp8_e4m3**（SGLang：`--kv-cache-dtype fp8_e4m3`；llama.cpp：`-ctk f8_e4m3 -ctv f8_e4m3` 或 `q8_0`）。

## 1A. 症状：不报错但输出乱码 / 退化（sm_121 静默故障族）

> **共性特征**：服务正常启动、HTTP 200、无异常栈，但输出全 `?`、字符漂移/乱码、复读，
> 或 decode 退化到 1~15 tok/s。**每次在 GB10 上部署新版本，务必跑一次已知 prompt 的
> 冒烟对比（`scripts/06-healthcheck.sh` / `05-bench.sh`），不要只看服务活着。**
> 以下 issue 编号/标题/状态均已于 2026-12-08 通过 GitHub API 逐一核实。

| 项目 | Issue | 状态 | 症状/要点 | 处置 |
|---|---|---|---|---|
| llama.cpp | ggml-org/llama.cpp#23010 | closed | 为 sm_120 构建的 GB10 二进制输出全 `?`（MoE Q4_K_M） | 用 `121a-real` 重新构建，不复用 sm_120 产物 |
| llama.cpp | #28132 | closed | sm_121 GB10 **确定性字符损坏**，与量化档/构建方式无关 | 升级到含修复的 master |
| llama.cpp | #18331 | closed | nvcc `-O3` 对 sm_121 MUL_MAT **误编译** → 崩溃/错误结果 | 升级 master；必要时降优化级验证归因 |
| llama.cpp | #28377 | closed | `cublasGemmEx` 数据相关 internal failure | 加 `-ub 256` 可绕开（issue 记录的 workaround） |
| llama.cpp | #28112 | closed | flash-attention MMA `cudaFuncSetAttribute` 偶发失败（GB10 Windows arm64） | 升级；Linux 上如遇同类可 `-fa off` 对照 |
| vLLM | vllm-project/vllm#43906 | open | MXFP8 MoE 在 SM_121 **永远回退 MARLIN**（门控只认 family(100)）→ 比预期慢 | 避免 MXFP8 权重；用 FP8/BF16 |
| vLLM | #54125 | open | DeepGEMM 支持检查放行整个 120 家族 → sm_121 上 fault | 确保禁用 DeepGEMM 路径的修复版；报错时关该后端 |
| vLLM | #43507 | open | CUTLASS MoE FP8 在 SM_120/121 不可用 | 换 Fused-MoE 后端（Triton/Marlin） |
| vLLM | #61007 | open | `FlashInferFP8ScaledMMLinearKernel` 走 cuDNN FP8 GEMM **挂死** | 改用 `CutlassFP8ScaledMMLinearKernel` 可避开 |
| TensorRT-LLM | NVIDIA/TensorRT-LLM#17126 | open | Python 路径把 SM121 排除在 SM120 FP8 block-scale 分支外，而 C++ `getSMVersion()` 又把 121 **别名成 120** → 行为分裂 | 遇 FP8 block-scale 异常优先怀疑此条；跟进修复 |

**通用排查顺序**：① 升级框架到最新 master/最新 NGC tag 复测 → ② 换量化档对照（排除数据相关 bug）
→ ③ 换后端/内核（FA on/off、FlashInfer vs Cutlass）→ ④ 检查构建架构标志（121a vs 120）
→ ⑤ 检查 cuBLAS 版本（见 1.11）。

### 1.11 cuBLAS 官方已知缺陷（CUDA Release Notes Known Issues，按版本 pin）
以下均为一手来源（CUDA Toolkit Release Notes Known Issues 原文，核实于 2026-12-08，
当前页面为 CUDA 13.5 Update 1），**全部命中 CC 12.0/12.1（含 GB10）**：

| cuBLAS 版本 / 引入于 | 缺陷 | 内部编号 |
|---|---|---|
| 13.1.0 / CUDA 13.0 Update 2 | strided-batched GEMM broadcast **越界读**（CC 12.0/12.1） | [6040940] [5996751] |
| 13.6.0 / CUDA 13.3 Update 1 | GEMV 转置 + beta≠0 且非累加维 >3,145,680 时**结果错误**（CC 12.0/12.1） | [CUB-10445] |
| 13.5.1 / CUDA 13.3 | GEMV 返回 `NOT_SUPPORTED`（CC 12.0/12.1） | — |
| 13.0 Update 2 | PDL GEMM 在 `cudaGridDependencySynchronize()` 之前使用 alpha/beta 结果错误（10.x/12.x） | [CUB-10409] |

- **处置**：遇到「数值偶发错误/矩阵乘可疑」时，把 `nvcc --version` 与
  `dpkg -l | grep cublas` 记入复现报告；换用一个已验证的 Toolkit 版本并固定它
  （本套件 Dockerfile 的 `13.0.2` 早于上表 13.1.0 的越界读问题引入版本）。
  不要盲目追最新 Toolkit。

## 2. arm64 镜像与容器

### 2.1 `docker pull` vLLM 镜像在 Spark 上找不到匹配平台
- **症状**：`no matching manifest for linux/arm64/v8`。
- **原因**：并非所有上游镜像/所有 tag 都发 arm64。上游 `vllm/vllm-openai` **有** arm64（NVIDIA 官方 64GB playbook 即引用 `vllm/vllm-openai:v0.28.0`，2026-12-08 核实），但 `:latest` 等其它 tag 未逐一核实。
- **处置**：128GB 用官方 playbook 现 pin 的 NGC `nvcr.io/nvidia/vllm:26.10.pre1-py3`（拉取可能需 NGC API key；早期 tag 回退 `26.05-py3`）；64GB 用官方 playbook 引用的上游 `vllm/vllm-openai:v0.28.0`；b12x/FP4 线用 `eugr/spark-vllm-b12x:nightly-20261015`、Nemotron 线 `eugr/spark-vllm:nightly-20261016`；或本仓库 Dockerfile 自建（基础镜像 `nvidia/cuda:13.0.2-devel-ubuntu24.04` 的 arm64 变体已于 2026-12-08 在 Docker Hub API 核实存在）。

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

### 4.3 换 tokenizer 后结果异常 / token 计数对不上
- **原因**：官方推荐 reference tokenizer（依赖 `tiktoken`，`trust_remote_code=True`）；`tokenizer-compat/` 里的 jinja chat template 仅向后兼容，**token id 可能不同**（官方实现区分 control/regular token id，jinja 模板不保证一致）。社区 GGUF 若经 jinja 模板转换，token 计数与模板行为都可能与官方偏差。
- **处置**：vLLM/SGLang 路线务必 `--trust-remote-code`；不要混用 tokenizer-compat 模板与 reference 权重；下载社区 GGUF 时优先选注明使用 reference tokenizer 的转换版本。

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
- **NGC 镜像缺 ray**（多机场景）：NVIDIA 官方 NCCL playbook 用 sed 补丁绕过镜像内 ray 缺失问题（已在 playbook 源码核实），自行部署多机时注意。
- **engram 目录名**：unsloth 仓库 `engram/`、`MTP/` 下确切文件名未逐一核实（UNVERIFIED B7），脚本用 `find` 自动探测，失败时先 `hf download --dry-run` 看文件树。