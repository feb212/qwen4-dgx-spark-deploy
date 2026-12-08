# 未核实项清单（集中管理，正文不假装确定）

> 原则：凡是本仓库脚本/文档里出现的数字、版本、tag，要么有来源，要么列在这里。
> 「核实方法」都尽量给出可直接执行的命令。核实日期均为 2026-12-08，环境为 Windows 开发机（无 Spark）。

## A. 已核实（来源明确，可信）
| 事项 | 结论 | 来源 |
|---|---|---|
| GB10 CUDA 计算能力 | **CC 12.1 / sm_121** | docs.ollama.com/gpu 硬件支持表明确列出 `12.1 → GB10 (DGX Spark)`；NVIDIA dgx-spark-playbooks llama.cpp 构建用 `-DCMAKE_CUDA_ARCHITECTURES=121a-real`（排障文档写 `121`） |
| `nvidia/cuda:13.0.2-devel-ubuntu24.04` / `-runtime-` 有 arm64 | ✅ 存在 | Docker Hub API（hub.docker.com/v2/repositories/nvidia/cuda/tags/…）直查，2026-12-08 |
| Qwen4-35B-A3B FP8 在 DGX Spark 128GB 官方吞吐 | **43.08 tok/s decode**（vLLM，并发1，8192输出，ctx 1,048,576，driver 580.159.03 / CUDA 13.2.1，2026-12-04 测量） | `nvidia/local-ai-inference-recipes` 仓库 `docs/hardware/dgx-spark/`（⚠️ NVIDIA 对 performance.yaml 附「AI 辅助生成，需自行验证」免责声明） |
| llama.cpp `--moe-cache-mib` / `-ot` / `-ncmoe` / `-lzm` / `-lm` 存在 | ✅ 均真实存在 | ggml-org/llama.cpp `common/arg.cpp`（2026-12-08 拉取） |
| Ollama 在 Spark 上走 CUDA（非 CPU-only） | ✅ | docs.ollama.com/gpu；多个 CUDA 栈崩溃 issue 佐证 |
| NVFP4 GGUF：llama.cpp 已合并、Ollama 不支持 | ✅ | llama.cpp PR #19769（2026-12-11 合并）；ollama#16056（open） |
| `HF_HUB_DISABLE_XET=1`、hf-mirror、ModelScope CLI 用法 | ✅ | huggingface_hub 官方文档；hf-mirror.com 首页；modelscope.cn 官方文档 |
| SGLang 在 2×Spark TP2 实测 | 58.5 tok/s（社区） | sglang#36796 |
| FP4 KV 在 SM121 上劣化 | 比 fp8_e4m3 差 ~29% | sglang#36797 |
| **DGX OS 出厂版本** | **DGX OS 7.6.0**：Ubuntu 24.04 基座、ARM64 内核 7.0.0-1019、驱动 580.178.04、CUDA Toolkit 13.0.3、TensorRT 10.14.1；**64GB 版官方支持**（2026-10 Release Notes） | docs.nvidia.com/dgx 系统文档 + NVIDIA 开发者论坛 staff 帖 #364215 |
| **sm_121 最低 CUDA 版本** | **CUDA 12.9 起支持**（12.8 及更早无法编译 GB10） | CUDA 12.9.0 Release Notes（New Architectures 含 sm_121） |
| 官方 llama.cpp 构建参数 | `-DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CURL=ON -DGGML_RPC=ON -DCMAKE_CUDA_ARCHITECTURES=121a-real`（依赖 git clang cmake libcurl4-openssl-dev libssl-dev，GB10 上编译约 5~10 分钟）；llama.cpp CMake 会把 12x 自动重写为 12xa，故 `121` 与 `121a-real` 最终 SASS 相同 | NVIDIA dgx-spark-playbooks `nvidia/llama-cpp` playbook；llama.cpp `ggml/src/ggml-cuda/CMakeLists.txt` |
| **NGC 官方在 Spark 上使用的镜像** | `nvcr.io/nvidia/vllm:26.05-py3`（单机/双机 vLLM playbook 同款，另有 26.05.post1；交换机集群 playbook 用 26.02）、`nvcr.io/nvidia/pytorch:25.11-py3` / `26.05-py3`、`nvcr.io/tensorrt-llm/release:1.3.0rc13` | NVIDIA dgx-spark-playbooks 各 playbook 引用（tag 由官方 playbook 给出；manifest 本机未复现） |
| vLLM 26.05 统一内存已知问题 | 官方 release notes 明示 Spark/Jetson 类 UMA 会 OOM，建议调低 `--gpu-memory-utilization`（示例 0.7） | NGC vLLM 26.05 Release Notes |
| **PyTorch 官方 pip 轮子不含 sm_121** | aarch64 稳定轮子 kernel 表只到 12.0（PTX 12.0 仅 nightly）→ 源码 pip 装 vLLM/PyTorch 在 GB10 上不可靠，**NGC 容器是 NVIDIA 官方确认路线** | download.pytorch.org/whl 官方轮子兼容表 |
| ConnectX-7 与集群要件 | 2× QSFP @200Gb/s（Ethernet/RoCE 模式），每口 2×PCIe Gen5 ×4；netplan 两口须隔离子网（playbook `40-cx7.yaml`）；NCCL 需源码编译 v2.30.7-1，`NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"`；3 台环型需 `NCCL_IB_SUBNET_AWARE_ROUTING=1`+`NCCL_NET_PLUGIN=none`；批准线缆 Amphenol NJAAKK-N911 / Luxshare LMTQF022-SD-R | NVIDIA dgx-spark-playbooks（spark-clustering / connect-two-sparks / nccl playbook） |
| 多机 vLLM 最成熟路线 | **eugr/spark-vllm-docker**（社区高星、2026-12 活跃）——NVIDIA 官方 vLLM 集群 playbook 直接委托它；要求节点内存规格一致；2 台「可用但脆弱」，3~4 台仅指导文档 | NVIDIA dgx-spark-playbooks + eugr/spark-vllm-docker README |
| TensorRT-LLM Spark 支持状态 | **Beta，单机**；llama.cpp RPC 分布式为实验性 | NVIDIA dgx-spark-playbooks 成熟度标注 |
| llama.cpp CI 已跑在 GB10 | GB10 runner 进入 upstream CI | ggml-org/llama.cpp #32968 / #33113 |

## B. 未核实 / 需要在真机 Spark 上验证
| # | 事项 | 现状 | 核实方法 |
|---|---|---|---|
| B1 | ~~DGX OS 具体版本与默认驱动~~ | ✅ **已核实 → 见 A 节**（DGX OS 7.6.0 / 驱动 580.178.04 / CUDA 13.0.3） | 真机复核：`cat /etc/dgx-release; nvidia-smi; uname -m` |
| B2 | **13.0.2 容器工具链在 GB10 上构建 llama.cpp** | 最低 CUDA 已核实为 **12.9**（见 A 节）；但「用 `nvidia/cuda:13.0.2` 容器编译 → 到 Spark 上跑」这一组合未实测 | 在 Spark 上 `scripts/01` 或 `make build` 后 `llama-cli --version` + 冒烟 |
| B3 | ~~NGC vLLM 镜像可用 tag~~ | ✅ **已核实 → 见 A 节**（官方 playbook 用 `nvcr.io/nvidia/vllm:26.05-py3`）；manifest 复现与拉取（可能需 NGC API key）仍需真机 | `docker manifest inspect nvcr.io/nvidia/vllm:26.05-py3` |
| B4 | **`vllm/vllm-openai` 是否发 arm64** | 未核实。官方 playbook 单机的上游路线确实引用过 `vllm/vllm-openai:latest`，但 manifest 未复核。**本套件默认已改用 NGC `nvcr.io/nvidia/vllm:26.05-py3`** | `docker pull --platform linux/arm64 vllm/vllm-openai:latest` |
| B5 | **vLLM 单机 FP8 在 GB10 的完整参数组** | 脚本默认只带官方 recipe 公开确认过的参数（gpu-util 0.8、prefix/chunked prefill 等）；`--enforce-eager` 单机**不需要**（仅跨机 TP 需要，vllm#46253），但未在单机复现验证 | `scripts/04-serve-vllm.sh` 起服务 + `scripts/05-bench.sh`；对比开/关各参数 |
| B6 | **SGLang 跑 Qwen4-35B-A3B 是否已稳定** | 官方 cookbook 页存在（用户提供链接），但 GB10 专项验证情况、混合线性注意力稳定性细节未完全核实；NVIDIA playbook 提示**混合 mamba 模型前缀缓存不生效**（cached_tokens 恒 0） | 按 SGLang cookbook + `--attention-backend flashinfer --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.85` 实测 |
| B7 | **unsloth GGUF 仓库中 engram/MTP 目录的确切文件名** | 目录存在来自 unsloth 文档转述；具体文件名（如 `engram/*.gguf`、`MTP/*.gguf`）未逐一核实，脚本按 `find` 自动探测 | `hf download unsloth/Qwen4-35B-A3B-GGUF --repo-type model --dry-run` 或直接看仓库文件树 |
| B8 | **llama.cpp MTP 的确切加载方式**（`--spec-type draft-mtp` 是否需 `--model-draft` 指向 MTP 文件） | NVIDIA playbook 用 `-hf …-MTP-GGUF --spec-type draft-mtp --spec-draft-n-max 3`（draft 内嵌于同一 GGUF）；unsloth 单列 `MTP/` 目录，两者关系未实测 | 真机分别测试内嵌式与外挂 `MTP/` 文件；脚本已支持两种自动探测 |
| B9 | **llama.cpp 在 DGX Spark 上的 tok/s** | **未找到公开数据**（官方与社区均只有 vLLM/SGLang/Ollama 数字） | `scripts/05-bench.sh --label llamacpp-mtp{0,2}` |
| B10 | **RTX Spark 数据外推到 DGX Spark** | unsloth MTP 实测 62.8→84.9 tok/s 是 **RTX Spark**（不同产品线），仅趋势参考 | DGX Spark 实测后写进 README 的实测表 |
| B11 | ~~64GB OEM 版存在性与支持~~ | ✅ **官方已确认支持 64GB 版**（DGX OS 2026-10 Release Notes）；具体档位可用内存仍未实测 | `free -h` / `/proc/meminfo` |
| B12 | ~~双机 ConnectX 成熟度~~ | ✅ **已核实 → 见 A 节**（eugr/spark-vllm-docker 最成熟、NCCL 源码编译、netplan 隔离子网等）；端到端跑通仍需两台真机 | 按 README §10 步骤搭两台再测 |
| B13 | **Qwen 官方三份 recipe 页面内容**（SGLang/vLLM/TokenSpeed） | 链接由任务方提供，未逐页抓取核对 | 打开对应 URL 与 README「采样与推理参数」一节比对 |
| B14 | **ModelScope 上是否有 Qwen4-35B-A3B 镜像仓库** | 未核实；脚本 `--modelscope` 假设同名仓库存在，失败会给出明确报错 | `modelscope download --model Qwen/Qwen4-35B-A3B --include README.md` |
| B15 | **FP8 safetensors 官方仓库的确切权重体积** | 35B FP8 理论 ~35GB，但仓库实际大小（含 engram 是否在内）未核实 | `hf repo info Qwen/Qwen4-35B-A3B-FP8` 或页面文件列表 |
| B16 | **Open WebUI arm64 镜像在 Spark 上资源占用** | 未核实，仅按通用 arm64 镜像处理 | `docker compose --profile webui up` 后观察 |
| B17 | **NGC vllm 镜像的 entrypoint/CMD 行为** | 官方 playbook 以显式 `vllm serve …` 传参调用；本套件同样显式传参，但未在真机复现该镜像的入口行为 | `docker run --rm nvcr.io/nvidia/vllm:26.05-py3 vllm --version` |
| B18 | **sm_120 SASS 前向兼容跑在 sm_121** | 属推断（同 major 二进制兼容是 CUDA 文档惯例），未见官方对 GB10 的明确声明；不要依赖它省编译 | 反例验证：只用 sm_120 cubin 加载到 GB10 |
| B19 | **NGC 官方对 Spark 支持的容器清单** | 支持矩阵页 JS 渲染 + 需 NGC key（401），未能核对哪些容器官方承诺支持 GB10 | 申请 NGC key 后查 support matrix |
| B20 | **DGX Spark 集群互连带宽/吞吐实测** | **未找到官方公开数字**（200Gb/s 是 ConnectX-7 规格，非实测） | 两台真机 `ib_write_bw` / NCCL all-reduce bench |
| B21 | **llama.cpp 在 GB10 的已知 open bugs 对 Qwen4 的影响** | 社区报过 sm_121 相关 bug：nvcc -O3 MUL_MAT 误编译（#18331，已修）、262144 ctx 下 invalid argument（#27871，与本套件默认 ctx 同值！）、FA 偶发错误（#28112）、cublasGemmEx（#28377）等；对 Qwen4 混合注意力是否触发未测 | 遇 crash/乱码先升级 master 复测；对照 #27871 把 ctx 改 262143/196608 看是否绕开 |

## C. 已知冲突的数据（两说并存）
- **Nemotron-3.5-Lightning 吞吐**：NVIDIA 官方 144.1 tok/s vs 社区实测 67.9 tok/s（vllm#59770）。条件不同（内存规格、ctx、KV dtype、测试工具），两者都收录，不取单一结论。
- **CUDA graph**：上游对多 Spark 建议 `--enforce-eager`（vllm#46253），社区有补丁版可免（代价：另一些配置单流 -26%）。本仓库策略：单机不加，跨机加。