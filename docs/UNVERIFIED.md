# 未核实项清单（集中管理，正文不假装确定）

> 原则：凡是本仓库脚本/文档里出现的数字、版本、tag，要么有来源，要么列在这里。
> 「核实方法」都尽量给出可直接执行的命令。核实日期均为 2026-12-08，环境为 Windows 开发机（无 Spark）。

## A. 已核实（来源明确，可信）
| 事项 | 结论 | 来源 |
|---|---|---|
| GB10 CUDA 计算能力 | **CC 12.1 / sm_121**（交叉印证口径：CUDA Release Notes 全文 **0 次**出现 "GB10"，"sm_121" 仅 1 次且是 DriveOS 语境；结论由多来源交叉印证） | developer.nvidia.com/cuda/gpus 计算能力表；docs.ollama.com/gpu 明确列 `12.1 → GB10 (DGX Spark)`；NVIDIA dgx-spark-playbooks llama.cpp 构建用 `-DCMAKE_CUDA_ARCHITECTURES=121a-real`；nvcc 文档列有 compute_121/121a/121f |
| sm_121 / 121a / 121f 语义 | nvcc 文档原文：`PTX for .target sm_XYf can be compiled to GPU targets sm_XZ, sm_XZf, sm_XZa where Z >= Y and sm_XY and sm_XZ belong in same family. PTX with .target sm_XYa can only be compiled to GPU target sm_XYa.`（即 121f 前向兼容**同家族 ≥121**，120f 不含 121；121a 只服务 121）。「FP4/tcgen05 类指令需要 a 变体」属推断，见 B32 | CUDA NVCC Command Options 文档（2026-12-08 抓取）；llama.cpp CMake 会把 12x 重写为 12xa，故 121 与 121a-real 最终 SASS 相同 |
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
| **NGC 官方在 Spark 上使用的镜像** | vLLM 128GB 线现 pin **`nvcr.io/nvidia/vllm:26.10.pre1-py3`**（playbook README 与 128GB 同步脚本一致引用；**26.05 为早期 tag**，部分 playbook 仍见 26.05/26.02）；**64GB 官方线直接用上游 `vllm/vllm-openai:v0.28.0`**；128GB Flash-Next/b12x 线 `eugr/spark-vllm-b12x:nightly-20261015`；64GB Nemotron 线 `eugr/spark-vllm:nightly-20261016`；PyTorch `nvcr.io/nvidia/pytorch:25.11-py3`/`26.05-py3`；**TensorRT-LLM `nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc13`（单机）/ `1.3.0rc5`（多机）** | NVIDIA dgx-spark-playbooks `nvidia/playbook-vllm`（README 镜像表 + assets/sync-*.sh）与 `playbook-tensorrt-llm`（2026-12-08 抓取） |
| 官方单机 vLLM playbook 参数组 | `--async-scheduling --max-num-seqs 8 --enable-flashinfer-autotune --kv-cache-dtype fp8` + `--compilation-config`（`max_cudagraph_capture_size: 64`，无 enforce-eager）；docker 侧 `--network host --shm-size=16g --ulimit memlock=-1`；util 实测 0.60（NGC 27B 线）/0.8（64GB、b12x 线） | dgx-spark-playbooks `nvidia/playbook-vllm/assets/sync-*.sh` |
| **Qwen4 全注意力层 head_dim=256** | config.json `head_dim: 256`（HF 官方仓库直接下载核实） | huggingface.co `Qwen/Qwen4-35B-A3B/raw/main/config.json` |
| **cuDNN SDPA head_dim≤128 于 sm_12x** | vLLM/PyTorch 侧 cuDNN attention 在 sm_120/121 上 head_dim 上限 128（白名单含 sm_121 但仅 sm_90 放行 256，`sdp_utils.cpp`）——与上条组合即「Qwen4 在 Spark 别用 cuDNN 后端」的直接依据 | pytorch/pytorch#181379（open，2026-12-08 核实；协调者最初给的 #176426 为**错误编号**） |
| cuBLAS 官方已知缺陷（CC 12.0/12.1） | strided-batched 越界读 [6040940]（13.1.0 引入）、GEMV 转置结果错 [CUB-10445]（13.6.0 引入）、GEMV NOT_SUPPORTED（13.5.1）、PDL alpha/beta [CUB-10409]（13.1.0 引入）——原文见 CUDA Toolkit Release Notes Known Issues | CUDA Toolkit Release Notes（当前页 = 13.5 Update 1，2026-12-08 抓取）；详见 TROUBLESHOOTING 1.11 |
| DGX Spark 官方 tok/s 补充 | Qwen3.8-Flash-Next FP4（b12x 线, vLLM）**37.77 decode tok/s**（decode_tokens_per_second_mean=37.77019…，aiperf，并发 1） | nvidia.github.io/local-ai-inference-recipes 的 dgx-spark 页内嵌结果 JSON（2026-12-08 抓取） |
| 官方 llama.cpp playbook 细节 | 构建 `-DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CURL=ON -DGGML_RPC=ON -DCMAKE_CUDA_ARCHITECTURES=121a-real`；MTP 示例 `--spec-type draft-mtp --spec-draft-n-max 3`（llama.cpp 默认值即 3；unsloth 推荐 2）；`--chat-template-kwargs '{"preserve_thinking": true}'` | NVIDIA dgx-spark-playbooks `nvidia/llama-cpp` playbook |
| 集群直连规模 | 官方 playbook 明确记录 **2/3/4 台直连环均无需交换机**；交换机为可选（MikroTik CRS804/CRS812 指引）；线缆 QSFP112 DAC、Ethernet 模式；ConnectX-7 跑 Ethernet/RoCE 非原生 IB | dgx-spark-playbooks spark-clustering / connect-two-sparks（2026-12-08 抓取） |
| vLLM 26.05 统一内存已知问题 | 官方 release notes 明示 Spark/Jetson 类 UMA 会 OOM，建议调低 `--gpu-memory-utilization`（示例 0.7） | NGC vLLM 26.05 Release Notes |
| **PyTorch 官方 pip 轮子不含 sm_121** | aarch64 稳定轮子 kernel 表只到 12.0（PTX 12.0 仅 nightly）→ 源码 pip 装 vLLM/PyTorch 在 GB10 上不可靠，**NGC 容器是 NVIDIA 官方确认路线** | download.pytorch.org/whl 官方轮子兼容表 |
| ConnectX-7 与集群要件 | 2× QSFP @200Gb/s（Ethernet/RoCE 模式），每口 2×PCIe Gen5 ×4；netplan 两口须隔离子网（playbook `40-cx7.yaml`）；NCCL 需源码编译 v2.30.7-1，`NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"`；3 台环型需 `NCCL_IB_SUBNET_AWARE_ROUTING=1`+`NCCL_NET_PLUGIN=none`；批准线缆 Amphenol NJAAKK-N911 / Luxshare LMTQF022-SD-R | NVIDIA dgx-spark-playbooks（spark-clustering / connect-two-sparks / nccl playbook） |
| 多机 vLLM 最成熟路线 | **eugr/spark-vllm-docker**（社区高星、2026-12 活跃）——NVIDIA 官方 vLLM 集群 playbook 直接委托它；要求节点内存规格一致；2 台「可用但脆弱」，3~4 台仅指导文档 | NVIDIA dgx-spark-playbooks + eugr/spark-vllm-docker README |
| TensorRT-LLM Spark 支持状态 | 官方 playbook 存在且**支持多机**（`release:1.3.0rc5`，235B-A22B 双 Spark 示例）；**验证模型矩阵止于 Qwen3/Qwen3.6 系列，不含 Qwen4**；无公开 tok/s；playbook 无「Beta」字样；llama.cpp RPC 分布式为实验性 | NVIDIA dgx-spark-playbooks `playbook-tensorrt-llm`（2026-12-08 抓取） |
| llama.cpp CI 已跑在 GB10 | GB10 runner 进入 upstream CI | ggml-org/llama.cpp #32968 / #33113 |
| **路线 B：RadixArk NVFP4 检查点** | `RadixArk/Qwen4-35B-A3B-NVFP4` @ `7d83fac3c8f038eebf69d6373e332853fb5001a7`（~44GB，11 分片，**tokenizer 内置**）；drafter `RadixArk/Qwen4-35B-A3B-Dflash2` @ `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`（~0.8GB）。检查点实际装载 **~56.8B 参数**（主干 35B + engram 20.5B + MTP 2B）；BF16 全量 `Qwen/Qwen4-35B-A3B` = **113.7GB（路线 B 勿下，真机坑 #8）** | 参考仓库 prestonlogan/Qwen4-35B-Single-DGX-Spark v1.7.0 + 本仓库用户 2026-12-08 部署实录（两者一致） |
| **路线 B：真机已验证的启动组合** | `vllm serve <NVFP4> --dtype bfloat16 --kv-cache-dtype auto --attention-config.indexer_kv_dtype bf16 --engram-config '{"disk_offload":true}' --disable-flashinfer-autotune --enable-prefix-caching --moe-backend marlin --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 --quantization-config <目标层 JSON>`；镜像 `vllm/vllm-openai:qwen4-arm64-cu132`（arm64，CUDA 13.2，vLLM 0.1.dev26393+gf247de72b，PyTorch 2.14.0+cu132，FlashInfer 0.7.6）。**KV 必须 BF16**：NVFP4 KV 需 CAKE QSA kernel，该镜像未给 sm_121a 构建 | 参考仓库 v1.7.0 `tools/serve.sh`（逐行核对）+ 用户真机实录（gx10-3428 运行同一组合成功） |
| **路线 B：真机红线与恢复** | `--gpu-memory-utilization` **0.60 稳定，>0.68 整机硬冻结**（非 OOM，真机实测；参考仓库 start.sh 同样拒绝 >0.68，需 `ALLOW_HIGH_UTIL=1` 覆盖）；首启 CuTe-DSL sm_121a 编译 2–3 分钟属正常；内核缓存持久化后整机重启到健康 **~3 分钟**（真机实测）；验证环境：Ubuntu 24.04.5，kernel 7.0.0-1025-nvidia，driver 580.178.04，Docker 29.6.2（containerd snapshotter） | 本仓库用户 2026-12-08 部署实录（一手） |
| **路线 B：性能（区分来源）** | 用户真机（DFlash2 k=3 栈，代码生成 512 token）：**142.9 tok/s**，功能自检 9/9；参考仓库社区基准（agent/代码/散文，tok/s）：标准 vLLM 档 **103.3/109.1/91.6**，fast 档（DFlash2）**149.2/203.9/129.0**，8 并发标准档聚合 288.4，v1.0.0 最小配置 32.8/33.3/33.5（说明配方参数影响巨大）。262,144 ctx 下 KV 可容 **~1.85M token**（真机口径） | 142.9/9/9/1.85M：用户真机实录；其余：prestonlogan 仓库 v1.7.0 README 基准表（社区真机，非 NVIDIA 官方） |

## B. 未核实 / 需要在真机 Spark 上验证
| # | 事项 | 现状 | 核实方法 |
|---|---|---|---|
| B1 | ~~DGX OS 具体版本与默认驱动~~ | ✅ **已核实 → 见 A 节**（DGX OS 7.6.0 / 驱动 580.178.04 / CUDA 13.0.3） | 真机复核：`cat /etc/dgx-release; nvidia-smi; uname -m` |
| B2 | **13.0.2 容器工具链在 GB10 上构建 llama.cpp** | 最低 CUDA 已核实为 **12.9**（见 A 节）；但「用 `nvidia/cuda:13.0.2` 容器编译 → 到 Spark 上跑」这一组合未实测 | 在 Spark 上 `scripts/01` 或 `make build` 后 `llama-cli --version` + 冒烟 |
| B3 | ~~NGC vLLM 镜像可用 tag~~ | ✅ **已核实 → 见 A 节**（官方 playbook 现 pin `nvcr.io/nvidia/vllm:26.10.pre1-py3`，早期 tag 26.05-py3）；manifest 复现与拉取（可能需 NGC API key）仍需真机 | `docker manifest inspect nvcr.io/nvidia/vllm:26.10.pre1-py3` |
| B4 | ~~`vllm/vllm-openai` 是否发 arm64~~ | ✅ **已解决**：NVIDIA 官方 64GB recipe 即直接引用上游 **`vllm/vllm-openai:v0.28.0`**（见 A 节镜像表）；`:latest` 等其它 tag 的 manifest 未复核 | `docker pull --platform linux/arm64 vllm/vllm-openai:v0.28.0` |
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
| B17 | **NGC vllm 镜像的 entrypoint/CMD 行为** | 官方 playbook 以显式 `vllm serve …` 传参调用（并加 `--entrypoint ""`）；本套件同样显式传参，但未在真机复现该镜像的入口行为 | `docker run --rm --entrypoint "" nvcr.io/nvidia/vllm:26.10.pre1-py3 vllm --version` |
| B18 | **sm_120 SASS 前向兼容跑在 sm_121** | 属推断（同 major 二进制兼容是 CUDA 文档惯例），未见官方对 GB10 的明确声明；不要依赖它省编译 | 反例验证：只用 sm_120 cubin 加载到 GB10 |
| B19 | **NGC 官方对 Spark 支持的容器清单** | 支持矩阵页 JS 渲染 + 需 NGC key（401），未能核对哪些容器官方承诺支持 GB10 | 申请 NGC key 后查 support matrix |
| B20 | **DGX Spark 集群互连带宽/吞吐实测** | **未找到官方公开数字**（200Gb/s 是 ConnectX-7 规格，非实测） | 两台真机 `ib_write_bw` / NCCL all-reduce bench |
| B21 | **llama.cpp 在 GB10 的已知 open bugs 对 Qwen4 的影响** | 社区报过 sm_121 相关 bug：nvcc -O3 MUL_MAT 误编译（#18331，已修）、262144 ctx 下 invalid argument（#27871，与本套件默认 ctx 同值！）、FA 偶发错误（#28112）、cublasGemmEx（#28377）等；对 Qwen4 混合注意力是否触发未测。**静默故障族全表见 TROUBLESHOOTING 1A** | 遇 crash/乱码先升级 master 复测；对照 #27871 把 ctx 改 262143/196608 看是否绕开 |
| B22 | **驱动 590.x 在 GB10 上 CUDAGraph capture 死锁、需回退 580.x** | **590.x 死锁说法仍无一手来源（存疑）**；但「580.x 是安全线」获得**真机正证**：本仓库用户 2026-12-08 部署实录（gx10-3428，driver **580.178.04**，CUDA-graph vLLM + CuTe-DSL 内核，重启恢复实测）全程稳定。与 DGX OS 7.6.0 出厂驱动一致 | 论坛搜 `590 CUDA graph hang DGX Spark`；真机分别在 580/590+ 上跑 `--compilation-config` CUDA graphs 复现 |
| B23 | **vLLM `cudagraph_mode: FULL_AND_PIECEWISE` + `--max-cudagraph-capture-size 48`** | **存疑**：官方 playbook 实际值是 `max_cudagraph_capture_size: 64`；`FULL_AND_PIECEWISE` 字符串在官方文件中未出现 | 真机对照 vLLM 0.11+ `CompilationConfig` 文档试两种配置跑 05-bench |
| B24 | **DGX OS 7.4.x 引入多 Spark 性能回退、2026-02 修复、集群必须 7.6.0** | **存疑**（协调者转述）：论坛与官方文档检索未找到一手来源 | `cat /etc/dgx-release` + 论坛搜 `DGX OS 7.4 multi spark regression` |
| B25 | **「NCCL 2.30u1 才修好 3-Spark ring」** | **存疑**：官方 NCCL playbook 实际 pin 的是 **v2.30.7-1** 源码构建，未提及 2.30u1 | 按 A 节 NCCL 条目在 3 台真机跑 all-reduce 验证 |
| B26 | **「集群节点数建议 2 的幂」** | **存疑**：官方 playbook 支持 2/3/4 台直连环，未给出「2 的幂」建议 | 3 台真机环 vs 4 台直连环对比 NCCL busbw |
| B27 | **llama.cpp 比 Ollama 快 30~43%（gpt-oss-20b 83.4 vs 58.3；gpt-oss-120b 58.7 vs 41.1）；Qwen3-Coder-30B-A3B Q8_0 llama.cpp decode 30.21 / prefill 2986.97 tok/s** | **存疑**（协调者转述）：数字不在 NVIDIA 官方 recipes 站；声称出自 docs.unsloth.ai DGX Spark 指南，但该页静态 HTML 中未匹配到这些数字（JS 渲染内容抓不到） | 浏览器打开 docs.unsloth.ai/bases/unsloth-dgx-spark-guide 人工核对表格；或真机 `05-bench.sh` 自测两框架 |
| B28 | **llama.cpp 推荐参数 `-ngl 99 -fa 1 -b 2048 -ub 2048 --no-mmap` 与 vLLM `--no-ray`** | **存疑**（协调者转述）：官方 llama.cpp playbook 未出现该参数组（其构建命令已核实，见 A 节）；`--no-ray` 未在官方 vLLM playbook 出现。注意 `--no-mmap` 与 engram 落 SSD 策略冲突，采纳前先测 | 真机 05-bench 开/关对照；查 eugr 仓库脚本出处 |
| B29 | **「4 台 Spark 必须 200GbE QSFP56-DD RoCE v2 交换机」** | **不成立**：官方 playbook 明确 2/3/4 台直连环无需交换机（见 A 节）；交换机为可选项 | 见 spark-clustering playbook 拓扑图 |
| B30 | **TRT-LLM 镜像 `nvcr.io/nvidia/tensorrt-llm/release:spark-single-gpu-dev`** | **未找到**（协调者转述）：官方 Spark TRT playbook 实际引用 `release:1.3.0rc13`（单机）/`1.3.0rc5`（多机）；该 dev tag 在 nvcr 与文档均未检索到 | `curl -s https://api.ngc.nvidia.com/v2/repos/nvidia/tensorrt-llm/release/tags/spark-single-gpu-dev` |
| B31 | **b12x PLE 落盘方案用于 Qwen4 engram** | 官方 playbook b12x 线确用 `-e VLLM_PLE_TABLE_MEMORY=disk -e B12X_DISK_BACKEND=io_uring -e CUTE_DSL_ARCH=sm_121a`（已核实）；但其面向 Qwen3.8-Flash-Next 的 PLE 层，**对 Qwen4 engram 的适用性未验证**。**注意：已有真机验证的替代机制**——RadixArk 配方的 `--engram-config '{"disk_offload":true}'`（见 A 节，用户 2026-12-08 真机可用），两者机制不同，勿混用 | 真机以 b12x 镜像起 Qwen4 FP8 试该 env；失败则维持 llama.cpp engram-SSD 路线 |
| B32 | **「sm_121 上注意力后端只有 FlashInfer」/「FP4 指令需要 sm_121a」** | **部分成立/推断**：cuDNN SDPA head_dim≤128 已实证（A 节 pytorch#181379），FlashAttention/FlashMLA「不存在于 sm_121」无单一直接来源（vllm#61007 表明 FlashInfer 系可用但另有挂死 bug）；「FP4 需 a 变体」由 nvcc 家族规则+tcgen05 属 arch-specific 指令推断 | 真机 `vllm --attention-backend` 逐一试 cudnn/flashinfer/triton 并记录；`cuobjdump --list-elf` 检查 FP4 kernel 的 target |
| B33 | **`scripts/07 --spec mtp` 模式** | 参考仓库提供 MTP JSON（`{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"fp8"}`），但用户真机验证的是 **DFlash2 k=3** 栈（142.9 tok/s）；**MTP 投机模式未在任何真机上验证过**，07 脚本默认 `off` | 真机 `scripts/07-serve-vllm-nvfp4.sh --spec mtp` + `05-bench.sh --label mtp` 对照 off 基线 |
| B34 | **RadixArk 镜像 digest 的独立复核** | digest `sha256:d835af2c...` 转录自参考仓库 v1.7.0（用户真机按同配方运行成功，但 digest 本身未在本仓库侧独立重拉比对） | Spark 上 `docker pull vllm/vllm-openai:qwen4-arm64-cu132@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67 && docker image inspect --format '{{index .RepoDigests 0}}' vllm/vllm-openai:qwen4-arm64-cu132` 比对 |

## C. 已知冲突的数据（两说并存）
- **Nemotron-3.5-Lightning 吞吐**：NVIDIA 官方 144.1 tok/s vs 社区实测 67.9 tok/s（vllm#59770）。条件不同（内存规格、ctx、KV dtype、测试工具），两者都收录，不取单一结论。
- **CUDA graph**：上游对多 Spark 建议 `--enforce-eager`（vllm#46253），社区有补丁版可免（代价：另一些配置单流 -26%）。官方单机 playbook 则直接跑 CUDA graphs（`max_cudagraph_capture_size: 64`，无 enforce-eager）。本仓库策略：单机不加，跨机加。
- **vLLM 镜像 tag**：playbook 现 pin 26.10.pre1-py3，部分页面/脚本仍残留 26.05/26.02 早期 tag；官方 eugr 社区镜像 nightly tag 带日期、会滚动。以 A 节镜像表为准。