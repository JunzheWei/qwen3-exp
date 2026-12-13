# qwen3-exp — 高性能纯 C Qwen3 CPU 推理引擎

一个用纯 C11（仅依赖 `libc` / `libm` / `pthreads` + [cJSON](https://github.com/DaveGamble/cJSON)，**零第三方运行时依赖，无需 OpenMP/libomp**）从零实现的 Qwen3 系列 CPU 推理运行时，在无 GPU、无重型框架的前提下，让 ≤4B 的 Qwen3 模型在普通 CPU（尤其是 Apple Silicon）上跑出接近硬件内存带宽上限的流畅对话体验。

基于上游 [jakint0sh/qwen3-engine](https://github.com/jakint0sh/qwen3-engine) 深度重构与极致优化：在 **Apple M4（纯 CPU）** 上运行 **Qwen3-4B**，Decode 生成速度从 ~1.2–2.0 tok/s 提升至 **36–38.7 tok/s**（~90–95 GB/s 端到端有效带宽），TTFT（首字延迟）从 12–15 s 降至 **~210 ms**（Prefill 吞吐 ~120 tok/s），模型加载时间缩短至 **~11 s**，内存占用减半至 **~2.8 GB**。

> 📘 完整架构剖析、分阶段执行流程、KV Cache 在 Prefill/Decode 方向的内存读写机制、本地存储要求与未来演进路线详见：**[DESIGN.md](./DESIGN.md)**。第一次接触大模型的程序员，建议先看科普版 **[INFERENCE_GUIDE.md](./INFERENCE_GUIDE.md)**（含详细流程图）。

- 支持：官方 **Qwen3-4B** BF16 safetensors 检查点（其他 ≤4B 的 Qwen3 BF16 safetensors 模型亦兼容，注意聊天模板 token ID 为 Qwen3 标准配置）
- 平台：macOS（Apple Silicon 启用 ARMv8.2+ NEON `SDOT` / ARMv8.6 `I8MM` / `FP16` 内联汇编级 intrinsics）、Linux（ARM64 与 x86_64 均提供可移植回退路径）
- 内存：默认 `-c 2000` 上下文仅需约 **2.8 GB** 物理内存（4-bit 层权重 2.04 GB + 8-bit 词表/LM Head 0.41 GB + FP16 KV Cache 0.29 GB）

---

## 快速开始

### 1. 下载模型权重

假设已安装 Git LFS：

```bash
git clone https://huggingface.co/Qwen/Qwen3-4B
# 用完可删掉体积巨大的 .git 目录
```

将模型目录放到可执行文件同级或指定路径（需要 `config.json`、`tokenizer.json`、`model.safetensors` 或分片 `model-*.safetensors` + `model.safetensors.index.json`）。

### 2. 编译

```bash
make
```

`Makefile` 已去除对 OpenMP / Homebrew `libomp` 的依赖，直接基于系统原生 `cc` + `-lpthread -lm` 编译，并自动根据架构启用 `-mcpu=native`（ARM64）或 `-march=native`（x86_64）：

| 平台 / 架构 | 编译命令 | SIMD 加速路径 |
|---|---|---|
| macOS Apple Silicon (M1–M4) | `make` | NEON `SDOT`（Decode）+ `I8MM`（Prefill）+ 原生 `FP16` |
| Linux ARM64 | `make` | 自动按 CPU 特性启用 `SDOT`/`I8MM`/`FP16` 或标量回退 |
| Linux / macOS x86_64 | `make` | 自动 `-march=native` + 纯 C 多线程回退 |

### 3. 运行

```bash
./qwen3_engine_optimized ./Qwen3-4B
```

支持中英文 UTF-8 直接输入，加载约 11 秒后进入交互提示符 `>>>`。每次推理结束后，界面会自动打印 **TTFT、Prefill 速度、TPOT、Decode Token 速度与总耗时**：

```text
>>> 用两句话简要解释什么是大模型的KV Cache。
KV Cache 是一种用于加速大模型推理的技术，它存储了输入序列中已处理的键值对信息。通过重用这些缓存数据，可以减少重复计算，提高推理效率。
[Stats] TTFT: 210.33 ms (Prefill: 123.6 tok/s, 26 tok) | TPOT: 27.66 ms/tok | Speed: 36.15 tok/s (42 gen tok, total 1.37 s)
```

---

## 用法

```text
Usage: ./qwen3_engine_optimized [options] <model dir>

Options must come before the model dir

General options:
    -h  --help   - Show this text
    -c <int>     - Set context length in tokens        (默认 2000)
    -t <int>     - Set worker thread count             (默认 auto，Apple M4 自动选 6)

Sampler parameter overrides:
    -T <float>   - Set temperature                     (默认 0.7；设为 0 则贪婪 argmax)
    -P <float>   - Set top-p                           (默认 0.8)
    -p <float>   - Set min-p                           (默认 0)
    -k <int>     - Set top-k                           (默认 20)
    -r <float>   - Set repetition penalty multiplier   (默认 1.1)
    -w <int>     - Set repetition penalty window       (默认 128)
    -s <int>     - Set RNG seed (reproducible outputs)
```

聊天提示符内命令：

| 命令 | 说明 |
|---|---|
| `/clear` | 清空上下文重新开始 |
| `/free` | 显示上下文已用/总 token 空间 |
| `/dumpcx` | 打印当前上下文全部 token（调试用） |
| `/params` | 打印当前采样参数 |
| `Ctrl-K` | 生成中立即打断当前回答（保留已生成内容并显示统计） |
| `Ctrl-C` | 恢复终端状态并退出程序 |

> 每次提问自动拼接 ChatML 模板：`<|im_start|>user … <|im_end|>` + `<|im_start|>assistant`，并插入空 `<think>\n\n</think>\n\n` 关闭思考模式（如使用 Qwen3-Instruct-2507 可在 `main()` 中将 `prompt_chunks[3]` 置为 `NULL`）。

---

## 性能对比

测试环境：**Apple M4（4P + 6E 共 10 核，16 GB 统一内存，外接 SSD）**，模型：**Qwen3-4B**，参数：`-s 42 -c 2000`。

### 三代版本横向对比

| 评测项 | 上游原版 | 早期优化版（OpenMP 标量） | 当前深度优化版（NEON SDOT/I8MM + Pthread） | 相对早期版提升 |
|---|---|---|---|---|
| **模型加载时间** | ~90 s | 22.07 s | **11.05 s** | **2.0×**（相对上游 ~8.1×） |
| **内存占用（权重 + 2K KV）** | ~6.0 GB | ~6.0 GB | **~2.8 GB** | 降低 **>53%** |
| **Turn 1 TTFT**（29 prompt tok） | ~45 s | 15,102.2 ms | **462.69 ms** | **32.6×** |
| **Turn 2 TTFT**（26 prompt tok） | ~35 s | 12,473.9 ms | **218.26 ms**（119.1 tok/s） | **57.2×** |
| **Turn 3 中文 TTFT**（26 prompt tok） | — | — | **210.33 ms**（123.6 tok/s） | — |
| **Turn 1 TPOT / Decode 速度** | ~2000 ms (~0.5 tok/s) | ~829 ms (~1.2 tok/s) | **25.85 ms/tok（38.68 tok/s）** | **32.1×** |
| **Turn 2 TPOT / Decode 速度** | ~1500 ms (~0.7 tok/s) | ~500 ms (~2.0 tok/s) | **27.15 ms/tok（36.84 tok/s）** | **18.4×** |
| **Turn 3 中文 TPOT / Decode 速度** | — | — | **27.66 ms/tok（36.15 tok/s）** | — |
| **长 Prompt（91 tok，ctx=393）** | — | ~80 s（估算） | TTFT **871 ms**（104.5 tok/s），Decode **30.81 tok/s** | **~25×** |

> 带宽效率说明：当前每生成一个 Decode token 需读取 36 层 Q4_0（2.044 GB）+ Q8_0 LM Head（0.413 GB）≈ **2.457 GB**，在 25.85–27.66 ms/tok 下对应 **89–95 GB/s** 端到端有效内存带宽（含全部 RMSNorm、RoPE、Attention、SwiGLU、采样与同步开销），已达到 Apple M4 实测内存带宽峰值（~97 GB/s）的 **92%–98%**。

---

## 本次核心修改点总览

1. **量化格式与内存布局重设计（`q4_matrix` / `q8_matrix`）**
   - 36 层线性权重采用 **4-row-pair 交错 Q4_0**（每 32 权重 = 16B packed nibbles + 2B `__fp16` scale = 18B，64 字节 cacheline 对齐，16 级满范围 `[-8, +7]`），同一布局可零重排直供 `SDOT` GEMV 与 `I8MM` GEMM。
   - Tied `embedding_vectors` / `lm_head`（`151936 × 2560`）由 FP32（1.56 GB）改为 **4-row 交错 Q8_0**（0.41 GB），在保持几乎无损精度的同时将 LM Head 内存占用与带宽消耗削减 **3.76×**。
2. **ARM NEON `SDOT`（Decode）与 `I8MM`（Prefill）SIMD 微内核**
   - Decode 使用预复制激活 `block_q8_dup` + 2× 块展开 `vdotq_s32`（`SDOT`）GEMV；
   - Prefill 使用 `block_q8_pair` + `vmmlaq_s32`（`I8MM`）4×8 矩阵微内核，一次权重解包复用 8 个 token，大幅提升计算密度。
3. **批量分块 Prefill（Batched Prefill）并消除尾部重复前向**
   - 替换原有的逐 token 串行 prefill（读取整模权重 P 次）和退回重跑最后一个 prompt token 的 hack；改为按 `PREFILL_CHUNK = 64` 批量矩阵乘，并行执行 RMSNorm 与批量激活量化，直接用最后一个 prompt token 的隐状态进入 LM Head 采样首个输出 token。
4. **全链路算子融合（Operator Fusion）**
   - **QKV 融合**：单次线程池分发并行算完 Q/K/V；
   - **QK-Norm + RoPE + FP16 KV 写入 + GQA 注意力 + 在线量化融合**：合并为单次分发，消除层内串行 QK-Norm/RoPE 与独立量化趟；
   - **双路同读 Up + Gate + SwiGLU + 在线量化融合**：单趟读激活同时算 `up` 与 `gate`，就地 SwiGLU 并直接量化写入 `mlp_q8_dup`，省去 `mlp_buf` 读写；
   - **O-proj / Down-proj 融合残差累加**。
5. **低延迟持久 Work-Stealing 线程池（替代 OpenMP）**
   - 纯 POSIX `pthreads` + 原子动态分块窃取 + 混合自旋/条件变量休眠（推理时微秒级屏障，空等输入时 0% CPU），移除 `libomp` 依赖；
   - 自动探测 macOS 性能核/能效核拓扑（M4 默认 6 线程），并通过 `QOS_CLASS_USER_INTERACTIVE` 优先绑定性能核，新增 `-t <int>` 手动覆盖。
6. **连续 FP16 KV Cache + GQA 4× 复用 + 预计算 RoPE**
   - KV Cache 布局由 `[num_kv*head_dim, max_tokens]`（FP32，跨 8 KB 步长访存）改为连续 **`[num_kv, max_tokens, head_dim]`（FP16）**，内存减半、顺序流式预取友好；
   - 按 KV Head 分组做 GQA 注意力，每加载一次 K/V 向量同步服务 4 个 Q Head，**KV 读带宽降 4×**；
   - 启动时一次性预计算全部 `max_tokens` 的 RoPE `cos`/`sin` 表，彻底消除每 token 上千次 `malloc`/`powf`/`sinf`/`cosf`。
7. **`F_NOCACHE` 流式并行模型加载器**
   - 改用 `fcntl(fd, F_NOCACHE, 1)` + `F_RDAHEAD` + 32 MB 复用缓冲 `pread` 分块流式读取并并行量化 BF16 safetensors，避免 7.5 GB 原始文件污染 16 GB 主机页缓存而导致量化权重被压缩/换出。
8. **单趟 Top-K 采样、UI 实时指标与终端体验修复**
   - `sample_logits` 改为单趟 Top-K 扫描，并支持 `-T 0` 贪婪解码；
   - 每次推理结束使用 `CLOCK_MONOTONIC` 准确输出 **TTFT、Prefill 速度、TPOT、Decode Token 速度与总耗时**；
   - 修复 `handleCLI` 的 UTF-8 中文输入与终端回显、EOF 死循环及生成期间 `Ctrl-C` 退出；优化 `print_vocab_string` 解码表一次性初始化与 BPE 合并规则指数扩容。

---

## 文档与代码风格

- 详细系统架构、各阶段数据流、KV Cache P/D 读写分析、本地存储要求与未来优化方向见 **[DESIGN.md](./DESIGN.md)**。
- 代码遵循 Linux 内核风格（Tab 缩进、100 列宽度），由 `.clang-format` 约束：
  ```bash
  clang-format -i qwen3_engine.c
  ```

## 许可

MIT（见 `LICENSE`）。历史演进笔记见 `writeups/` 目录。
