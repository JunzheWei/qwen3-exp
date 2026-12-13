# qwen3-engine 系统设计文档（CPU 高性能推理架构）

本文档系统阐述 `qwen3_engine.c` 的整体架构设计、完整推理生命周期中每个阶段的具体工作、**KV Cache 在 Prefill（P）与 Decode（D）两个方向的内存布局与读写机制**、**对本地存储与内存子系统的要求**，以及面向更高吞吐与更长上下文的**未来演进优化建议**。

全文以 **Qwen3-4B**（`num_layers=36`，`hidden_dim=2560`，`head_dim=128`，`num_q=32`，`num_kv=8`，`gqa=4`，`mlp_dim=9728`，`vocab_size=151936`，`tie_word_embeddings=true`）在 **Apple M4（4P+6E，16 GB 统一内存）** 上的实测参数为基准进行定量剖析。

> 面向“会 C、但没接触过大模型”的读者，有一份科普版说明：**[INFERENCE_GUIDE.md](./INFERENCE_GUIDE.md)**——用打比方的方式讲清推理在干什么、每个 token 怎么流经 36 层、KV Cache 与量化如何工作，并附详细流程图。本文则面向要改代码、做性能优化的读者。

---

## 1. 总体架构与核心数据结构

引擎采用单文件纯 C11 实现（`qwen3_engine.c` + `cJSON.c`），仅依赖 `libc`、`libm`、`libpthread`，核心划分为五大子系统：

```mermaid
flowchart TD
    A["本地存储\nconfig.json / tokenizer.json\nBF16 safetensors (7.5 GB)"] --> B["流式并行加载器\nF_NOCACHE + pread (32 MB缓冲)\n并行量化 BF16 -> Q4_0 / Q8_0"]
    B --> C["模型权重 (2.46 GB)\n36层 Q4_0 (2.04 GB)\nTied Embed/LM Head Q8_0 (0.41 GB)"]
    A --> D["BPE 分词器\nByte->Token表 + Merge Rules"]
    E["持久 Work-Stealing 线程池\nPOSIX pthreads + 自旋/休眠屏障\n异构核感知 (M4: 6线程)"] --> F["推理工作区 inf_workspace\nFP16 KV Cache / RoPE 表\nPrefill Batch 缓冲 / Decode 缓冲"]
    C --> F
    D --> G["P 阶段: Batched Prefill\nI8MM 4x8 GEMM + Causal GQA"]
    F --> G
    G --> H["D 阶段: Autoregressive Decode\nSDOT GEMV + 融合算子 + GQA"]
    H --> I["单趟 Top-K/P 采样器\n+ 终端 UTF-8 流式输出\n+ TTFT / TPOT / Speed 统计"]
```

### 1.1 权重与激活的硬件对齐布局

CPU 推理的第一原则是：**消除运行时数据重排（shuffle）与非对齐访存，最大化有效内存带宽与 SIMD 指令吞吐**。

1. **`q4_matrix`（36 层所有线性权重：Q/K/V/O/Up/Gate/Down）**
   - 分组大小 `Q_GROUP_SIZE = 32`，采用对称/满范围 4-bit 量化（16 级 `[-8, +7]`，存储为无符号 nibble `[0, 15]`，解码 `q - 8`），`scale` 使用原生 `__fp16`（2 字节）。
   - **4-row-pair 交错布局**：将连续 4 行（1 个 quad）与同一组 32 列打包进 **精确 64 字节（1 条 Cache Line）** 的 `qs` 和 8 字节的 `ds`（4 个 `__fp16`）：
     - `qs[0..7]` / `qs[8..15]`：row0 与 row1 的 col `[0..7]`（低 4 位）和 `[16..23]`（高 4 位）；
     - `qs[16..23]` / `qs[24..31]`：row0 与 row1 的 col `[8..15]`（低 4 位）和 `[24..31]`（高 4 位）；
     - `qs[32..63]`：row2 与 row3 的对称布局。
   - **一layout两用（零重排）**：
     - Decode 时直接被 `vdotq_s32`（`SDOT`）连续读取，单条 `vpaddq_s32` 归约出 4 行点积；
     - Prefill 时 16 字节 `[r0[0..7], r1[0..7]]` 天然就是 ARMv8.6 `vmmlaq_s32`（`I8MM`）所需的 `2×8` 矩阵块，**0 条转置指令**！
   - 空间开销：每 32 权重 = `16B + 2B = 18B`（`0.5625 B/param`，无 padding）。36 层总计 `36 × 100.93M × 0.5625B = 2,043.7 MB`。

2. **`q8_matrix`（Tied `embedding_vectors` / `lm_head`）**
   - `151,936 × 2,560` 参数若存 FP32 高达 **1.555 GB**，每次解码读取 LM Head 会吃掉 ~40% 带宽；若强行 Q4 量化则易损失词表尾部分布精度。
   - 采用 **4-row 交错 Q8_0**（每 32 权重 = `32B int8 + 2B __fp16 = 34B`），总计仅 **413.3 MB**（相对 FP32 缩减 **3.76×**），既可用于 Step 0 嵌入查表（误差 <0.4%），又可用 2× 展开的 `vdotq_s32` 高速计算全词表 logits（约 4.3 ms）。

3. **在线激活量化格式**
   - **`block_q8_dup`**（Decode 专用）：NEON 量化 32 个 FP32 激活为 `int8` 时，顺手按 8 字节复制为 64 字节（`[0..7, 0..7, 8..15, 8..15, ...]`），使热循环内的 `q4_quad_dot_q8` 省去所有 `vcombine_s8` 复制指令。
   - **`block_q8_pair`**（Prefill 专用）：将相邻两个 token `(2k, 2k+1)` 的激活打包为 `2×8` 对齐块，直接喂给 `vmmlaq_s32`。
   - **`block_q8_0`**（LM Head 专用）：标准 32 字节连续 `int8` + FP32 scale。

4. **持久 Work-Stealing 线程池（`thread_pool`）**
   - 每个 worker 拥有独立 64 字节对齐的 `pool_worker_slot`（私有 `atomic_uint gen` 与 `sleeping` 标志），彻底消除伪共享与跨任务唤醒竞争。
   - **混合自旋/休眠**：推理突发期间（Prefill/Decode）使用 `__builtin_arm_yield()` 忙等，层间同步延迟 **< 1 µs**；回答结束后调用 `pool_sleep_all()` 挂起在 `pthread_cond_wait`，等待用户输入时 **0% CPU 占用**。
   - **异构大小核自适应**：Apple Silicon 上自动读取 `hw.perflevel0.physicalcpu`（P 核数），默认取 `P+2`（M4 为 6 线程）并设置 `QOS_CLASS_USER_INTERACTIVE`，配合原子动态分块窃取，既跑满内存控制器又避免慢速 E 核拖尾。

---

## 2. 分阶段执行流程详解（每个阶段做什么）

一次完整运行包含 **4 个明确阶段**：初始化与流式加载（阶段 0）、输入与分词（阶段 1）、Prefill 计算（阶段 2 / P 阶段）、Autoregressive Decode 生成（阶段 3 / D 阶段）。

### 阶段 0：启动初始化与流式并行加载（`main` → `load_model_from_dir` → `create_inference_workspace`）

目标：以最小内存峰值将 7.5 GB BF16 safetensors 转为 2.46 GB 硬件对齐量化权重，并完成全部一次性预计算。

1. **CLI 与硬件初始化**：解析采样超参、`-c` 上下文长度、`-t` 线程数；终端切入 raw 模式（保留 `Ctrl-C` 信号与原始 `termios` 恢复）；初始化 `thread_pool`（初始休眠）。
2. **元数据解析**：读取 `config.json` 获取模型维度、层数、`rms_norm_eps`、`rope_theta`、`eos_token_id`；解析 `model.safetensors.index.json` 与各分片文件头 JSON（每个分片仅读取一次 header 长度并缓存）。
3. **流式无缓存读取 + 并行量化**：
   - 打开所有 safetensors 分片，设置 `fcntl(fd, F_NOCACHE, 1)` 与 `F_RDAHEAD`；
   - 分配 **单一 32 MB 复用缓冲 `st.io_buf`**；
   - 唤醒线程池，按 4 行对齐的 chunk 调用 `pread` 读入 BF16 数据，并行调用 `quantize_q8_bf16_worker`（嵌入矩阵）与 `quantize_q4_bf16_worker`（36 层 × 7 个线性层）；1D Norm 权重直接转为 64B 对齐 `float*`；
   - 释放 `st.io_buf`，关闭所有文件描述符，线程池回休眠。
4. **推理工作区与预计算（`create_inference_workspace`）**：
   - 预分配单 token 缓冲（`H`, `H_buf`, `Q`, `K_tmp`, `V_tmp`, `head_out_concat`, `logits`, `x_q8`, `x_q8_dup`, `mlp_q8_dup`）与批量 Prefill 缓冲（`PREFILL_CHUNK=64` 对应的 `H_batch`, `Q_batch`, `K_batch`, `V_batch`, `attn_out_batch`, `mlp_batch`, `xp_batch` 约 9.5 MB），全部使用 `xaligned_calloc` **预触页**以消除首轮推理缺页异常；
   - 分配 36 层连续 FP16 KV Cache（`[num_kv, max_tokens, head_dim]`）；
   - **一次性预计算 RoPE 表**：计算 `inv_freq[head_dim/2]` 以及全部 `[0 .. max_tokens-1]` 位置的 `rope_cos` / `rope_sin`（约 1 MB），推理全程 0 次 `powf`/`sinf`/`cosf`/`malloc`。
5. **分词器加载**：解析 `tokenizer.json`，构建 `byte_to_token[256]` 查表与按首 token 索引、指数扩容的 BPE `merge_rules`。

---

### 阶段 1：用户输入、模板组装与 BPE 分词（`handleCLI` → `tokenize_string`）

目标：将用户 UTF-8 输入转换为带对话控制符的扁平 token ID 序列。

1. **UTF-8 终端读取**：`handleCLI` 支持 ASCII 及 `>= 0x80` 多字节 UTF-8 中文输入（尾部追加时直接回显，不插入 `\e[K` 破坏多字节序列），支持 `/clear`、`/free`、`/dumpcx`、`/params` 命令。
2. **启动高精度计时**：在收到有效输入后立即记录 `t_infer_start = now_sec()`（`CLOCK_MONOTONIC`）。
3. **BPE 编码与模板拼接**：
   - 逐字节映射为初始 token，循环查找当前最小全局 `rank` 的相邻 token 对并合并；
   - 拼接 ChatML 控制块：`user_turn_start` (`\n<|im_start|>user\n`) + 用户 tokens + `assistant_turn_start` (`<|im_end|>\n<|im_start|>assistant\n`) + `explicitly_disable_thinking` (`<think>\n\n</think>\n\n`)；
   - 检查 `w->num_tokens + num_tokens_in_prompt <= w->max_tokens`，若超限直接报错且不破坏已有上下文；否则展平为连续 `flat_prompt[]`。

---

### 阶段 2：Prefill 阶段 / P 阶段（`prefill_and_sample` → `prefill_chunk`）

**核心特征：计算密集型（Compute-Bound）**。一次读权重服务 `B` 个 token，算术强度随 `B` 线性放大，核心目标是最大化矩阵乘算力（I8MM）并最小化 **TTFT**。

1. **分块调度**：唤醒线程池至自旋状态，将 `n_tokens` 按 `PREFILL_CHUNK = 64` 切块（若单块仅 1 token 自动走 Decode 路径）。
2. **批量嵌入查表**：从 `q8_matrix` 查出本块 `B` 个 token 的隐状态写入 `H_batch[B, 2560]`，同时追加到 `w->token_buf`。
3. **36 层 Transformer 批量前向**（每层 7 个紧耦合步骤）：
   - **Step P1（并行 RMSNorm + Q8 Pair 打包）**：`quantize_f32_batch_parallel` 按 token 对并行做 `input_norm` 并打包成 `xp_batch[B/2, 80]`；
   - **Step P2（融合 QKV I8MM GEMM）**：单次分发 `gemm_qkv_worker` 计算 `Q_batch[B, 4096]`、`K_batch[B, 1024]`、`V_batch[B, 1024]`。内部 `q4_quad_gemm_q8_pairs` 每次将 4 行权重解包到寄存器，通过 `vmmlaq_s32` 连续乘 **4 个 token 对（8 个 token）**，将 4-bit 解包开销摊薄 **8×**；
   - **Step P3（并行 QK-Norm + RoPE + KV Cache 写入）**：`prefill_qk_worker` 按 token 并行对 32 个 Q 头和 8 个 K 头做 RMSNorm + 查表 RoPE，并将 K/V 转为 FP16 写入 `k_cache[l]` / `v_cache[l]` 的 `[start_pos .. start_pos+B-1]` 槽位；
   - **Step P4（因果 GQA 注意力）**：`prefill_attn_worker` 将 `B × num_kv` 个任务动态分配给所有线程，每个任务中第 `t` 个 token 只关注 `[0 .. start_pos + t]`（严格因果掩码），且 1 个 KV 头同时服务 4 个 Q 头；
   - **Step P5（O-proj GEMM + 残差累加）**：并行量化 `attn_out_batch` → I8MM GEMM 直接累加回 `H_batch`；
   - **Step P6（Post-Attn RMSNorm + 融合 Up/Gate/SwiGLU GEMM）**：并行 Norm+量化 → `gemm_swiglu_worker` 对每个 4 行 quad 连续算完 `up` 块和 `gate` 块，立即就地计算 `up * SiLU(gate)` 写入 `mlp_batch`（省去整块 2.5 MB `gate_batch` 内存）；
   - **Step P7（Down-proj GEMM + 残差累加）**：并行量化 `mlp_batch` → I8MM GEMM 直接累加回 `H_batch`。
4. **零冗余首 Token 采样与 TTFT 定格**：
   - 将最后一块末尾 token 的隐状态 `H_batch[B-1]` 拷贝至 `w->H`（**彻底消除原引擎退回 1 token 重跑整网的浪费**）；
   - 执行 `compute_logits_and_sample`：Final RMSNorm → `block_q8_0` 量化 → Q8_0 LM Head GEMV（2× 展开 `vdotq_s32`）→ 单趟 Top-K/Top-P/Min-P 采样，产出第 1 个生成 token；
   - 立即记录 `t_first_token = now_sec()`，确定本轮 **TTFT = t_first_token − t_infer_start** 与 Prefill 速度。

---

### 阶段 3：Decode 阶段 / D 阶段（`decode_token` 自回归循环）

**核心特征：访存带宽密集型（Memory-Bandwidth-Bound）**。每生成一个 token 必须完整读取 2.46 GB 权重 + 当前历史 KV Cache，核心目标是**消除一切多余访存与串行瓶颈，把全部有效带宽留给权重读取**。

每生成一个 token 执行：

1. **查表与 RoPE 定位**：查 `q8_embedding_lookup` 得到 `w->H`，直接指针偏移取出 `rope_cos[pos]` / `rope_sin[pos]`。
2. **36 层超融合前向**（每层仅 **5 次线程池自旋分发**，无任何中间大缓冲往返）：
   - **分发 1（融合 QKV SDOT GEMV）**：主线程 RMSNorm + `quantize_f32_to_q8_dup`（<2 µs）→ `gemv_qkv_worker` 1 次分发并行完成 Q/K/V 投影；
   - **分发 2（QK-Norm + RoPE + FP16 KV 写入 + GQA 注意力 + 在线量化 五合一！）**：`decode_attn_worker` 按 8 个 KV Head 分发，每个线程先对自己的 1 个 K 头和 4 个 Q 头做 Norm+RoPE、写入当前 `pos` 的 FP16 KV Cache，趁 Q/K 仍在 L1 缓存立即完成 GQA 注意力，最后直接把 512 维输出就地量化进 `w->x_q8_dup`（完全消除串行 QK-Norm/RoPE 与 `head_out_concat` 的二次量化扫描）；
   - **分发 3（O-proj SDOT GEMV + 残差累加）**：`gemv_q4_worker(..., accum=1)` 直接累加进 `w->H`；
   - **分发 4（双路同读 Up + Gate + SwiGLU + 在线量化 四合一！）**：主线程 Post-Attn RMSNorm + 量化 → `gemv_swiglu_quant_worker` 按 32 维输出块（8 个 quad）分发，内部 `q4_quad_dot_q8_dual` **在同一个 `b` 循环中只加载一次 `x[b]` 同时点积 `up_proj` 和 `gate_proj`**，就地算 `SiLU` 并直接量化写入 `w->mlp_q8_dup`（完全跳过 38 KB `mlp_buf` 的写回与重读）；
   - **分发 5（Down-proj SDOT GEMV + 残差累加）**：直接读取 `w->mlp_q8_dup`，GEMV 累加回 `w->H`。
3. **LM Head 与单趟采样**：Final RMSNorm → Q8_0 LM Head GEMV → `sample_logits`（先应用 `penalty_window` 重复惩罚，再**单趟扫描** 151,936 logits 维护 `top_k` 极值，最后仅对 `k` 个候选排序做 Softmax / Top-P / Min-P 采样）。
4. **流式输出与中断轮询**：非阻塞轮询 `stdin`（支持 `Ctrl-K` 打断与 `Ctrl-C` 退出），实时解码 UTF-8 打印每个 token。
5. **收尾与指标统计**：
   - 遇到 `eos_token_id` / `Ctrl-K` / 上下文满时立即记录 `t_gen_end = now_sec()`；
   - 若为正常结束，补跑一次 `decode_token(m, w, stop_token, 0)` 将 `<|im_end|>` 写入 KV Cache，保证下一轮多轮对话状态严格一致；
   - 调用 `pool_sleep_all()` 让工作线程休眠；
   - 打印本轮统计：`TTFT`、`Prefill tok/s`、`TPOT = (t_gen_end - t_first_token) / decode_steps`、`Speed = decode_steps / (t_gen_end - t_first_token)`。

---

## 3. KV Cache 在 P / D 方向的内存布局与读写机制

KV Cache 的内存排布决定了注意力算子的缓存局部性、硬件预取效率以及长上下文时的带宽开销。

### 3.1 内存布局演进（为何从 `[kv_dim, max_tokens]` 改为 `[num_kv, max_tokens, head_dim]`）

- **旧版布局（FP32，列追加）**：`[num_kv * head_dim, max_tokens]`（`[1024, 2000]` 行主序）。
  - 致命缺陷：同一 token 的 128 维 K 向量在内存中相隔 `2000 × 4B = 8 KB` 步长！每写入 1 个 token 的 K/V 都会触发上千次跨页/跨缓存行跳跃；计算 `K^T · Q` 时转置导致 `col_stride = 2000`，彻底丧失 SIMD 连续向量化能力。
- **新版布局（FP16，Head-First 连续块）**：每层独立分配 `k_cache[l]`、`v_cache[l]`，逻辑维度 **`[num_kv, max_tokens, head_dim]`**（64 字节对齐）：

```text
k_cache[layer] / v_cache[layer] 物理内存排布 (元素类型: __fp16, 2 Bytes):

┌────────────────── kv_head = 0 ──────────────────┐ ┌── kv_head = 1 ──┐ ... ┌── kv_head = 7 ──┐
│ [pos=0: 128×fp16] [pos=1: 128×fp16] ... [pos=M-1]│ │ [pos=0] [pos=1] │     │ [pos=0] ...     │
│ <─── 256 B ────> <─── 256 B ────>                │ └─────────────────┘     └─────────────────┘
└──────────────────────────────────────────────────┘
元素地址偏移: offset(kv_h, pos, d) = ((kv_h * max_tokens) + pos) * head_dim + d
单头单 token 大小: 128 × 2 B = 256 B (恰好 4 条 64B Cache Line，100% 连续)
```

**容量定量核算（Qwen3-4B，`num_kv=8, head_dim=128, layers=36`）**：
- 单层单 token（K+V）：`2 × 8 × 128 × 2 B = 4 KB`
- 全模型单 token（36 层）：`36 × 4 KB = 144 KB / token`（相比原 FP32 的 288 KB/token 减半）
- 默认上下文 `max_tokens = 2000`：`2000 × 144 KB = 288 MB`

---

### 3.2 Prefill（P 阶段）方向的 KV Cache 读写模式

```mermaid
flowchart LR
    subgraph Write["P 阶段写（批量连续追加）"]
        W1["B 个 token (t=0..B-1)\n并行按 token 写入"] --> W2["每个 kv_h 写入连续 B×256B\n位置: start_pos .. start_pos+B-1\n无 False Sharing"]
    end
    subgraph Read["P 阶段读（下三角因果扫描 + GQA 4x复用）"]
        R1["(t, kv_h) 共 B×8 任务并行"] --> R2["读取 K[kv_h, 0..start_pos+t]\n1次加载 -> 4个Q头同步点积"]
        R2 --> R3["4路 Softmax"]
        R3 --> R4["读取 V[kv_h, 0..start_pos+t]\n1次加载 -> 4个输出头同步FMA"]
    end
    Write --> Read
```

1. **写（Write）模式**：
   - 在 `prefill_qk_worker` 中按 token 维度 `t ∈ [0, B)` 并行，每个线程处理自己 token 的全部 `num_kv = 8` 个头；
   - 写入位置为 `pos = start_pos + t`，每次连续写入 256B（8 次 `vcvt_f16_f32` + `vst1q_f16`）；
   - 相邻线程写入的 `pos` 与 `pos+1` 相隔 256B（4 条 Cache Line），**完全不存在 Cache Line 伪共享（False Sharing）**。
   - 每层写流量：`B × 4 KB`（`B=64` 时仅 256 KB，几乎零开销）。
2. **读（Read）模式**：
   - 呈现**因果下三角（Causal Lower-Triangular）访问模式**：块内第 `t` 个 token 需要读取 `k_cache[l][kv_h][0 .. start_pos + t]` 与 `v_cache[l][kv_h][0 .. start_pos + t]`；
   - 多轮对话（`start_pos > 0`）时，历史轮次的 `[0 .. start_pos-1]` 保持**只读复用（Prefix Reuse）**，新块仅在尾部追加 `[start_pos .. start_pos+B-1]`；
   - **GQA 4× 读带宽压缩**：`attention_gqa_group` 将同一 `kv_h` 对应的 4 个 Q 头（`q0..q3`，共 `4 × 512B = 2 KB`，常驻 L1）同时展开：每从内存加载一次 `K[kv_h, τ]`（256B FP16 → 寄存器 FP32），立即完成 4 个 Q 头的 `vfmaq_f32` 点积；加载一次 `V[kv_h, τ]` 立即完成 4 路加权累加，将 KV Cache 读流量直接砍为原来的 **1/4**。
   - 单块总读流量（以 `start_pos=S`，块大小 `B` 计）：
     $$\text{Bytes}_{\text{P,read}} = 36 \times 4\text{ KB} \times \sum_{t=0}^{B-1}(S + t + 1) = 144\text{ KB} \times B \left(S + \frac{B+1}{2}\right)$$
     当 `S=0, B=64` 时仅读取 `144 KB × 2080 ≈ 299 MB`（在 95 GB/s 下仅 ~3 ms，且因各 token 共享 `[0..S+t]` 前缀，绝大部分命中 L2/SLC 缓存！）。

---

### 3.3 Decode（D 阶段）方向的 KV Cache 读写模式

1. **写（Write）模式**：
   - 在融合算子 `decode_attn_worker` 中，8 个 `kv_h` 任务并行写入**唯一新位置** `pos = seq_len - 1`；
   - 每层总写流量仅 `8 × 2 × 256 B = 4 KB`（全模型 36 层共 **144 KB**，可忽略不计）。
2. **读（Read）模式**：
   - **全历史顺序流式扫描（Streaming Scan）**：生成第 `seq_len` 个 token 时，每个 `kv_h` 任务必须线性扫描：
     1. Pass 1：顺序读 `K[kv_h][0 .. seq_len-1]`（每步 256B 连续递增），同步算 4 个 Q 头的 attention score 写入线程私有 `scores_scratch[tid]`；
     2. 4 路 Softmax；
     3. Pass 2：顺序读 `V[kv_h][0 .. seq_len-1]`（每步 256B 连续递增），同步加权累加 4 个输出头。
   - **缓存与预取特性**：由于 `pos` 维度严格连续递增（每次 +256B），CPU 硬件流式预取器（Hardware Stream Prefetcher）可 100% 预测访存地址；同时 4 个 Q 头（2 KB）与 4 个输出累加头（2 KB）全程锁在 L1D 缓存（M4 为 128 KB）内。
   - **单 token 读流量随上下文线性增长**：
     $$\text{Bytes}_{\text{D,read}}(\text{seq\_len}) = 144\text{ KB} \times \text{seq\_len}$$
     - `seq_len = 256`：36.9 MB（占总读量 1.5%，~0.4 ms）
     - `seq_len = 2000`：288 MB（占总读量 10.5%，~3.0 ms，Decode 仍保持 ~33 tok/s）
     - `seq_len = 8192`：1.18 GB（占总读量 32%，~12 ms）
     - `seq_len = 16384`：2.36 GB（**接近权重本身的 2.46 GB**，Attention 成为与线性层同等量级的带宽瓶颈！）

### 3.4 P 阶段 vs D 阶段 KV Cache 访存对比总表

| 维度 | P 阶段（Prefill，块大小 `B`） | D 阶段（Decode，单步生成） |
|---|---|---|
| **写入粒度** | 每层写 `B` 个连续槽位（`4B` KB） | 每层仅追加 1 个槽位（`4` KB） |
| **读取模式** | 下三角因果扫描 `[0..S+t]`，前缀跨 token 高度命中 L2/SLC | 完整顺序流式扫描 `[0..seq_len-1]`，长上下文穿透 L2 直达 DRAM |
| **GQA 复用度** | 4×（1 个 KV 头同时服务 4 个 Q 头） | 4×（1 个 KV 头同时服务 4 个 Q 头） |
| **并行粒度** | `B × num_kv`（如 `64 × 8 = 512` 任务） | `num_kv`（8 个任务，融合 QK-Norm/RoPE/量化） |
| **瓶颈属性** | 短上下文下占比极低（<5%），长上下文 `O(N²)` 随 `S` 攀升 | 短上下文占比 <10%，超长上下文（>8K）成为主要带宽瓶颈 |

---

## 4. 对本地存储与内存子系统的要求

### 4.1 本地存储（磁盘 / SSD）要求

| 项目 | 规格要求（以 Qwen3-4B 为例） | 说明 |
|---|---|---|
| **原始权重磁盘空间** | **≥ 8.0 GB** 可用空间 | 3 个 BF16 safetensors 分片共 **7.5 GB** + `tokenizer.json` 11 MB + `config.json`（不含 `.git`） |
| **顺序读带宽** | 建议 **≥ 500 MB/s**（外接 SSD）<br>推荐 **≥ 3,000 MB/s**（内置 NVMe） | 启动时需一次性顺序读取 7.5 GB BF16 文件：外接 SSD（~700 MB/s）实测加载 **~11 s**；内置 NVMe（~5 GB/s）可压至 **~2–3 s**（此时受 CPU 并行量化算力限制） |
| **随机 IOPS 要求** | 极低（可忽略） | 每个 tensor 按 32 MB 大块连续 `pread`，几乎无小块随机读 |
| **运行时磁盘 I/O** | **0（完全不依赖磁盘）** | 加载结束后关闭所有 fd，推理全程纯内存运行；但如果物理内存不足触发 Swap，速度会断崖式跌至 <5 tok/s |

### 4.2 关键工程发现：为何弃用 `mmap` 改用 `F_NOCACHE` 流式 `pread`？

在 16 GB 统一内存的 Mac 上（操作系统与常用软件往往已占用 8–12 GB），我们实测发现了一个极易被忽视的 OS 级性能陷阱：
- **使用 `mmap` 读取 7.5 GB safetensors 时**：虽然零拷贝看似优雅，但顺序遍历 7.5 GB 文件映射会迅速填满 macOS 的 **Unified Buffer Cache（UBC 文件页缓存）**，即使加载末尾调用 `madvise(..., MADV_DONTNEED)` + `munmap`，在加载中段（读到 shard 2 时）操作系统内存压力已经拉满，会将刚量化好的前 18 层 Q4_0 权重送入 **Memory Compressor 甚至 Swap**！这直接导致首轮推理 TTFT 抖动、Decode 暴跌至 6 tok/s（实测 `vm.swapusage` 飙升）。
- **改为 `fcntl(fd, F_NOCACHE, 1)` + `F_RDAHEAD` + 32 MB 复用缓冲 `pread` 后**：
  - 7.5 GB 原始 BF16 数据**完全绕过 OS 文件页缓存**，加载全程临时缓冲恒定为 **32 MB**（峰值内存压力降低 **>200×**）；
  - 2.46 GB 量化权重从头到尾稳稳驻留在未压缩物理内存中；
  - 加载速度反而从 ~18 s 提升至 **11.05 s**，且 Turn 1 开始即稳定跑出 **36–38.7 tok/s**！

### 4.3 物理内存（RAM）需求规划

引擎常驻内存构成 = **固定权重（2.46 GB） + 运行时缓冲（~20 MB） + KV Cache（`144 KB × context_length`）**：

| 上下文长度 `-c` | 权重 + 缓冲 | FP16 KV Cache | 引擎总 RSS | 推荐主机物理内存 |
|---|---|---|---|---|
| **2,000**（默认） | 2.48 GB | 0.29 GB | **~2.77 GB** | ≥ 8 GB（16 GB 极佳） |
| **4,096** | 2.48 GB | 0.59 GB | **~3.07 GB** | ≥ 8 GB |
| **8,192** | 2.48 GB | 1.18 GB | **~3.66 GB** | ≥ 16 GB |
| **16,384** | 2.48 GB | 2.36 GB | **~4.84 GB** | ≥ 16 GB |
| **40,960**（模型满长） | 2.48 GB | 5.90 GB | **~8.38 GB** | ≥ 16–24 GB |

> 注意：在 16 GB Mac 上跑超长上下文（`-c 16384+`）时，请确保有足够空闲物理内存避免触发 macOS 压缩/Swap，否则带宽会瞬间下降一个数量级。

---

## 5. 未来更好的优化建议（演进路线图）

当前引擎在 Apple M4 上已达到硬件统一内存带宽上限的 **92%–98%**（~90–95 GB/s）。要进一步在**冷启动速度、超长上下文、超长 Prompt Prefill、Decode 突破物理带宽墙、以及跨平台兼容性**上再上一个台阶，建议按以下优先级推进：

### P0（立竿见影、投入产出比最高）

1. **离线预量化二进制缓存（`.q4bin` / GGUF 兼容加载）**
   - **现状痛点**：每次启动都要重读 7.5 GB BF16 safetensors 并实时量化（外接 SSD 需 11 s），且本地必须保留 7.5 GB 原始文件。
   - **优化方案**：首次加载后可将 4-row 交错 `q4_matrix` / `q8_matrix` 直接落盘为约 **2.46 GB** 的对齐二进制缓存（或直接解析 GGUF），后续启动直接按需只读映射或流式读入，**冷启动时间可从 11 s 压至 < 1 s**，同时节省 5 GB 磁盘空间。
2. **双缓冲异步 I/O 流水线加载（若保留 safetensors 直读）**
   - 用 1 个独立 I/O 线程向 `io_buf[0/1]` 交替 `pread`，主线程池并行量化另一块缓冲，完全隐藏 CPU 量化耗时，使加载完全贴近 SSD 裸带宽。

### P1（突破单机 CPU 算力与长上下文天花板）

3. **KV Cache INT8 / Q4 量化 + FlashAttention（Online Softmax）**
   - **现状痛点**：上下文 >8K 时，FP16 KV Cache 占 1.2–5.9 GB 且 `scores_scratch` 随 `max_tokens` 线性增长，Decode 注意力带宽占比飙升。
   - **优化方案**：
     - 对 K/V 按 `head_dim=128` 块（或 32 维组）做 **Q8_0 或对称 INT8 量化**，KV 体积与读取带宽直接再降 **2×**（40K 上下文从 5.9 GB 降至 ~3 GB），并可直接用 `vdotq_s32` 算 `Q·K^T`！
     - 用 **FlashAttention Online Softmax**（按 `Br×Bc` 分块维护 running `max` 和 `sum`）替代物化整条 `scores[seq_len]`，彻底消除 `scores_scratch` 内存占用，且将两趟（读 K + 读 V）的缓存局部性做到极致。
4. **投机解码（Speculative Decoding / Prompt Lookup / Draft Model）—— 突破物理带宽墙！**
   - **核心洞察**：Decode 逐 token 生成受限于硬件内存带宽（M4 ~120 GB/s ÷ 2.46 GB ≈ 理论上限 48 tok/s，已几乎吃满）。**在不降精度的前提下突破带宽墙的唯一算法路径就是投机解码**。
   - **落地方式**：
     - 轻量零额外权重方案：**Prompt Lookup Decoding / N-gram 草稿匹配**（代码编辑、总结、改写类任务命中率极高）；
     - 双模型方案：加载 **Qwen3-0.6B**（Q4 仅 ~0.35 GB，~200+ tok/s）连续草拟 `K = 4–6` 个 token，再由主模型 Qwen3-4B 调用**已有的 `prefill_chunk` I8MM 批量 GEMM** 一次性并行验证 `K+1` 个 token！由于验证 `B=5` 的耗时几乎等于单步 Decode（~30 ms），有效输出速度可突破物理带宽极限达到 **60–100+ tok/s**，且数学上保证与原始采样分布 100% 等价。
5. **Apple M4 SME / Accelerate AMX 加速超长 Prompt Prefill**
   - 当 `B ≥ 64`（如 512–4096 token 的长文档总结）时，当前 6 线程 `I8MM` 约 ~1.2 TOPS（~120 tok/s）。Apple M4 内置的 **ARM SME（Scalable Matrix Extension）** 与 **AMX** 拥有 2.5–3.5+ TFLOPS 算力；对大 batch（`B ≥ 128`）采用“小块反量化到 L2 + SME/AMX 矩阵乘”混合路由，可将长文档 Prefill 速度推升至 **300–500+ tok/s**。

### P2（精度/带宽微调、多平台与工程化）

6. **K-Quants 混合精度（`Q4_K_M` / `Q6_K` LM Head）**
   - 将 LM Head 从 Q8_0（413 MB）改为 **Q6_K**（~315 MB），几乎不掉精度但每 token 减少 ~100 MB 带宽，Decode 再提 ~4%；
   - 对敏感层（首尾层、`v_proj`、`down_proj`）升至 Q5_K/Q6_K，其余保持 Q4_K，在同等 4.5 bpw 下显著降低困惑度（PPL）。
7. **Paged KV Cache + 按需懒分配 + 跨轮 Prefix Cache 持久化**
   - 目前启动时一次性分配整块 `max_tokens` KV Cache；改为按 64-token Page 动态分配，可将短对话内存再省 200+ MB，并支持共享固定系统提示词（System Prompt）的 KV 快照，切话题 `/clear` 后免重复 Prefill 系统提示词。
8. **x86_64 AVX2 / AVX-512 VNNI 微内核补齐**
   - 目前非 ARM64 平台走纯 C 标量回退；补齐 `_mm256_maddubs_epi16`（AVX2）与 `_mm512_dpbusd_epi32`（AVX-512 VNNI）版本的 `q4_quad_dot_q8` 与 4×4 GEMM，即可在 Intel/AMD 服务器与 PC 上同样跑满内存带宽。
9. **配置驱动与服务化**
   - 从 `tokenizer_config.json` / `generation_config.json` 动态解析聊天模板与停止 token（支持开启/关闭 `<think>` 推理模式），并提供轻量单文件 HTTP/SSE（OpenAI `/v1/chat/completions` 兼容）接口，便于接入各类本地前端与 Agent 工具。
