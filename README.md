# qwen3-exp — 纯 C 的 Qwen3 推理引擎（实验版）

一个用纯 C（仅依赖 libc/libm + OpenMP + [cJSON](https://github.com/DaveGamble/cJSON)）从零实现的 Qwen3 系列推理运行时，目标是在没有 GPU、没有重型依赖的情况下，让 ≤4B 的 Qwen3 模型在普通 CPU 上跑起来对话。

基于上游 [jakint0sh/qwen3-engine](https://github.com/jakint0sh/qwen3-engine) 改进：Linux 内核风格格式化、批量加载与矩阵乘等性能优化、Ctrl-C 正常退出、跨平台 Makefile。

- 支持：官方 **Qwen3-4B** 检查点（作者主要验证的型号；其它 ≤4B 的 BF16 safetensors *可能*可用，但权重 4-bit 量化会损失精度，且聊天模板里部分 token ID 是硬编码的，换模型有风险）
- 平台：Linux / macOS（Windows 请进 WSL）
- 内存：约需 6 GB 空闲内存（权重 + 上下文）

## 快速开始

### 1. 下载模型权重

假设已安装 Git LFS：

```bash
git clone https://huggingface.co/Qwen/Qwen3-4B
# 用完可删掉体积巨大的 .git 目录
```

把模型目录放到可执行文件同级目录（引擎需要 `config.json`、`tokenizer.json`、
`model.safetensors`（或分片 `model-*.safetensors` + `model.safetensors.index.json`））：

### 2. 编译

```bash
make
```

`Makefile` 会自动区分平台：

| 平台 | OpenMP 运行时 | 说明 |
|---|---|---|
| Linux | gcc 自带 libgomp | 直接 `make` |
| macOS | Homebrew `libomp` | 先 `brew install libomp`，Makefile 自动加 `-I`/`-L`/`-rpath` |

手动编译：

* 慢速（单线程）：`cc qwen3_engine.c cJSON.c -lm -o qwen3_engine`
* macOS 优化版：
  ```bash
  cc -O3 -DNDEBUG -Xpreprocessor -fopenmp qwen3_engine.c cJSON.c \
    -I$(brew --prefix libomp)/include -L$(brew --prefix libomp)/lib \
    -Wl,-rpath,$(brew --prefix libomp)/lib -lomp -lm -o qwen3_engine_optimized
  ```

### 3. 运行

```bash
./qwen3_engine_optimized ./Qwen3-4B
```

加载权重需要一点时间（几十秒），然后进入交互提示符 `>>>`。

## 用法

```
Usage: ./qwen3_engine_optimized [options] <model dir>

General options:
    -h  --help   - Show this text
    -c <int>     - Set context length in tokens        (默认 2000)

Sampler parameter overrides:
    -T <float>   - Set temperature                     (默认 0.7)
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
| `/free` | 显示上下文剩余 token 空间 |
| `/dumpcx` | 打印当前上下文全部 token（调试用） |
| `/params` | 打印当前采样参数 |
| `Ctrl-K` | 生成中打断当前回答 |
| `Ctrl-C` | 退出程序 |

> 每次提问都会拼一个 ChatML 模板：`<|im_start|>user … <|im_end|>` + `<|im_start|>assistant`，
> 并显式插入空的 `<think></think>` 关闭思考模式（对 Qwen3-Instruct-2507 这类非推理模型，
> 源码对应处留了注释可自行调整）。

示例：

```
./qwen3_engine_optimized -s 42 -c 2000 ./Qwen3-4B
>>> What is 17 + 25? Answer with just the number.
42
```

## 设计说明

### 架构概览

单文件 `qwen3_engine.c`（约 4000 行）+ 官方 cJSON。启动流程：

```
config.json ──► 模型超参 (hidden/head/mlp 维度、层数、RoPE θ…)（load_config_json）
safetensors ──► 权重矩阵 (load_weights_from_safetensors) ──► 4-bit 量化 (create_qmatrix)
tokenizer.json ──► BPE 词表 + 合并规则 ──► 输入分词 / 输出解码
推理循环 ──► 逐 token 前向：嵌入 → 36×(RMSNorm→QKV→QKNorm+RoPE→注意力→残差→MLP→残差) → 采样
```

### 核心模块

| 模块 | 文件位置 | 说明 |
|---|---|---|
| 矩阵 | `struct matrix` + `create_matrix`/`mat_select` | 行主序 `float` 缓冲 + 步长视图窗口，支持零拷贝切片（如 per-head 的 Q/K/V） |
| 量化 | `struct q_matrix` + `create_qmatrix` | 每行按组（默认 32）仿射 4-bit 量化：`(q-7)*scale`，偶数存低半字节、奇数存高半字节，体积约为 BF16 的 1/4 |
| 加载器 | `load_model_from_dir` / `load_weights_from_safetensors` | 支持单文件 safetensors 和分片 + index 两种布局，BF16→FP32 批量转换 |
| 归一化/激活 | RMSNorm、softmax、SiLU(`swish`) | RMSNorm 单趟融合；softmax 降最大值保数值稳定 |
| RoPE | `matrix_rope_twist` | 按 Qwen3 的 half-split 布局旋转（前半 x、后半 y 配对），频率向量预计算 |
| 注意力 | `process_inference_for_token` | GQA：`num_kv` 个 KV 头被复制给多个 Q 头；KV Cache 为 `[kv_dim × max_tokens]` 按列追加 |
| 采样 | `sample_logits` | 温度 → 重复惩罚 → top-k 部分选择 → softmax → top-p → min-p → 轮盘赌；PRNG 为 xorshift64 |
| 词表器 | BPE 实现 | byte→token 表 + 合并规则，逐字节种子 + 优先级合并 |

### 推理数据流（逐 token，解码）

```
token ─► 查嵌入向量 ─► H
  └ 每层:
      H_buf = RMSNorm(H)                      (pre-attn norm，H 留残差)
      Q = Wq·H_buf,  K/Wv 同理写入 KV Cache 当前列
      每头: QK-RMSNorm → RoPE
      每头: scores = softmax(Kᵀ·Q / √d) → head_out = V·scores
      H_buf = Wo·concat(head_outs);  H += H_buf (残差)
      H_buf = RMSNorm(H)                      (post-attn norm)
      up = Wup·H_buf; gate = SiLU(Wgate·H_buf); mlp = up ⊙ gate
      H_buf = Wdown·mlp;  H += H_buf (残差)
最后: H = RMSNorm(H, final_norm); logits = Embed · H → 采样下一个 token
```

要点：Prompt（prefill）与生成（decode）共用同一个逐 token 前向函数，只是
prefill 阶段不采样（`generate_token=0`）；主循环把最后一个 prompt token
退回一步重跑，以适配“输入 token 驱动下一步输出”的状态机结构。

### 性能优化（相对上游）

实测（Apple M4、Qwen3-4B、`17+25` 单问题、种子固定）：

| 项 | 上游 | 本仓库 | 收益 |
|---|---|---|---|
| 模型加载 | ~90 s | ~21 s | safetensors 改批量读取（原为每元素一次 `fread`）≈ **3.7×** |
| 单轮生成（prefill+解码） | ~70 s（双问合计口径） | ~20 s | ≈ **2–3×**（见下） |

具体改动（数值结果不变，已用逐字节比对验证解码 token 序列）：

1. **`qmat_mul_mat` 列向量快路径**：把组 scale 提出内循环，
   `Σ r·scale·(q−7)` 改为 `scale·(Σq·r − 7·Σr)`，并顺序扫描打包字节；
   同时覆盖矩阵×向量（推理 90%+ 的调用形态），利于 NEON 自动向量化。
2. **`mat_mul_mat` 列向量快路径**（含 embedding 乘 logits、注意力打分）。
3. **RMSNorm 单趟融合**（原为“乘标量 + 乘权重”两趟全扫）。
4. **RoPE 频率预计算**（原每元素一次 `powf`）。
5. **sampler 改 top-k 部分选择**（原对 151936 词表全排序 `qsort`，现只选+排前 k）。
6. **激活/读写改扁平指针循环**（原 `mat_elem` 每元素做除/余运算）。
7. 修复 Ctrl-C 无法退出（raw 模式关 `ISIG`，输入循环识别 `0x03`）。

> 备注：`-march=native` 在当前 clang 下实测反而更慢，故未采用。

### 并发与内存

- OpenMP 并行算子行维；注意力中每头的小矩阵也有并行，但存在 fork/join 开销。
- 4-bit 量化后权重约 2 GB；KV Cache 每 token 每层约 `2 × 1024 × 4B`，
  默认 2000 上下文额外约 0.6 GB。16 GB 内存的 Apple Silicon 可流畅运行。

## 代码风格

Linux 内核风格（tab 缩进、函数大括号独占一行、100 列），由仓库根目录的
`.clang-format` 约束：

```bash
clang-format -i qwen3_engine.c
```

## 已知限制

- 硬编码聊天模板 token（`<|im_start|>`=151644 等），换模型需改源码；
- 仅支持 BF16 safetensors；无 GPU/Metal 加速，纯 CPU 约 1–3 tok/s（优化后）；
- 长上下文（>2000）需手动 `-c` 并注意内存。

## 许可

MIT（见 `LICENSE`）。上游设计与实现见 `writeups/` 目录的历史总结。
