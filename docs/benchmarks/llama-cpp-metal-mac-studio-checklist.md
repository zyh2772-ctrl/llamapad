# llama.cpp + Metal 在 Mac Studio 上的性能优化 Checklist

下面这份是我整理过、并用 **llama.cpp 官方代码 / README / PR / issue** 交叉核过的一版 **“llama.cpp + Metal 在 Mac Studio 上的性能优化 checklist”**。
我把每条分成三类：

- **[官方]**：能直接在 llama.cpp 官方代码、README、PR 里对上
- **[高可信推论]**：由官方实现和 bench 方式直接推出来
- **[风险/边界]**：官方 issue/PR 已暴露的坑

---

## 0. 先讲结论

**对 Mac Studio 上的 llama.cpp + Metal 来说，最重要的不是“神秘参数”，而是这 6 件事：**

1. **始终用最新一段稳定的 llama.cpp**，Metal 优化迭代很快。
2. **把 prefill 和 decode 分开测**，不要只看一个 tok/s。
3. **认真调 `--batch-size` 和 `--ubatch-size`**，这对 Metal 很关键。
4. **长上下文优先试 `--flash-attn`**，但要注意 KV cache 类型兼容性。
5. **量化先从 Q4_K_M / Q5_K_M / Q6_K 做分档 benchmark**，别先拍脑袋。
6. **服务化场景重点看 `--parallel` + `--cont-batching` + KV 策略**，单请求最优不等于多请求最优。

---

# 1. 编译参数 checklist

### 1.1 构建方式
- [ ] 使用 **Release** 构建，而不是 Debug  
  **[官方]** CMake / tools 默认文档都围绕 Release/bench 使用

- [ ] 显式开启 Metal：
  ```bash
  cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON
  cmake --build build --config Release -j
  ```
  **[官方]** `GGML_METAL` 是官方 Metal 后端开关

- [ ] 如果你们只关心运行和 benchmark，可优先构建：
  - `llama-cli`
  - `llama-server`
  - `llama-bench`
  **[官方]** 这些都是官方工具链

### 1.2 Metal 构建边界
- [ ] 如果碰到 **embedded Metal library** 相关构建/运行问题，试：
  ```bash
  -DGGML_METAL_EMBED_LIBRARY=OFF
  ```
  **[官方]** 这个在官方 issue/讨论里明确出现过，是已知兼容性绕法

- [ ] 不要长期停留在很旧版本  
  **[官方]** 2024–2026 之间 Metal backend 有多轮性能优化：FA kernel、multi-sequence FA、dynamic compile、async backend 等，版本差异会直接影响结果

### 1.3 编译审计点
- [ ] 启动时日志确认看到 Metal 初始化，例如：
  - `ggml_metal_init`
  - `found device: Apple ...`
  - `recommendedMaxWorkingSetSize = ...`
  **[官方]** 这是判断有没有真的走 Metal，而不是退回 CPU 的第一检查项

---

# 2. 运行参数 checklist

## 2.1 GPU offload
- [ ] 默认先测：
  ```bash
  -ngl 99
  ```
  或等价“尽可能全上 GPU”配置  
  **[官方]** `--n-gpu-layers` 是标准参数；在 Apple Silicon 上通常应尽量多 offload

- [ ] 如果模型太大或不稳，再回退 `-ngl` 分层测试  
  **[高可信推论]** Mac Studio 是 unified memory，不是传统独显 VRAM 模式，但过大模型/上下文仍会吃掉工作集并拖慢

## 2.2 上下文 / batch / ubatch
- [ ] 先记住默认值：
  - `--ctx-size`：默认 `0`（从模型加载）
  - `--batch-size`：默认 `2048`
  - `--ubatch-size`：默认 `512`
  **[官方]** 这些默认值直接写在官方 `common/arg.cpp` 和 README

- [ ] 调优顺序建议：
  1. 先固定模型、固定 `ctx`
  2. 扫 `batch-size`
  3. 再扫 `ubatch-size`
  **[高可信推论]** 因为 Metal 下 prefill 性能对 batch/ubatch 很敏感

- [ ] 长 prompt / 大上下文场景，优先测试更大的 `--ubatch-size`  
  **[官方+高可信推论]** 官方 PR 和 bench 讨论明确提到 Metal 在较大 batch / ubatch 下收益明显，尤其 prompt processing

- [ ] 不要把 `batch-size` 和 `ubatch-size` 混为一谈
  - `batch-size` = 逻辑最大 batch
  - `ubatch-size` = 物理分块大小
  **[官方]** 这是官方参数定义

## 2.3 Flash Attention
- [ ] 在长上下文或多序列场景，优先试：
  ```bash
  -fa on
  ```
  **[官方]** `--flash-attn [on|off|auto]` 是标准参数；Metal 上相关优化很多

- [ ] 同时保留一组 `-fa off` 基线结果  
  **[高可信推论]** 因为不同模型/KV 类型/上下文长度下收益不完全一致

## 2.4 KV offload
- [ ] 默认保持 KV offload 开启  
  **[官方]** `--kv-offload` 默认 enabled

- [ ] 若出现异常或想做 isolating benchmark，再测试：
  ```bash
  --no-kv-offload
  ```
  **[高可信推论]** 用来区分瓶颈是 KV 路径还是别的路径

---

# 3. 模型量化 checklist

## 3.1 起始测试档位
- [ ] 先准备至少 3 档：
  - `Q4_K_M`
  - `Q5_K_M`
  - `Q6_K` 或 `Q8_0`
  **[官方+高可信推论]** 这些类型都是官方量化体系中的主流选项；足够覆盖“吞吐/质量/内存”三档

## 3.2 选择策略
- [ ] **默认起点：`Q4_K_M`**  
  **[高可信推论]** 通常是本地部署性价比起点

- [ ] 如果质量敏感、模型不算太大，试 `Q5_K_M`
- [ ] 如果你们更在意质量上限和稳定性，试 `Q6_K` / `Q8_0`
- [ ] 不要只看模型文件大小，要看：
  - prefill t/s
  - decode t/s
  - 长上下文退化
  - 并发下稳定性
  **[高可信推论]** 这是 Apple Silicon 上常被忽略的点

## 3.3 审计建议
- [ ] 每个模型至少记录：
  - 文件大小
  - `ctx-size`
  - `fa on/off`
  - `batch-size`
  - `ubatch-size`
  - prefill / decode 指标
  **[高可信推论]** 否则后面很难复现

---

# 4. 上下文长度 checklist

## 4.1 原则
- [ ] **不要默认开满模型声明的最大 context**
  **[高可信推论]** 官方代码里 `ctx-size=0` 会从模型读，但“能开”不等于“适合生产跑”

- [ ] 先测阶梯：
  - 4k
  - 8k
  - 16k
  - 32k
  - 64k（如果业务需要）
  **[高可信推论]** 这是最容易看出性能拐点的方法

## 4.2 长上下文的关键点
- [ ] 长上下文优先配合 `-fa on`
  **[官方]** Metal FA 多轮优化主要就是为了大上下文和多序列场景

- [ ] 长上下文下不要只看 decode，要重点看 prefill
  **[高可信推论]** 很多系统实际卡在 prompt processing，不是 token generation

- [ ] 如果业务并不需要超长上下文，就别为了“参数好看”硬开
  **[高可信推论]** 这会直接拖累时延和吞吐

---

# 5. 并发 checklist

## 5.1 服务端参数
- [ ] 服务化使用 `llama-server` 时，重点看：
  ```bash
  --parallel N
  --cont-batching
  ```
  **[官方]** 两者都是标准 server 参数

- [ ] 测试至少做三组：
  - `parallel=1`
  - `parallel=2~4`
  - `parallel=8`（如果你们真有多用户）
  **[高可信推论]** Mac Studio 的最优点常常在中等并发，而非极端高并发

## 5.2 连续批处理
- [ ] 默认开启 continuous batching
  **[官方]** server 文档里默认就是 enabled

- [ ] 单请求最优配置，不要直接拿去跑多请求  
  **[高可信推论]** 官方 batched-bench / multi-sequence Metal 优化正说明了这两类场景的差异

## 5.3 多序列特性
- [ ] 多用户长 prompt 场景，优先验证最新 Metal multi-sequence FA 优化版本
  **[官方]** 2025 的相关 PR 明确针对 multi-sequence large-prompt Metal 性能

---

# 6. KV cache checklist

## 6.1 默认策略
- [ ] 默认先用：
  - `--cache-type-k f16`
  - `--cache-type-v f16`
  **[官方]** 这是官方默认值

- [ ] 长上下文内存压力大时，再试：
  - `q8_0`
  - `q4_0`
  **[官方]** 这些是官方支持的 KV cache type

## 6.2 关键风险
- [ ] **不要默认混合量化 KV 一定更快**
  **[官方风险]** 官方 issue 明确出现过 Metal + Flash Attention 下，某些量化 KV 组合会退化甚至失败

- [ ] 已知要特别小心：
  - 开启 FA 时的 quantized KV
  - mixed K/V quant 组合
  **[官方风险]**  
  例子：
  - 2024 官方 issue 指出某些 quantized KV + FA 在 Metal 上会退到 CPU 路径，性能显著下降
  - 2026 官方 issue 指出某些 mixed quant K/V 在 Apple Silicon / Metal 上直接失败

## 6.3 实际建议
- [ ] KV cache 调优顺序建议：
  1. `f16/f16`
  2. `q8_0/q8_0`
  3. `q4_0/q4_0`
  4. 最后才测 mixed K/V
  **[高可信推论]** 这样最容易识别兼容性问题

- [ ] 一旦看到日志里出现 quantized KV / FA fallback 异常提示，直接回退到 `f16/f16` 做基线
  **[官方风险]**

---

# 7. benchmark 方法 checklist

## 7.1 一定分开测 prefill 和 decode
- [ ] 使用官方 `llama-bench`
- [ ] 至少记录两类结果：
  - **PP / prompt processing**
  - **TG / text generation**
  **[官方]** 官方 bench 工具就是这么拆的

## 7.2 基准矩阵
- [ ] 每个模型至少测这几维：

| 维度 | 建议取值 |
|---|---|
| quant | Q4_K_M / Q5_K_M / Q6_K(或Q8_0) |
| ctx | 4k / 8k / 16k / 32k |
| flash attn | on / off |
| batch | 512 / 1024 / 2048 / 4096+ |
| ubatch | 512 / 1024 / 2048 / 4096+ |
| parallel | 1 / 2 / 4 / 8 |
| KV type | f16/f16, q8_0/q8_0, q4_0/q4_0 |

**[高可信推论]**

## 7.3 推荐命令模板

### 单机基线
```bash
./build/bin/llama-bench \
  -m /path/to/model.gguf \
  -ngl 99 \
  -fa 1 \
  -p 512,1024,2048,4096 \
  -n 128 \
  -b 2048 \
  -ub 512
```

### 长上下文 prefill 扫描
```bash
./build/bin/llama-bench \
  -m /path/to/model.gguf \
  -ngl 99 \
  -fa 1 \
  -p 1024,2048,4096,8192,16384 \
  -n 0 \
  -b 16384 \
  -ub 512,1024,2048,4096
```

### 多序列 / batched 场景
```bash
./build/bin/llama-batched-bench \
  -m /path/to/model.gguf \
  -c 32768 \
  -b 2048 \
  -ub 512 \
  -npp 4096,8192,16384 \
  -ntg 32
```

**[官方+高可信推论]** 这些模板与官方 PR/bench 用法一致

## 7.4 审计记录格式
- [ ] 固定记录：
  - llama.cpp commit / version
  - macOS 版本
  - 机器型号（如 M2 Ultra / M3 Max）
  - 内存容量
  - 模型名 + quant
  - 命令行
  - Metal 初始化日志
  - PP / TG
  - 是否开启 FA
  - KV 类型
  **[高可信推论]** 这是保证结果可复现的最低要求

---

# 8. 一份最实用的落地流程

## Phase A：确定基线
- [ ] 最新稳定 commit 构建
- [ ] `-ngl 99`
- [ ] `ctx=8k`
- [ ] `Q4_K_M`
- [ ] `cache=f16/f16`
- [ ] `fa=off/on` 各测一遍

## Phase B：压 prefill
- [ ] 固定模型
- [ ] 扫 `batch-size`
- [ ] 扫 `ubatch-size`
- [ ] 找到 PP 最优点

## Phase C：压 decode
- [ ] 固定上面的最优 batch/ubatch
- [ ] 比较 `Q4_K_M / Q5_K_M / Q6_K`
- [ ] 看 TG 和质量折中

## Phase D：做服务化
- [ ] `llama-server`
- [ ] 开 `--cont-batching`
- [ ] 扫 `--parallel`
- [ ] 再引入量化 KV 测试

---

# 9. 我审计后的明确结论

- **最值得你们优先调的参数：**
  1. `--flash-attn`
  2. `--batch-size`
  3. `--ubatch-size`
  4. `--parallel`
  5. `--cache-type-k/v`

- **最常见误区：**
  1. 只看 decode，不看 prefill
  2. 默认把 context 开满
  3. 觉得 quantized KV 一定更好
  4. 用单请求 benchmark 代表服务化性能
  5. 用旧版本 llama.cpp 得出“Metal 不行”的结论

- **当前最稳妥的默认起点：**
  ```text
  Model quant: Q4_K_M
  KV cache: f16/f16
  Flash attention: on/off 都测，但优先尝试 on
  n-gpu-layers: 99
  ctx-size: 8k 起步
  batch-size: 2048 起
  ubatch-size: 512 起，然后往上扫
  Server: cont-batching on, parallel 2/4/8 分层测试
  ```
