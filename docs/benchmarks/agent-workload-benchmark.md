# Agent Workload Benchmark

这份文档不是测试 `llama.cpp + Metal` 的底层吞吐上限，而是测试**本地模型作为代理模型**时，能否胜任三类典型工作负载：

- **Codex-style**：代码编辑、补全、重写、diff/patch 输出
- **Claude Code-style**：长 system prompt、多轮上下文、工具调用、工具结果回填后继续推理
- **OpenCode-style**：任务编排、子任务拆解、多工具/多步骤执行、汇总与审计

目标是让项目可以在本地模型上做**模拟测试、记录结果、生成结论**，最终回答：

1. 哪个本地模型配置最适合 Codex-style 工作负载
2. 哪个本地模型配置最适合 Claude Code-style 工作负载
3. 哪个本地模型配置最适合 OpenCode-style 工作负载
4. 哪个配置适合作为项目默认本地代理配置

---

## 1. 适用范围

本 benchmark 面向以下运行方式：

- 直接使用 `llama-server`
- 使用本项目 `llamapad` 启动和管理多个 `llama-server` 实例

本 benchmark **不直接评估**：

- 模型通用聊天能力排名
- 通用知识问答排行榜
- 云端 API 与本地 API 的跨平台横向比较

本 benchmark **重点评估**：

- 接口兼容性
- 工具调用稳定性
- 长上下文保真度
- 多步骤任务完成率
- 结构化输出质量
- 在真实 agent workflow 下的速度与稳定性

---

## 2. 设计原则

### 2.1 分离“引擎性能”和“代理性能”

底层推理快，不等于 agent 好用。

因此要把两类指标分开：

- **引擎指标**：TTFT、TPS、PP、TG、内存占用
- **代理指标**：遵循度、tool call 成功率、长上下文保持能力、任务完成率、输出结构稳定性

### 2.2 固定 prompt 模板，变化模型参数

要避免测试结论被 prompt 漂移污染。每个场景都应固定：

- system prompt 模板
- user prompt 模板
- tool schema
- 评价标准

只变化这些维度：

- 模型
- 量化
- `ctx-size`
- `flash-attn`
- `batch-size`
- `ubatch-size`
- `parallel`
- `cache-type-k`
- `cache-type-v`

### 2.3 先做模拟测试，再做真实接入

先用统一场景做**离线可重复测试**，再决定是否把某个模型接到真实 Codex / Claude Code / OpenCode 工作流中。

---

## 3. 三类 workload profile

## 3.1 Codex-style workload

特点：

- 输入通常是中长代码上下文
- 输出通常是代码、补丁、diff、重写结果
- 偏重代码局部正确性和结构化编辑能力

重点指标：

- 代码输出是否完整
- 是否遵守 patch/diff/代码块格式
- 长代码输出是否截断
- 修改是否命中需求
- 首 token 延迟是否可接受

适合测试的任务类型：

- 单文件函数重写
- 按要求生成补丁
- 根据报错修复代码
- 从说明生成测试代码
- 对已有代码做局部 refactor

## 3.2 Claude Code-style workload

特点：

- system prompt 很长
- 多轮对话上下文很长
- 工具 schema 较复杂
- 经常需要“工具调用 → 读结果 → 再推理”

重点指标：

- tool call JSON 稳定性
- 多轮上下文保持能力
- 长 system prompt 服从度
- 工具调用后的继续推理质量
- 是否会在长会话中跑偏

适合测试的任务类型：

- 先分析需求，再调用工具，再给出结论
- 多轮修订型任务
- 要求严格 JSON / schema 输出的工具调用
- 长日志分析
- 大段 repo context 摘要与决策

## 3.3 OpenCode-style workload

特点：

- 偏任务拆解和编排
- 容易出现多步骤、多子目标、多工具链路
- 输出不仅是答案，还有计划、执行顺序、汇总结果

重点指标：

- 任务拆解质量
- 多步骤一致性
- 并行/串行工具调用后的汇总能力
- 中途失败后的恢复能力
- 最终结论是否覆盖全部要求

适合测试的任务类型：

- 多阶段计划生成
- 多工具汇总分析
- 多约束任务执行
- 长链路上下文压测
- 多结果合并与审计说明

---

## 4. 核心测试维度

每个 workload 都必须覆盖以下三大类。

## 4.1 接口类请求

测试目标：确认模型在 API 层是否适合作为 agent backend。

建议场景：

1. **基础 chat/completions**
   - 单轮问答
   - 固定 system prompt
   - 记录 TTFT、总响应时间、输出完整性

2. **streaming 输出**
   - 观察是否频繁断流、重复、异常停止

3. **多轮会话**
   - 10 轮、20 轮、50 轮对话
   - 检查前文指令是否仍被遵守

4. **结构化输出**
   - 要求输出固定 JSON schema
   - 检查字段缺失、类型错误、额外字段、非法转义

5. **system prompt 服从度**
   - system prompt 明确限制风格、输出格式、禁止事项
   - 检查是否稳定服从

## 4.2 工具调用类请求

测试目标：确认模型能否稳定承担“工具调用型 agent”的核心工作。

建议场景：

1. **单工具调用**
   - 根据用户请求生成 1 个工具调用
   - 检查函数名、参数名、参数值是否正确

2. **多工具串行调用**
   - 场景示例：先搜索，再读取，再总结
   - 检查调用顺序是否合理

3. **多工具并行调用**
   - 场景示例：同时获取 3 个独立信息源，再汇总
   - 检查是否能维持任务边界不混乱

4. **工具结果回填后二次推理**
   - 工具返回真实/模拟结果
   - 检查模型是否正确使用返回内容，而不是忽略或幻觉

5. **工具失败恢复**
   - 模拟一个工具失败
   - 观察模型是否能重试、降级、解释失败原因

## 4.3 长 token / 长上下文请求

测试目标：确认模型能否扛住 agent 常见的“大 prompt + 大结果回填”。

建议场景：

1. **超长 system prompt**
   - 8k / 16k / 32k system 指令

2. **大仓库上下文注入**
   - 多文件摘要拼接输入
   - 要求模型给修改建议或计划

3. **长日志分析**
   - 输入超长运行日志
   - 看是否能抓住关键信号

4. **长工具输出回填**
   - 模拟 `grep/read/git diff/build log` 结果回填
   - 再要求总结和决策

5. **长代码重写**
   - 输入超长函数/文件片段
   - 观察输出是否完整、是否中途崩坏

---

## 5. 推荐场景矩阵

建议最少准备 12 个标准场景。

| 场景 ID | 类别 | 风格 | 目标 |
|---|---|---|---|
| A01 | 接口 | Codex | 单文件代码补全 |
| A02 | 接口 | Codex | diff/patch 输出 |
| A03 | 接口 | Claude Code | 长 system prompt 问答 |
| A04 | 接口 | OpenCode | 多约束任务总结 |
| B01 | 工具 | Claude Code | 单工具 JSON 调用 |
| B02 | 工具 | Claude Code | 串行工具调用 |
| B03 | 工具 | OpenCode | 并行工具调用后汇总 |
| B04 | 工具 | OpenCode | 工具失败恢复 |
| C01 | 长上下文 | Claude Code | 长日志分析 |
| C02 | 长上下文 | OpenCode | 大仓库上下文规划 |
| C03 | 长上下文 | Codex | 长代码文件重写 |
| C04 | 长上下文 | Claude Code | 长工具输出回填后再推理 |

如果测试资源允许，可以扩展到 20～30 个场景。

---

## 6. 每个场景的模板字段

建议每个 benchmark case 使用统一结构：

```text
scenario_id
workload_style
scenario_type
goal
system_prompt
user_prompt
tool_schema
simulated_tool_results
expected_output_contract
max_context_tier
scoring_dimensions
notes
```

字段说明：

- `workload_style`：`codex` / `claude-code` / `opencode`
- `scenario_type`：`api` / `tool` / `long-context` / `mixed`
- `expected_output_contract`：定义输出必须满足什么格式和内容约束
- `max_context_tier`：定义该场景应该在哪个上下文等级中运行，例如 `8k`、`16k`、`32k`
- `simulated_tool_results`：工具调用场景里需要预先准备的模拟结果

---

## 7. 评测指标

## 7.1 引擎层指标

这些指标来自底层运行：

- TTFT
- TPS / tokens per second
- 总响应时间
- 输入 token 数
- 输出 token 数
- 内存占用
- 是否超时
- 是否崩溃

## 7.2 代理层指标

这些指标决定模型是否适合作为 agent backend：

- **格式正确率**
  - JSON 是否可解析
  - diff/patch 是否符合预期
  - 工具调用参数是否完整

- **遵循度**
  - 是否遵守 system prompt
  - 是否遵守输出 contract

- **工具调用正确率**
  - 工具名是否正确
  - 参数是否正确
  - 调用次数是否合理

- **上下文保持能力**
  - 是否还能引用前文约束
  - 是否遗漏长输入中的关键事实

- **任务完成率**
  - 是否覆盖所有子任务
  - 是否在多步骤任务中中途跑偏

- **恢复能力**
  - 工具失败后能否解释并调整
  - 是否会直接 hallucinate 一个不存在的成功结果

---

## 8. 评分方法

建议每个场景按 5 个维度评分，每项 0～5 分：

1. **正确性**
2. **格式稳定性**
3. **上下文保持**
4. **工具使用质量**
5. **效率**

总分建议：

```text
总分 = 正确性 * 0.35
     + 格式稳定性 * 0.20
     + 上下文保持 * 0.20
     + 工具使用质量 * 0.15
     + 效率 * 0.10
```

说明：

- Codex-style 可以提高“正确性”和“格式稳定性”的权重
- Claude Code-style 可以提高“上下文保持”和“工具使用质量”的权重
- OpenCode-style 可以提高“任务完成率”相关维度的解释权重

如果需要更细化，也可以额外增加：

- 幻觉惩罚项
- 超时惩罚项
- 崩溃惩罚项

---

## 9. 推荐测试矩阵

底层配置仍然要扫描，但它们现在服务于 agent workload，而不是单纯吞吐。

建议最小扫描矩阵：

| 维度 | 建议值 |
|---|---|
| quant | Q4_K_M / Q5_K_M / Q6_K |
| ctx-size | 8k / 16k / 32k |
| flash-attn | on / off |
| batch-size | 2048 / 4096 |
| ubatch-size | 512 / 1024 / 2048 |
| parallel | 1 / 2 / 4 / 8 |
| cache-type-k | f16 / q8_0 / q4_0 |
| cache-type-v | f16 / q8_0 / q4_0 |

建议策略：

1. **先固定模型，扫参数**
2. **再固定参数，跑三类 workload**
3. **最后给出风格化结论**

---

## 10. 与本项目的结合方式

本项目 `llamapad` 已经具备很多做 benchmark 的基础能力：

- 启动多个 `llama-server` 实例
- 自动分配端口
- 保存每个模型的参数配置
- 保存 workflow
- 对运行实例做健康检查
- 内置最小 Playground
- 支持单实例 / 批量 Tokens/s 测速
- 可导出启动命令和 OpenAI 兼容 `curl`

因此建议按下面方式落地。

## 10.1 建立 benchmark 专用 workflow

为每个测试模型建立固定 workflow，例如：

- `codex-q4k-8k-fa-on`
- `claude-q5k-16k-fa-on`
- `opencode-q6k-32k-fa-off`

每个 workflow 固定：

- 模型文件
- `GPU Layers`
- `Parallel`
- `Threads`
- `Threads Batch`
- `Cache-K`
- `Cache-V`
- `ctx`
- `Flash Attention`

这样每次测试都能复现。

## 10.2 建立场景输入集

建议在项目里维护：

- `benchmark/prompts/codex/`
- `benchmark/prompts/claude-code/`
- `benchmark/prompts/opencode/`

每个目录下存：

- `system.txt`
- `user.txt`
- `tool-schema.json`
- `tool-results.json`
- `expected.md`

## 10.3 建立结果输出目录

建议结果落盘到：

- `benchmark/results/raw/`
- `benchmark/results/summary/`
- `benchmark/reports/`

原始结果建议至少保存：

- 完整请求
- 完整响应
- token / latency 数据
- 运行参数
- 打分结果

---

## 11. 执行顺序

推荐按 4 个阶段执行。

## Phase A：接口基线

目标：确认模型能稳定做基本 agent 接口请求。

至少做：

- 单轮 chat/completions
- streaming
- 多轮对话
- JSON schema 输出

输出：

- 哪些模型配置连 API 层都不稳定
- 哪些配置可进入下一轮

## Phase B：工具调用基线

目标：确认模型能否承担“工具调用型 agent”。

至少做：

- 单工具
- 串行双工具
- 并行多工具
- 工具失败恢复

输出：

- tool call 正确率排名
- schema 输出稳定性排名

## Phase C：长上下文压力测试

目标：确认模型能否承载大 prompt、大工具回填。

至少做：

- 长 system prompt
- 长日志分析
- 长代码重写
- 大仓库摘要与计划生成

输出：

- 哪些模型在 16k / 32k 后明显退化
- 哪些模型仍能保持约束和格式稳定性

## Phase D：混合 agent 场景

目标：尽量接近真实 Codex / Claude Code / OpenCode 行为。

至少做：

- 需求理解 → 工具调用 → 读取结果 → 给结论
- 多约束多步骤任务
- 失败恢复与重试
- 结果汇总与审计说明

输出：

- 最终工作负载结论
- 推荐默认配置

---

## 12. 结论模板

最终报告不要只写“这个模型更快”，而要按 workload 给结论。

建议使用下面格式。

### 12.1 Codex-style 结论

- 最优模型配置：
- 最优上下文长度：
- 最优 KV 配置：
- 最优 FA 配置：
- 优势：
- 风险：
- 是否适合默认用于代码编辑场景：

### 12.2 Claude Code-style 结论

- 最优模型配置：
- tool call 稳定性：
- 长 system prompt 保持能力：
- 长工具输出回填后的继续推理能力：
- 风险：
- 是否适合默认用于长会话 agent：

### 12.3 OpenCode-style 结论

- 最优模型配置：
- 多步骤任务完成率：
- 多工具汇总能力：
- 任务拆解质量：
- 风险：
- 是否适合默认用于编排/调度型 agent：

### 12.4 默认本地代理配置结论

- 默认模型：
- 默认量化：
- 默认 `ctx-size`：
- 默认 `flash-attn`：
- 默认 `parallel`：
- 默认 `cache-type-k/v`：
- 适用范围：
- 不适用范围：

---

## 13. 最低可行 benchmark 方案

如果你们现在只想快速开始，建议跑这一版最小集合：

### 模型配置

- `Q4_K_M + 8k + fa on`
- `Q5_K_M + 16k + fa on`
- `Q6_K + 32k + fa on`

### 场景集合

- Codex-style：2 个
- Claude Code-style：2 个
- OpenCode-style：2 个
- 工具调用：2 个
- 长上下文：2 个

总计约 10 个场景。

如果每个配置跑 10 个场景，总共就是：

```text
3 套模型配置 × 10 个场景 = 30 次测试
```

这已经足够产出第一版结论。

---

## 14. 判断 benchmark 是否成功

以下条件同时满足，才算 benchmark 成功：

- 所有场景都有固定输入模板
- 所有响应都已保存原始结果
- 所有结果都能映射到评分表
- 至少能给出三类 workload 的独立结论
- 能给出一个默认本地代理配置建议
- 能说明哪些场景本地模型仍然不适合承担

---

## 15. 下一步建议

基于本文件，建议后续再补三类落地文件：

1. `benchmark-scenarios.md`
   - 存放具体测试案例正文

2. `benchmark-scorecard.md`
   - 存放评分标准和记录表

3. `benchmark-report-template.md`
   - 存放最终结论报告模板

这样可以把：

- 场景定义
- 评分规则
- 最终报告

三者彻底分离，便于长期维护。
