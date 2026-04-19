# llamapad 优化优先级与可行性论证

## 目标

将当前基于 `llama-cpp-metal-mac-studio-checklist.md` 得出的优化优先级沉淀为一份可执行文档，作为后续开发顺序、实现范围和验收讨论的依据。

本文件的论证目标固定为四点：

1. **实用**：优先解决真实使用中的性能判断、参数选择和回归保障问题。
2. **方便**：优先降低调参、排障和复现成本。
3. **发挥电脑性能**：更充分利用 Mac Studio / Apple Silicon 的 Metal、统一内存和多实例能力。
4. **稳定**：减少参数误配、回归、假优化和不可解释的运行失败。

---

## 范围说明

本优先级文档只讨论当前仓库 `llamapad` 已经具备基础支撑、且适合近期落地的优化项。

判断依据来自以下已存在事实：

- 项目已经支持 `--parallel`、`--batch-size`、`--ubatch-size`、`--cache-type-k`、`--cache-type-v`、`--flash-attn` 等运行参数接入。
- 项目已经支持实例日志、健康检查、单实例 / 批量测速、工作流保存等基础能力。
- 项目当前仍以 `llama-server` 控制台为主，还没有把 Metal 审计、参数矩阵 benchmark、自动化 guardrail 完整产品化。

因此，本文件优先考虑的是：**把已有能力变成更可审计、更好用、更稳定的优化工具链**，而不是先扩展大量新功能。

---

## 优先级结论

### P0：必须优先推进

#### 1. 将测速升级为可复现 benchmark matrix

价值：最高  
可行性：高

目标：

- 让现有测速从“单次 TPS 观察”升级为“可复现性能对比工具”。
- 输出参数与结果的对应关系，而不是只给一个孤立分数。

建议内容：

1. 记录 `ctx-size`
2. 记录 `batch-size`
3. 记录 `ubatch-size`
4. 记录 `flash-attn`
5. 记录 `cache-type-k` / `cache-type-v`
6. 记录 `parallel`
7. 记录 `ngl`
8. 支持结果导出为结构化格式（如 JSON / CSV）
9. 明确拆分 `prefill / PP` 与 `decode / TG`

为什么排第一：

- checklist 最强调的就是**不要只看一个 tok/s**，而当前项目最接近这个方向的基础能力已经存在。
- 如果没有结构化 benchmark，后续“auto 推荐”“风险提示”“最佳参数”都容易变成经验判断，难以复现。

验收标准：

- 用户可以对同一模型保存多组测试结果
- 每组结果都能看到参数组合与性能指标的对应关系
- 至少能区分 `prefill` 与 `decode` 两类核心指标

#### 2. 将自动推荐从静态经验升级为“经验 + 实测反馈”

价值：最高  
可行性：中高

目标：

- 让 `auto` 不再只是写死规则，而是结合本机历史结果给出更贴近真实机器状态的建议。

建议内容：

1. 保留现有静态启发式作为默认兜底
2. 在 benchmark 完成后写入本机历史最佳配置
3. 对同模型、同量化、同上下文优先复用历史最优参数
4. 在推荐结果里明确区分“经验值”和“基于实测的建议”

为什么排第二：

- 这项能力直接影响“方便”和“发挥电脑性能”两个目标。
- 它依赖 benchmark matrix，因此必须紧跟在 P0-1 之后。

验收标准：

- `auto` 在没有历史数据时行为与现在兼容
- 有历史数据时能优先引用已验证配置
- 用户能看懂推荐来源，不会误以为推荐值是绝对最优

---

### P1：应尽快补齐的工程护栏

#### 3. 补 Makefile 的测试 / 覆盖率 / race / lint 目标

价值：高  
可行性：高

建议内容：

1. `make test`
2. `make test-race`
3. `make cover`
4. `make lint`

为什么优先：

- 这是提升稳定性的最低成本手段。
- 当前仓库功能已不算小，但工程入口仍偏轻，后续继续加功能时容易回归。

验收标准：

- 本地可以用统一命令跑最基本的质量检查
- 新贡献者不需要自己猜测试命令

#### 4. 增加 CI 工作流

价值：高  
可行性：高

建议内容：

1. 在 PR / push 时跑构建
2. 跑单元测试
3. 跑 `-race`
4. 视成本决定是否加基础 coverage 检查

为什么优先：

- 这项能力对“稳定”目标直接有效。
- 它不会改变产品行为，但会显著降低未来功能迭代的风险。

验收标准：

- 新改动至少经过一次自动 build + test 验证
- CI 失败能清晰指出问题类别

#### 5. 增加静态分析与 lint 配置

价值：中高  
可行性：高

建议内容：

1. 引入 `go vet`
2. 引入 `staticcheck` 或等价工具
3. 补基础 lint 配置文件

为什么优先：

- Go 项目很多问题不是运行时报出来，而是长期积累成维护成本。
- 这类护栏越早加越便宜。

验收标准：

- 常见错误能在提交前或 CI 中被发现
- 规则集不过度激进，不影响日常开发效率

---

### P1：将 Metal 专项审计做成产品能力

#### 6. 自动识别并展示 Metal 初始化状态

价值：高  
可行性：中高

目标：

- 启动后不只显示“服务活着”，还要告诉用户“是否真的走了 Metal”。

建议内容：

1. 解析日志中的 `ggml_metal_init`
2. 解析 `found device: Apple ...`
3. 解析 `recommendedMaxWorkingSetSize`
4. 在 UI 中以摘要状态展示 Metal 是否启用
5. 如果疑似 fallback 到 CPU，则给出显式提示

为什么优先：

- 这项能力非常契合本项目“本地 llama.cpp / llama-server 控制台”的定位。
- 它能把“看日志猜状态”变成“一眼可见的运行结论”。

验收标准：

- 启动成功后，用户可以直接看到 Metal 相关审计结果
- Metal 缺失或回退时，提示信息可解释

#### 7. 增强参数风险提示，覆盖 Metal 已知坑

价值：高  
可行性：中

建议内容：

1. 对 `flash-attn + quantized KV` 给出警告
2. 对 mixed `cache-type-k/v` 组合给出高风险提示
3. 对超长上下文 + 高并发给出统一内存压力提示
4. 对高 `ngl` + 大模型 + 长上下文组合给出保守提醒

为什么优先：

- 这项能力最直接服务“方便”和“稳定”。
- 它可以减少大量“参数能填但不适合当前机器”的误操作。

验收标准：

- 风险提示基于已知模式，而不是模糊措辞
- 不阻断高级用户，但能明确说明潜在代价

---

### P2：提升调优与复现效率

#### 8. 增加 benchmark 任务模板

价值：中高  
可行性：高

建议内容：

1. 单请求最优模板
2. 长上下文模板
3. 多并发模板
4. KV cache 对比模板

为什么做：

- 很多用户不知道该先扫什么参数。
- 模板可以把“专家流程”变成“普通用户也能执行的流程”。

#### 9. 在工作流中保存 benchmark 上下文

价值：中  
可行性：中

建议内容：

1. 保存参数矩阵定义
2. 保存最近一次 benchmark 摘要
3. 支持复跑同一组测试条件

为什么做：

- 复现能力越强，调优价值越大。
- 这项能力对“方便”和“稳定”都有长期收益。

#### 10. 将结果展示从“排行”升级为“配置 + 结果对照”

价值：中  
可行性：高

建议内容：

1. 排行保留
2. 旁边同步显示关键参数组合
3. 支持快速比较相邻两组配置

为什么做：

- 吞吐数字本身没有解释力。
- 参数和结果必须同时展示，调优才有意义。

---

### P2：让测试更贴近真实运行

#### 11. 增强命令生成与参数组合测试

价值：中高  
可行性：高

建议内容：

1. 覆盖 `flash-attn on/off`
2. 覆盖 `cache-type-k/v`
3. 覆盖 `overflow mode`
4. 覆盖 `mmproj`
5. 覆盖 chat template 导出相关命令

为什么做：

- 当前参数已经不少，命令拼装最容易出现无感回归。
- 这是稳定性的隐性基础设施。

#### 12. 增加 benchmark 逻辑测试

价值：中  
可行性：中

建议内容：

1. mock SSE 流
2. 验证 TTFT 计算
3. 验证 token 统计
4. 验证异常响应处理

为什么做：

- benchmark 一旦成为核心能力，计算口径必须稳定。

---

### P3：文档与产品表达优化

#### 13. 在 README 中补充 Mac Studio 调优说明

价值：中  
可行性：高

建议内容：

1. 如何理解 `batch-size / ubatch-size`
2. 如何看 `flash-attn`
3. 如何理解 KV cache 类型
4. 如何理解 Metal 初始化日志

#### 14. 增加“checklist 支持矩阵”

价值：中  
可行性：高

建议内容：

1. 已支持
2. 部分支持
3. 尚未支持
4. 计划支持

为什么做：

- 这有助于项目定位清晰，也方便用户判断是否适合自己的场景。

---

## 可行性论证

### 一、实用性论证

结论：**高可行，且必要性强。**

原因：

- 当前项目已经具备模型启动、日志、健康检查、测速、参数保存、工作流等基础能力，说明它不是从零开始补体系，而是在已有骨架上增强。
- P0 与 P1 项都直接解决真实使用问题：如何看性能、如何复现参数、如何避免误配、如何知道是否真的走了 Metal。
- 这些改动优先提升的是“判断质量”和“运行结果解释力”，不是只增加功能数量，因此更贴近日常使用价值。

### 二、方便性论证

结论：**高可行，收益直接。**

原因：

- benchmark 模板、历史最优参数、风险提示、配置与结果对照展示，都会明显降低用户手工记忆参数的负担。
- 工程护栏（Makefile / CI / lint）虽然不是用户可见功能，但会降低开发和维护成本，让后续使用体验更少被回归问题破坏。
- 文档矩阵与调优说明可以让新用户更快理解项目，不必自己在日志和命令行之间反复比对。

### 三、发挥电脑性能论证

结论：**高可行，但前提是先把 benchmark 做正确。**

原因：

- checklist 的核心思想不是“猜一个神秘参数”，而是通过分离 `prefill` / `decode`、对比 `batch-size` / `ubatch-size` / `flash-attn` / KV 策略，找到机器和模型组合下的最优点。
- 本项目现在已经能传递这些参数，因此最缺的不是开关，而是对这些开关的可观测、可比较、可复用能力。
- 一旦 P0 完成，后续 `auto` 与风险提示就能真正帮助 Mac Studio 把统一内存、Metal 与并发能力发挥出来，而不是保守地“只求能跑”。

### 四、稳定性论证

结论：**高可行，而且应尽早投入。**

原因：

- 稳定不只是“不崩”，还包括：参数解释一致、结果可复现、回归容易发现、风险能提前暴露。
- P1 的测试、CI、静态分析是稳定性的直接工程措施。
- Metal 初始化审计和参数风险提示则是运行时稳定性的直接保护，可以减少“表面启动成功、实际性能异常或路径错误”的情况。

---

## 风险与依赖

### 主要依赖

1. `llama-server` 输出日志的稳定性
2. 当前 benchmark 逻辑能否顺利扩展为更细粒度统计
3. 配置结构是否适合增加历史 benchmark 结果
4. UI 是否能容纳更多状态展示而不显得拥挤

### 主要风险

1. 如果过早做复杂自动推荐，可能让推荐逻辑难以解释
2. 如果 benchmark 指标定义不清，后续所有“最佳参数”都会缺少可信度
3. 如果风险提示过多，可能影响高级用户操作效率

### 风险控制建议

1. 先做可观测，再做智能推荐
2. 先做结果记录，再做结果解释
3. 先给出非阻断提示，再决定是否需要更强约束

---

## 推荐实施顺序

建议按以下顺序推进：

1. `benchmark` 升级为结构化矩阵，并补充 `prefill / decode` 视角
2. 补 `Makefile`、CI、lint 等工程护栏
3. 加入 Metal 初始化审计与参数风险提示
4. 引入基于历史结果的 `auto` 推荐
5. 最后补 README 与 checklist 支持矩阵

这个顺序的原因是：

- 先建立数据和验证基础
- 再建立稳定性护栏
- 然后再做更智能、更贴近用户体验的能力

---

## 可直接执行的实施计划

本节把上面的优先级结论继续细化成一份**可以直接排期和执行**的计划。

执行方式遵循三个原则：

1. **先打基础，再做智能**：先把 benchmark、验证、日志和风险提示做扎实，再做 `auto` 推荐增强。
2. **每阶段都有可见产物**：每个阶段都必须留下可以阅读、测试或在 UI 中看到的结果。
3. **每阶段都可单独验收**：不要把多个高风险改动混在同一个阶段里同时落地。

### 阶段 0：建立最小工程护栏

目标：

- 让后续改动在进入“性能优化”之前，先有统一的本地验证入口和 CI 基线。

#### 文件拆分与改动项

##### `Makefile`

具体改动：

1. 保留现有 `build/install/uninstall/clean`
2. 新增 `test`
3. 新增 `test-race`
4. 新增 `cover`
5. 新增 `lint`
6. 如有必要，新增组合目标 `check`

完成标准：

- 开发者不需要手工记忆测试命令
- 文档中提到的基础检查可以用 `make` 触发

验证方式：

- `make test`
- `make test-race`
- `make cover`
- `make lint`

##### `.github/workflows/ci.yml`（新文件）

具体改动：

1. 配置 Go 环境
2. 跑 `go test ./...`
3. 跑 `go test -race ./...`
4. 视成本决定是否加 coverage 步骤

完成标准：

- PR / push 会自动跑基础校验
- CI 输出能定位是构建失败、测试失败还是 race 失败

验证方式：

- 本地检查 workflow 语法
- 在实际仓库 CI 中观察一次成功运行

##### `.golangci.yml`（新文件，可选但建议同阶段完成）

具体改动：

1. 先接入轻量规则集
2. 优先包含 `govet`、`staticcheck`、`errcheck` 等不易引发争议的规则
3. 不在第一阶段引入过多风格类限制

完成标准：

- lint 不成为噪音源
- 能拦截明显问题，而不明显拖慢开发节奏

验证方式：

- 本地运行 lint
- 对现有代码库执行一次全量检查，记录是否有存量问题

阶段收尾验收：

- 仓库拥有统一的本地验证入口
- 仓库拥有最小 CI 基线
- 后续阶段新增逻辑都可以纳入自动验证

---

### 阶段 1：把测速升级为结构化 benchmark 能力

目标：

- 让项目从“能看 TPS”升级为“能系统比较参数组合”。

#### 文件拆分与改动项

##### `benchmark.go`

具体改动：

1. 扩展 `benchmarkMeasurement`，加入参数上下文
2. 明确区分 `prefill / PP` 与 `decode / TG`
3. 支持记录 `ctx-size`、`batch-size`、`ubatch-size`、`parallel`、`ngl`、`flash-attn`、`cache-type-k/v`
4. 增加结构化结果输出模型
5. 支持导出结果为 JSON 或 CSV
6. 预留“benchmark 任务模板”所需的输入结构

完成标准：

- 单次测速结果不再只是几行字符串
- 后续功能可以直接复用 benchmark 结果，而不是再次解析文本日志

验证方式：

- 运行现有 benchmark 流程并检查新结果结构
- 验证结果导出内容包含关键参数字段

##### `main.go`

具体改动：

1. 增加 benchmark 结果在界面状态中的存储位置
2. 增加 benchmark 任务开始、执行中、完成后的状态切换
3. 把 benchmark 结果接入 UI 展示，而不仅是写日志

完成标准：

- 用户能在界面中看到结构化 benchmark 结果摘要
- benchmark 完成后状态与日志保持一致

验证方式：

- 手动触发测速流程，核对 UI 状态与日志输出

##### `launch.go`

具体改动：

1. 确保 `LaunchSpec` 中 benchmark 需要的参数都能稳定取到
2. 如字段含义不够明确，整理命名或辅助方法，避免 benchmark 层重复解释参数

完成标准：

- benchmark 层不需要自行猜测参数含义
- 启动参数与 benchmark 记录参数保持一致

验证方式：

- 检查同一实例的命令行参数和 benchmark 记录字段是否一致

##### `main_test.go` 或 `benchmark_test.go`（新测试文件更推荐）

具体改动：

1. 为 benchmark 结果结构增加测试
2. 为 TTFT / token 统计 / 错误响应增加测试
3. 为 SSE 流解析增加测试

完成标准：

- benchmark 的计算口径被测试固定下来

验证方式：

- `go test ./...`
- 如增加新测试文件，确保与现有测试风格一致

阶段收尾验收：

- 项目可以稳定输出结构化 benchmark 结果
- 结果足以支撑后续 `auto` 推荐与风险提示功能

---

### 阶段 2：补齐 Metal 审计与风险提示

目标：

- 把“是否真的跑在 Metal 上”和“当前参数是否高风险”变成可见信息。

#### 文件拆分与改动项

##### `logs.go`

具体改动：

1. 增加 Metal 相关日志关键词提取逻辑
2. 识别 `ggml_metal_init`
3. 识别 `found device: Apple ...`
4. 识别 `recommendedMaxWorkingSetSize`
5. 识别潜在 fallback 或异常提示

完成标准：

- 不必人工翻全部日志，也能得到 Metal 初始化摘要

验证方式：

- 用模拟日志或真实启动日志验证关键词提取结果

##### `main.go`

具体改动：

1. 在实例状态中加入 Metal 审计结果字段
2. 在 UI 上为运行实例展示 Metal 状态摘要
3. 在健康检查成功后附加 Metal 审计展示逻辑

完成标准：

- 用户能直接看到“是否启用 Metal / 是否疑似 fallback”

验证方式：

- 启动实例并观察状态区 / 日志区展示

##### `launch.go`

具体改动：

1. 增加参数风险分析函数
2. 覆盖 `flash-attn + quantized KV`
3. 覆盖 mixed `cache-type-k/v`
4. 覆盖大模型 + 长上下文 + 高 `ngl`
5. 覆盖长上下文 + 高并发统一内存压力提示

完成标准：

- 风险提示来自明确规则，而不是模糊文本

验证方式：

- 用若干典型参数组合验证输出级别和提示内容

##### `main_test.go` 或 `launch_test.go` / `logs_test.go`（新文件推荐）

具体改动：

1. 为参数风险分析增加 table-driven tests
2. 为 Metal 日志识别增加测试输入样例

完成标准：

- 风险提示和 Metal 审计不会因后续改动悄悄退化

验证方式：

- `go test ./...`

阶段收尾验收：

- 项目能判断“服务是否活着”之外的运行质量
- 用户能更快定位“是 API 问题、参数问题还是 Metal 路径问题”

---

### 阶段 3：把 `auto` 推荐升级为“经验 + 实测反馈”

目标：

- 基于真实 benchmark 结果增强推荐值，而不是继续扩展纯静态规则。

#### 文件拆分与改动项

##### `launch.go`

具体改动：

1. 保留当前静态推荐函数作为兜底
2. 增加读取历史 benchmark 结果的推荐入口
3. 增加“同模型 / 同量化 / 同上下文优先复用”的筛选逻辑
4. 增加推荐来源标记（经验 / 实测）

完成标准：

- 没有历史数据时与当前行为兼容
- 有历史数据时能优先给出更接近本机的建议

验证方式：

- 构造有 / 无历史数据两组场景进行对比

##### `workflows.go` 或配置读写相关代码

具体改动：

1. 为 benchmark 历史结果增加持久化结构
2. 决定其存储位置是全局配置、每模型 profile，还是单独结果集合
3. 保证读写失败时不会影响正常启动流程

完成标准：

- benchmark 历史可以稳定保存与读取
- 历史数据损坏时不会拖垮主功能

验证方式：

- 保存后重启程序，确认历史结果仍可用于推荐

##### `main.go`

具体改动：

1. 在 UI 中显示推荐来源
2. 给用户一个可读的解释，例如“基于本机最近一次实测结果”

完成标准：

- 推荐值不再像黑盒

验证方式：

- 手动切换实例 / 模型，观察推荐来源说明是否准确

##### `main_test.go` 或 `launch_test.go`

具体改动：

1. 增加历史结果参与推荐的测试
2. 增加历史结果缺失 / 损坏时的兜底测试

阶段收尾验收：

- `auto` 从“规则猜测”升级为“可解释的经验 + 实测建议”

---

### 阶段 4：提升复现与日常使用效率

目标：

- 让 benchmark、工作流和结果展示形成一个闭环，而不是分散功能。

#### 文件拆分与改动项

##### `benchmark.go`

具体改动：

1. 增加 benchmark 模板定义结构
2. 支持“单请求最优 / 长上下文 / 多并发 / KV 对比”模板

##### `workflows.go`

具体改动：

1. 支持保存 benchmark 模板或 benchmark 上下文
2. 支持复跑最近一次 benchmark 条件

##### `main.go`

具体改动：

1. 增加“配置 + 结果对照”展示区
2. 在结果排行旁边同步显示关键参数
3. 允许快速比较两组结果

##### `README.md`

具体改动：

1. 增加 Mac Studio 调优说明
2. 解释 `batch-size / ubatch-size / flash-attn / cache-type-k/v`
3. 解释如何理解 benchmark 指标和 Metal 审计结果

##### `docs/llamapad-optimization-priority.md`

具体改动：

1. 在每个阶段完成后回写实际状态
2. 标记已完成、进行中、未开始项

阶段收尾验收：

- 用户可以从模板开始 benchmark
- 能保存结果上下文并复跑
- 能看懂每一组结果对应的参数组合

---

## 自动调优系统设计草案

本节定义一套可直接落地的自动调优系统，用于根据**启动日志 + benchmark 结果 + 场景模板**自动选择更适合当前机器与模型组合的参数。

设计目标：

1. **实用**：不靠猜测参数，而是用真实运行结果选优。
2. **方便**：用户只需选择模型和目标场景，即可得到一组推荐配置。
3. **发挥电脑性能**：让参数调优建立在本机 Metal、统一内存、KV cache 和吞吐表现之上。
4. **稳定**：将“成功启动”“全量上 GPU”“无回退”“日志无异常”作为强约束，不只拼单一吞吐数字。

---

### 一、数据结构

自动调优建议新增以下核心结构。

#### 1. `autotuneProfile`

用于定义调优目标场景。

建议字段：

```go
type autotuneProfile struct {
    Key           string
    Name          string
    Description   string
    BenchmarkPresetKey string
    Goal          string // latency, throughput, balanced, long-context
    PromptStyle   string // normal-chat, codex-like, agent-like
    AllowParallel bool
}
```

建议内置 profile：

1. `single-best`：单请求最优
2. `long-context`：长上下文稳定
3. `multi-concurrency`：多并发吞吐
4. `kv-cache-compare`：KV cache 对比
5. `agent-coding`：模拟 Codex / OpenCode / Claude Code 类 agent 工作负载

#### 2. `autotuneCandidate`

表示一组待测试参数。

```go
type autotuneCandidate struct {
    ID            string
    CtxSize       int
    NGL           string
    Parallel      string
    BatchSize     string
    UBatchSize    string
    CacheTypeK    string
    CacheTypeV    string
    FlashAttn     bool
}
```

#### 3. `autotuneRunResult`

记录一轮真实运行结果。

```go
type autotuneRunResult struct {
    ProfileKey        string
    Candidate         autotuneCandidate
    StartedAt         time.Time
    FinishedAt        time.Time
    LaunchSucceeded   bool
    HealthSucceeded   bool
    BenchmarkSucceeded bool
    Benchmark         benchmarkMeasurement
    Validation        runtimeValidation
    Score             float64
    Rank              int
    FailureReason     string
    Notes             []string
}
```

#### 4. `autotuneSession`

表示一次自动调优实验。

```go
type autotuneSession struct {
    ID              string
    ModelPath        string
    DisplayName      string
    ProfileKey       string
    Status           string // pending, running, completed, failed, cancelled
    CreatedAt        time.Time
    CompletedAt      time.Time
    Candidates       []autotuneCandidate
    Results          []autotuneRunResult
    BestCandidateID  string
}
```

#### 5. `autotuneRecommendation`

用于最终落地推荐值。

```go
type autotuneRecommendation struct {
    ModelPath      string
    ProfileKey     string
    Candidate      autotuneCandidate
    DerivedFromRun string
    Summary        string
    UpdatedAt      time.Time
}
```

---

### 二、测试流程

自动调优流程应固定成一个可重复执行的工作流，而不是即兴调整。

#### 标准流程

1. 用户选择模型
2. 用户选择调优 profile
3. 系统生成参数候选集
4. 每个候选依次执行：
   - 启动实例
   - 采集启动日志
   - 做健康检查
   - 运行 benchmark / workload
   - 收集 benchmark 结果
   - 收集 runtime validation
   - 写入 `autotuneRunResult`
5. 所有候选完成后排序
6. 输出最佳配置与原因
7. 用户可一键应用该配置

#### 候选集生成建议

第一阶段不要做无边界穷举，建议用**有限矩阵**：

1. `ctx`: 16384 / 32768 / 65536 / 131072
2. `cache-v`: f16 / q8_0
3. `cache-k`: f16 保持优先
4. `batch`: 1024 / 2048
5. `ubatch`: 512 / 1024
6. `parallel`: 按 profile 控制（单请求固定 1，多并发允许 2/4）

#### Agent workload 测试

除现有 benchmark 模板外，建议加入一类 `agent-coding` 工作负载：

1. 长 system prompt
2. 多轮消息历史
3. 结构化输出要求
4. 代码块输出
5. 类似 Codex / OpenCode / Claude Code 的任务风格

这里的目标不是复制真实系统提示，而是模拟**类似 agent 工作负载特征**。

---

### 三、排名算法

自动调优不应只按 TPS 排名，而应按“可运行 + 稳定 + 快”的综合分数排序。

#### 基本原则

1. 未成功启动 → 直接淘汰
2. health check 失败 → 直接淘汰
3. benchmark 失败 → 直接淘汰
4. partial offload / CPU fallback → 高惩罚
5. 在剩余候选中再比较延迟 / 吞吐 / 内存余量

#### 建议评分函数

```text
score =
  启动成功分
+ 健康检查成功分
+ benchmark 成功分
+ GPU 全卸载加分
+ Metal 正常加分
+ TPS 分
- PP 惩罚
- TG 惩罚
- projected/free 比例惩罚
- partial offload 惩罚
- CPU fallback 惩罚
- 异常告警惩罚
```

#### 分 profile 的权重建议

##### 单请求最优

- PP 权重最高
- TG 与 TPS 次之
- 并发不是重点

##### 长上下文

- 启动成功与内存余量优先
- KV 占用与 fit 结果优先
- 其次才是 TG

##### 多并发

- 总吞吐优先
- `parallel` 有效性优先
- PP 不是第一目标

##### Agent-coding

- PP 不能太高
- TG 要稳定
- 长 prompt 下不能异常退化

---

### 四、UI 入口

自动调优不应藏在日志里，建议给出明确入口。

#### 1. 主界面入口

在现有 benchmark 模板选择器附近增加：

- `自动调优场景`
- `自动调优` 按钮或快捷键

建议快捷键：

- `ctrl+u`：启动自动调优

#### 2. 自动调优面板

建议显示：

1. 当前模型
2. 目标 profile
3. 候选参数总数
4. 当前执行到第几组
5. 当前候选的启动日志摘要
6. 当前候选 benchmark 结果
7. 排行榜预览

#### 3. 完成后展示

建议显示：

1. 推荐参数
2. 推荐理由
3. 排名 Top 3
4. 失败候选及失败原因
5. 一键应用配置

#### 4. 风险提示联动

自动调优结果页应联动 `runtimeValidation`：

- 成功 fit
- 全量上 GPU
- context shift 是否失效
- clear-idle 是否失效
- 是否 partial offload

---

### 五、文件级改动点

#### `benchmark.go`

负责：

1. benchmark profile 与 preset 的对接
2. agent workload 请求模板
3. benchmark 结果结构继续复用

#### `main.go`

负责：

1. autotune session 生命周期
2. UI 状态切换
3. 快捷键入口
4. 结果展示与一键应用

#### `runtime_validation.go`

负责：

1. 启动后日志验证信号提取
2. 为自动调优提供可判定的运行结果

#### `workflows.go`

负责：

1. 保存 autotune session
2. 保存 recommendation
3. 支持复跑同一 profile

#### `launch.go`

负责：

1. 将 `autotuneCandidate` 转为 `LaunchSpec`
2. 保证参数解释一致

#### `autotune.go`（建议新增）

负责：

1. profile 定义
2. candidate 生成
3. score 计算
4. 排名与推荐

#### `autotune_test.go`（建议新增）

测试：

1. candidate 生成规则
2. score 排名逻辑
3. 失败候选淘汰逻辑
4. recommendation 生成

#### `benchmark_test.go`

补充：

1. agent workload 模板请求体
2. 不同 profile 的 benchmark 参数差异

#### `main_test.go`

补充：

1. autotune UI 入口
2. autotune 状态切换
3. 一键应用推荐配置

#### `docs/llamapad-optimization-priority.md`

在实际实现后应回写：

1. 已实现 profile
2. 已支持 workload
3. 当前评分规则
4. 已知局限

---

### 六、建议实施顺序

自动调优系统建议按以下顺序落地：

1. `autotuneCandidate` / `autotuneRunResult` / `autotuneSession`
2. 候选集生成与排序逻辑
3. 复用现有 benchmark + runtime validation
4. 主界面 autotune 入口
5. recommendation 保存与一键应用
6. agent workload profile

这样可以先做出一版“能跑、能比、能推荐”的最小可用系统，再继续扩展到更像真实 agent 场景的负载测试。

---

### 六点五、`auto` 从经验估计升级为实测驱动自动调优

本节明确项目后续的推荐策略方向：

> `auto` 的长期目标，不是继续扩大静态经验规则，而是让经验规则只负责**候选生成与兜底**，最终推荐由**真实加载、真实 benchmark、真实日志验证**决定。

#### 设计原则

1. **经验规则降级为候选生成器**
   - 静态 heuristic 继续存在，但不再直接代表“最优参数”。
   - 它们主要负责：
     - 缩小候选空间
     - 避免明显离谱的组合
     - 在没有历史数据时提供可启动默认值

2. **最终推荐以真实运行结果为准**
   - 每组候选都应经过：
     - 自动加载模型
     - 启动健康检查
     - benchmark / workload 执行
     - 启动日志分析
     - 自动卸载实例
   - 最终推荐应基于：
     - 是否成功 fit
     - 是否全量上 GPU
     - 是否出现 partial offload / fallback
     - PP / TG / TPS
     - 内存余量与稳定性

3. **历史最优参数应可复用**
   - 对已经跑过 autotune 的模型，后续同场景下应优先采用历史推荐。
   - 只有在历史推荐不存在时，才回退到 heuristic。

4. **推荐结果必须可解释**
   - UI 里需要明确区分：
     - `经验`
     - `历史推荐`
     - `已验证`
   - 不允许把历史结果伪装成静态 auto 估计。

#### 当前实现状态（截至本轮）

当前项目已经具备以下基础：

1. 已支持自动加载 / 健康检查 / benchmark / 自动卸载实例
2. 已支持解析启动日志中的 Metal / fit / GPU offload 结果
3. 已支持 autotune session、候选排序、推荐参数输出
4. 已支持 recommendation 持久化与跨重启复用
5. 已在部分 `auto` 路径中优先采用历史推荐（当前已接入 `Cache-K / Cache-V`）

#### 下一步扩展顺序

为了真正实现“实测驱动的 auto”，建议按以下顺序继续推进：

1. 将历史推荐优先逻辑逐步扩展到：
   - `ctx`
   - `ngl`
   - `batch-size`
   - `ubatch-size`
   - `parallel`

2. 让 autotune 候选集覆盖更多真实参数组合，而不是只覆盖 `ctx + cache-v`

3. 用更真实的 workload 替代纯通用 benchmark，加入：
   - `agent-coding`
   - `codex-like`
   - `claude-code-like`

4. 将“推荐参数”与“最近 benchmark 条件 / 最近 autotune 推荐 / 运行后验证结果”做统一展示，减少用户自行拼接信息的成本

#### 收尾目标

当以下条件同时满足时，可以认为项目真正完成了“实测驱动自动调优”：

1. `auto` 参数不再主要依赖静态经验表
2. 已跑过 autotune 的模型会优先使用本机真实测得的最佳参数
3. 推荐来源和验证状态在 UI 中清晰可见
4. 用户可以通过重跑 benchmark / autotune 持续更新推荐结果

---

### 七、第一版 MVP 实施步骤（函数签名 + 伪代码骨架）

本节将自动调优 MVP 继续细化成**第一轮即可直接开写**的函数签名与伪代码骨架。

MVP 范围限定为：

1. 只支持一个 profile：`single-best`
2. 只支持当前选中模型
3. 只跑少量候选参数
4. 串行执行
5. 日志区输出结果
6. 暂不做 recommendation 持久化和一键应用

#### A. `autotune.go`（新文件）

第一轮建议先放入以下类型：

```go
type autotuneProfile struct {
    Key         string
    Name        string
    Description string
}

type autotuneCandidate struct {
    ID         string
    CtxSize    int
    CacheTypeK string
    CacheTypeV string
}

type autotuneRunResult struct {
    Candidate          autotuneCandidate
    LaunchSucceeded    bool
    HealthSucceeded    bool
    BenchmarkSucceeded bool
    Benchmark          benchmarkMeasurement
    Validation         runtimeValidation
    Score              float64
    Rank               int
    FailureReason      string
}

type autotuneSession struct {
    ProfileKey       string
    ModelPath        string
    Status           string
    CandidateIndex   int
    Candidates       []autotuneCandidate
    Results          []autotuneRunResult
    ActiveInstanceID int
}
```

第一轮建议实现以下函数：

```go
func defaultAutotuneProfile() autotuneProfile
func generateAutotuneCandidates(base LaunchSpec) []autotuneCandidate
func applyAutotuneCandidate(base LaunchSpec, c autotuneCandidate) LaunchSpec
func scoreAutotuneResult(r autotuneRunResult) float64
func rankAutotuneResults(results []autotuneRunResult) []autotuneRunResult
func summarizeAutotuneResult(r autotuneRunResult) string
```

伪代码骨架：

```go
func defaultAutotuneProfile() autotuneProfile {
    return autotuneProfile{
        Key: "single-best",
        Name: "单请求最优",
        Description: "优先比较 PP / TG / TPS 的单请求场景",
    }
}

func generateAutotuneCandidates(base LaunchSpec) []autotuneCandidate {
    return []autotuneCandidate{
        {ID: "ctx32768-vf16", CtxSize: 32768, CacheTypeK: "f16", CacheTypeV: "f16"},
        {ID: "ctx32768-vq8", CtxSize: 32768, CacheTypeK: "f16", CacheTypeV: "q8_0"},
        {ID: "ctx65536-vf16", CtxSize: 65536, CacheTypeK: "f16", CacheTypeV: "f16"},
        {ID: "ctx65536-vq8", CtxSize: 65536, CacheTypeK: "f16", CacheTypeV: "q8_0"},
    }
}

func applyAutotuneCandidate(base LaunchSpec, c autotuneCandidate) LaunchSpec {
    base.CtxSize = c.CtxSize
    base.CacheTypeK = c.CacheTypeK
    base.CacheTypeV = c.CacheTypeV
    return base
}

func scoreAutotuneResult(r autotuneRunResult) float64 {
    if !r.LaunchSucceeded || !r.HealthSucceeded || !r.BenchmarkSucceeded {
        return -1e9
    }
    score := 0.0
    if r.Validation.MetalEnabled {
        score += 100
    }
    if r.Validation.GPULayersTotal > 0 && r.Validation.GPULayersOffloaded == r.Validation.GPULayersTotal {
        score += 200
    }
    if r.Validation.PartialOffload {
        score -= 500
    }
    if r.Validation.CPUFallbackDetected || r.Validation.StartupFailed {
        score -= 1000
    }
    score += r.Benchmark.TokensPerSecond * 10
    score -= r.Benchmark.PPDuration.Seconds() * 100
    score -= r.Benchmark.TGDuration.Seconds() * 10
    return score
}

func rankAutotuneResults(results []autotuneRunResult) []autotuneRunResult {
    // copy -> score -> sort desc -> fill Rank
}
```

#### B. `main.go`

第一轮给 `model` 新增状态：

```go
autotuneActive  bool
autotuneSession *autotuneSession
```

第一轮建议新增这些函数：

```go
func (m *model) currentAutotuneBaseSpec() LaunchSpec
func (m *model) startAutotuneForSelectedModel() tea.Cmd
func (m *model) startNextAutotuneCandidate() tea.Cmd
func (m *model) recordAutotuneResult(instanceID int, benchmark benchmarkMeasurement, benchmarkErr error)
func (m *model) appendAutotuneSummary()
func (m *model) stopAutotuneInstance(instanceID int)
```

伪代码骨架：

```go
func (m *model) currentAutotuneBaseSpec() LaunchSpec {
    return m.resolvedLaunchSpec()
}

func (m *model) startAutotuneForSelectedModel() tea.Cmd {
    base := m.currentAutotuneBaseSpec()
    candidates := generateAutotuneCandidates(base)
    if len(candidates) == 0 {
        m.err = "没有可执行的自动调优候选"
        return nil
    }
    m.autotuneActive = true
    m.autotuneSession = &autotuneSession{
        ProfileKey: defaultAutotuneProfile().Key,
        ModelPath: base.ModelPath,
        Status: "running",
        CandidateIndex: 0,
        Candidates: candidates,
    }
    m.logLines = append(m.logLines, "", fmt.Sprintf("自动调优开始：%s，共 %d 组候选", defaultAutotuneProfile().Name, len(candidates)))
    return m.startNextAutotuneCandidate()
}

func (m *model) startNextAutotuneCandidate() tea.Cmd {
    if !m.autotuneActive || m.autotuneSession == nil {
        return nil
    }
    if m.autotuneSession.CandidateIndex >= len(m.autotuneSession.Candidates) {
        m.autotuneSession.Status = "completed"
        m.appendAutotuneSummary()
        m.autotuneActive = false
        return nil
    }
    base := m.currentAutotuneBaseSpec()
    candidate := m.autotuneSession.Candidates[m.autotuneSession.CandidateIndex]
    spec := applyAutotuneCandidate(base, candidate)
    m.logLines = append(m.logLines, "", fmt.Sprintf("自动调优 %d/%d：ctx=%d cache-k=%s cache-v=%s", m.autotuneSession.CandidateIndex+1, len(m.autotuneSession.Candidates), candidate.CtxSize, candidate.CacheTypeK, candidate.CacheTypeV))
    return m.launchSpec(spec)
}

func (m *model) recordAutotuneResult(instanceID int, benchmark benchmarkMeasurement, benchmarkErr error) {
    if !m.autotuneActive || m.autotuneSession == nil {
        return
    }
    candidate := m.autotuneSession.Candidates[m.autotuneSession.CandidateIndex]
    result := autotuneRunResult{
        Candidate: candidate,
        LaunchSucceeded: true,
        HealthSucceeded: true,
        BenchmarkSucceeded: benchmarkErr == nil,
        Benchmark: benchmark,
    }
    if inst := m.managedInstanceByID(instanceID); inst != nil {
        result.Validation = inst.Validation
    }
    if benchmarkErr != nil {
        result.FailureReason = benchmarkErr.Error()
    }
    result.Score = scoreAutotuneResult(result)
    m.autotuneSession.Results = append(m.autotuneSession.Results, result)
}

func (m *model) appendAutotuneSummary() {
    if m.autotuneSession == nil {
        return
    }
    ranked := rankAutotuneResults(m.autotuneSession.Results)
    m.logLines = append(m.logLines, "", "自动调优完成：")
    for i, result := range ranked {
        if i >= 3 {
            break
        }
        m.logLines = append(m.logLines, fmt.Sprintf("%d. %s", i+1, summarizeAutotuneResult(result)))
    }
}
```

#### C. 在 `main.go` 的消息流里接入

##### 1. 快捷键入口

在 `case tea.KeyMsg:` 中新增：

```go
case "ctrl+u":
    if m.autotuneActive {
        m.err = "已有自动调优任务进行中"
        return m, nil
    }
    return m, m.startAutotuneForSelectedModel()
```

并同步更新帮助文案：

```text
ctrl+u: 自动调优
```

##### 2. 在 `healthCheckMsg` 中接 benchmark

在 `case healthCheckMsg:` 里，健康检查成功后追加：

```go
if m.autotuneActive &&
   m.autotuneSession != nil &&
   msg.instanceID == m.autotuneSession.ActiveInstanceID &&
   msg.ready {
    return m, m.startBenchmarkFor(msg.instanceID)
}
```

##### 3. 在 `benchmarkResultMsg` 中记录结果并推进下一组

在 `case benchmarkResultMsg:` 中追加：

```go
if m.autotuneActive &&
   m.autotuneSession != nil &&
   msg.instanceID == m.autotuneSession.ActiveInstanceID {
    m.recordAutotuneResult(msg.instanceID, msg.result, msg.err)
    m.stopAutotuneInstance(msg.instanceID)
    m.autotuneSession.CandidateIndex++
    if nextCmd := m.startNextAutotuneCandidate(); nextCmd != nil {
        return m, nextCmd
    }
}
```

##### 4. 在 `processExitMsg` 中做失败兜底

在 `case processExitMsg:` 中追加：

```go
if m.autotuneActive &&
   m.autotuneSession != nil &&
   msg.instanceID == m.autotuneSession.ActiveInstanceID {
    // 如果这一轮没有 benchmark 结果，则记录失败候选
    // CandidateIndex++
    // 继续下一组
}
```

#### D. `autotune_test.go`（建议新增）

第一轮先写这几个测试：

```go
func TestGenerateAutotuneCandidates(t *testing.T)
func TestApplyAutotuneCandidate(t *testing.T)
func TestScoreAutotuneResultPrefersSuccessfulGPUFullOffload(t *testing.T)
func TestRankAutotuneResults(t *testing.T)
```

#### E. `main_test.go`

第一轮补充：

```go
func TestStartAutotuneForSelectedModelInitializesSession(t *testing.T)
func TestHealthCheckMsgStartsBenchmarkDuringAutotune(t *testing.T)
func TestBenchmarkResultMsgAdvancesAutotuneCandidate(t *testing.T)
func TestProcessExitMsgRecordsAutotuneFailure(t *testing.T)
```

#### F. 第一轮完成标准

做到以下几点，就可以认为自动调优 MVP 第一轮闭环完成：

1. `ctrl+u` 能启动自动调优
2. 能对当前模型串行测试 4 组候选
3. 每组都能复用现有 benchmark 与 runtime validation
4. 能在日志区输出每组结果与最终 Top 结果
5. 测试与构建通过

---

### 阶段 5：整理文档矩阵与支持边界

目标：

- 让项目对 checklist 的支持情况对外透明，便于用户判断是否适合自己的场景。

#### 文件拆分与改动项

##### `README.md`

具体改动：

1. 增加“checklist 支持矩阵”章节
2. 区分“已支持 / 部分支持 / 计划支持 / 不在当前范围”

##### `docs/llamapad-priority-roadmap.md`

具体改动：

1. 同步调整路线图优先级状态
2. 让路线图与本实施计划不冲突

##### `docs/llamapad-project-inventory.md`

具体改动：

1. 如果模块职责发生变化，及时同步 inventory
2. 补充新增测试文件、CI 文件和配置文件记录

阶段收尾验收：

- 用户能从 README 和 docs 一眼看出项目当前支持边界
- 开发者能从 docs 看出下一步应落在哪些文件上

---

## 按文件汇总的直接改动清单

### 核心代码文件

- `benchmark.go`
  - 结构化 benchmark 结果
  - 增加 `prefill / decode` 视角
  - 导出 JSON / CSV
  - 增加 benchmark 模板定义

- `main.go`
  - 保存 benchmark 结果状态
  - 展示 Metal 审计摘要
  - 展示风险提示
  - 展示推荐来源
  - 展示“配置 + 结果对照”

- `launch.go`
  - 统一参数语义供 benchmark 复用
  - 增加风险分析逻辑
  - 增加基于历史 benchmark 的推荐入口

- `logs.go`
  - 解析 Metal 初始化日志
  - 识别 fallback / working set / device 信息

- `workflows.go`
  - 持久化 benchmark 上下文或历史结果
  - 支持复跑最近测试条件

### 测试文件

- `main_test.go`
  - 保持已有覆盖
  - 按需拆出更聚焦的测试文件

- `benchmark_test.go`（建议新增）
  - 测 SSE 解析、TTFT、token 统计、结果结构

- `launch_test.go`（建议新增）
  - 测风险提示、推荐逻辑、参数解释一致性

- `logs_test.go`（建议新增）
  - 测 Metal 日志识别与摘要结果

### 工程与文档文件

- `Makefile`
  - 增加 test / race / cover / lint / check

- `.github/workflows/ci.yml`
  - 增加基础自动化验证

- `.golangci.yml`
  - 增加轻量静态分析配置

- `README.md`
  - 增加调优说明
  - 增加 checklist 支持矩阵

- `docs/llamapad-optimization-priority.md`
  - 持续作为总实施计划维护

- `docs/llamapad-priority-roadmap.md`
  - 与实施状态保持同步

- `docs/llamapad-project-inventory.md`
  - 同步新增文件与模块职责

---

## 每阶段执行完成后的统一验证

每完成一个阶段，都执行以下验证：

1. `go test ./...`
2. `go test -race ./...`（如果阶段涉及并发、状态更新、日志写入）
3. 运行基础构建
4. 手动验证一条真实的 `llama-server` 启动链路
5. 检查 README / docs 是否与当前行为一致

只有当本阶段的代码、测试、文档三者一致时，才进入下一阶段。

---

## 最终结论

这份优先级方案是**可行的、实用的、并且与本项目现状相匹配的**。

如果目标是让 `llamapad` 不只是“能启动 `llama-server`”，而是成为一套真正适合本地 Mac Studio / Apple Silicon 调优与管理的控制台，那么最值得优先投入的方向并不是继续堆更多新功能，而是先补齐：

1. 结构化 benchmark
2. 基于实测的参数推荐
3. Metal 专项审计
4. 工程稳定性护栏

这四类能力同时服务于：

- **实用**：能解决真实调优问题
- **方便**：减少试错和记忆负担
- **发挥电脑性能**：更好地找到机器最优点
- **稳定**：减少误配、回归和假优化
