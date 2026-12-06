# B04 智能体与 Docker 验证记录 v4

## 版本范围

- 代码目录：`work/03_submission/抗扰智构_code_v4`
- 目标：加入官方环境变量驱动的 Qwen 控制层，并验证确定性算法、结果校验和运行日志的闭环。
- 官网状态：本次未上传、未提交。

## 已实现的 Qwen 智能体

新增 `src/qwen_agent.py`，职责为：

1. 从 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`、`LLM_USE_JSON_SCHEMA`、`LLM_ENABLE_THINKING` 读取运行配置；
2. 通过 OpenAI 兼容 `chat/completions` 请求结构化计划；
3. 只允许模型选择预先登记的 `variant`、`policy` 和 `state_mode`；
4. 不允许模型直接生成结果 CSV；
5. 在计划、模型调用失败和完成/校验失败时记录 `agent_trace.json`；
6. 支持 `LLM_AGENT_REQUIRED=1`，在没有官方模型配置时显式失败；
7. 未注入模型时使用配置文件中的安全计划，便于本地验证其余流程；
8. 结果校验失败时最多根据计划进行一次修复计划重试。

`run_iteration.py` 已将计划器接入现有确定性流程：计划 → 分组/识别/融合/关联 → 结果校验 → 证据输出。模型只控制登记的流程参数，实际大规模预测仍由本地算法生成。

## 验证结果

### 1. 模拟 OpenAI 兼容网关

使用本机临时 HTTP 服务模拟官方网关，检查了：

- `LLM_MODEL` 被透传到请求；
- `LLM_BASE_URL` 的 `/chat/completions` 路径被正确使用；
- `LLM_USE_JSON_SCHEMA=1` 时发送 JSON Schema；
- JSON 计划可以解析为合法计划对象；
- 计划来源记录为 `qwen`。

测试结果：通过。

### 2. 无模型环境的本地降级

未设置 LLM 环境变量运行 P1A 验证闭环：

- 输入脉冲：2,930,246 条；
- 输出对象：15 个；
- 输出脉冲全部覆盖；
- 结果校验：通过；
- `agent_trace.json` 记录了降级原因和完成事件；
- 计划来源：`fallback`。

### 3. 模拟 Qwen 环境的完整集成

使用临时 HTTP 网关注入完整环境变量运行同一 P1A 验证：

- 计划来源：`qwen`；
- 计划：`variant=full`、`policy=balanced`、`state_mode=weighted`；
- 输入脉冲：2,930,246 条；
- 输出对象：15 个；
- 结果校验：通过；
- `run.json` 和 `agent_trace.json` 均保留计划来源和完成记录。

### 4. V2 正常闭环与重试路径

使用 V2 `trainA.csv` 临时训练模型，并对 `testA.csv/testB.csv` 运行 v4：

- 输入脉冲：526,199 条；
- 输出对象：4 个；
- 结果校验：通过；
- `agent_trace.json` 记录正常计划和完成事件。

随后用受控测试让第一次校验故意失败，第二次恢复真实校验：

- 第一次校验失败被记录；
- 生成保守修复计划（`policy=initial`、`state_mode=plain`）；
- 第二次校验成功；
- 实际校验调用次数：2 次。

该测试验证了重试分支的控制流程；失败是人为注入的测试错误，不代表算法自然产生了格式错误。

## Docker 验证状态

2026-12-06 已安装 Docker Desktop 4.101.0 和 WSL 3.0.5，Docker Engine 29.10.1 的 Linux 服务端正常运行。已有 v4 代码 ZIP 已真实构建为 `b04-fusion:v4-local`，并通过以下容器试跑：

- V2：526,199 条脉冲、4 个对象，全量校验通过。
- P1A 正式测试：8,600,592 条脉冲、14 个对象，全量校验通过。
- V2 容器内模拟网关：结构化计划协议、算法输出与全量校验通过。

以上运行退出码均为 0。正常入口验证了 `run.sh`、依赖、只读 `/input` 挂载和 `/output` 输出。两张结果 CSV 与对应 Windows 历史输出统一换行后完全一致。

模拟网关测试没有运行真实 Qwen。当前未配置官方模型网关，正常试跑使用显式记录的 `fallback`；仅凭 `plan_source=qwen` 不能识别网关真实性。模拟运行另有 `mock_verification.json` 标明 `real_llm=false`。

构建、运行日志、镜像 ID、代码包哈希、复跑命令和限制见 [本地容器环境与验收记录](../environment/README.md)。

## 当前结论

Qwen 控制层的本地模拟协议验证、真实 Docker 构建、V2/P1A 容器运行已通过。真实官方 Qwen 联调仍待提供官方环境变量。本次环境验证没有替换传统模型、没有新增官方成绩，也未上传官网。

