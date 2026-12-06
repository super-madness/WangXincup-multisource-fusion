# B04 多源观测融合与 Qwen 电磁智能体

代码包内的确定性模型以 P1A 官方训练集拟合。运行入口先创建一个电磁智能体计划器：如果评测服务注入官方 LLM 环境变量，计划器通过 OpenAI 兼容 `chat/completions` 调用 `LLM_MODEL`；模型只能在登记的工具参数中选择 `variant`、`policy` 和 `state_mode`。随后由确定性算法工具完成分组、识别、融合、关联和结果生成，结果校验失败时最多按计划重试一次。LLM 不直接生成大规模 CSV。

如果本地没有注入 LLM 环境变量，默认使用 `config/pipeline.json` 中的安全计划并在 `agent_trace.json` 记录降级原因；可设置 `LLM_AGENT_REQUIRED=1` 强制缺少模型配置时失败。这样可以在本地验证结果流程，在 B 榜/复赛由主办方注入模型时启用 Qwen 控制层。

常规评测从只读的数据目录发现同批次 A/B CSV，在输出目录直接生成 `pulse_predictions.csv` 和 `object_track_links.csv`。这是官网 2026-12-03 评测反馈要求的固定文件名，不加场景、版本或队名前缀；场景和版本仍保留在 CSV 数据列中。工作目录中的运行记录和证据摘要可用 `--evidence-dir` 单独导出。

官方注入的模型环境变量为：`LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`、`LLM_USE_JSON_SCHEMA`、`LLM_ENABLE_THINKING`。代码不写死模型名、地址或 Key，不携带模型权重和密钥。

```bash
docker build -t b04-fusion .
docker run --rm -v "/path/to/input:/input:ro" -v "/path/to/output:/output" b04-fusion --task all --test --out-dir /output
```

评测入口支持 `DATA_ROOT`、`OUTPUT_DIR`，也可同时传入 `--input-a`、`--input-b` 选择文件。代码运行使用 NumPy、pandas、SciPy、scikit-learn、joblib 和 threadpoolctl。分析、校验和证据摘要由确定性流程执行。
