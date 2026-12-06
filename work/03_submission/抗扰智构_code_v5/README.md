# 抗扰智构 v5 可运行代码包

P1A 全时间段训练后冻结的模型。输出 `pulse_predictions.csv` 与 `object_track_links.csv`，默认写入 `/output`。

```sh
docker build -t b04-fusion:v5 .
docker run --rm -v /absolute/input:/input:ro -v /absolute/output:/output b04-fusion:v5 --task all --evidence-dir /output/audit
```

`/input` 应仅包含本批次 A/B 测试文件，入口按字段识别；也可传 `--input-a`、`--input-b`。不读取测试标签。
仅提交结果时，ZIP 根层必须恰好两张 CSV，不打包 audit 文件夹。

## 模型与智能体

类别和状态使用 HistGradientBoosting，观测分组与航迹关联使用确定性工具。
训练时全体观测构建上下文，拟合样本按类别×状态分层抽取；真实数量见 `config/training.json`。
冻结参数见 `config/pipeline.json`；模型内部配置不一致时立即失败。

Qwen 接口读取 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`；可选 `LLM_USE_JSON_SCHEMA=1`、`LLM_ENABLE_THINKING=1`。
模型名称由官方环境提供，不在代码中猜测。Qwen 负责受限计划及校验失败后的重试，不能更改冻结算法。
正式需要模型调用时设置 `LLM_AGENT_REQUIRED=1`，缺少配置或调用失败会明确报错。
本地未配置网关时使用明确记录的 fallback；这不代表真实 Qwen 已验证，也不代表已满足 B 榜全部要求。
日志默认放在输出目录的同级 `_audit` 目录，或 `--evidence-dir` 指定位置；不会把密钥写入日志。

## 版本追溯

`release.json` 记录源代码提交和每个文件 SHA-256；训练来源、抽样数量及输入哈希见 `config/training.json`。
本地滚动验证与历史留出复核不是官方分数。官方评分权重和 B 榜隐藏数据表现未知。
