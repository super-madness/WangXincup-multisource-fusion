# B04 多源观测融合

代码包内的模型以 P1A 官方训练集拟合。常规评测从只读的数据目录发现同批次 A/B CSV，输出两张带场景与版本前缀的结果表。工作目录中的运行记录和证据摘要可用 `--evidence-dir` 单独导出。

```bash
docker build -t b04-fusion .
docker run --rm -v "/path/to/input:/input:ro" -v "/path/to/output:/output" b04-fusion --task all --test --out-dir /output
```

评测入口支持 `DATA_ROOT`、`OUTPUT_DIR`，也可同时传入 `--input-a`、`--input-b` 选择文件。代码运行使用 NumPy、pandas、SciPy、scikit-learn、joblib 和 threadpoolctl。分析、校验和证据摘要由确定性流程执行。
