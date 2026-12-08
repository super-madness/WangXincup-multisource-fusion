# 抗扰智构 v6 可运行代码包

P1A 全时间段训练后冻结的模型，使用 v6 CPI+geo+assoc 融合方案。
输出 `pulse_predictions.csv` 与 `object_track_links.csv`，默认写入 `/output`。

```sh
docker build -t b04-fusion:v6 .
docker run --rm -v /absolute/input:/input:ro -v /absolute/output:/output b04-fusion:v6 --task all
```

## 算法改进（相对 v5）

- CPI 局部分组：20ms TOA 块 + RF 间隔 <2MHz + DOA 二次分裂，以 0.1° 分辨率直方图聚类
- 链级增强：方位速率预测 + 类别相似度代价 + 短片段吸收
- 自适应关联：1.5× 半宽 + 100m 位置误差补偿 + B 航迹 +0.5s 时移 + 高度域过滤
- 散射尺寸规则经消融证实有害（B 航迹 target_type 与真实类别不对应），已移除

## 验证集增益（三块平均，相对 v5-legacy）

| 指标 | v5-legacy | v6 | +pp |
|------|-----------|----|-----|
| local | 0.876 | 0.900 | +2.5 |
| fusion | 0.699 | 0.766 | +6.7 |
| association | 0.730 | 0.847 | +11.8 |
| class_macro | 0.778 | 0.816 | +3.8 |

`release.json` 记录源代码提交和每个文件 SHA-256。
