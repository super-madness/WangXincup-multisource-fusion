# B04 数据字段与结果校验

适用范围为本地原理理解 V2 和初赛 A 榜 P1A。下文区分原始表头和读取后的统一字段名。统一名称供程序内部使用，结果表按赛题命名和列顺序写出。

## 数据批次与标签

| 批次 | `scenario_id` | `data_version` | A 类记录数 | B 类记录数 | 标签情况 |
| --- | --- | --- | ---: | ---: | --- |
| V2 `trainA.csv` 与 `trainB.csv` | `m0` | `train` | 401,649 | 213 | A 有 `target_id`、`target_class`、`target_state`。B 有 `target_id` 和 `target_class`。 |
| V2 `testA.csv` 与 `testB.csv` | `m0` | `test` | 526,199 | 213 | A 不含三列标签。B 不含 `target_id`，自带 `target_class`，其中有带前导空格的 ` R05`。模拟 P1A 推理时忽略该类别列。 |
| P1A 训练 | `P1A` | `train` | 15,869,054 | 4,009 | A 有三列标签。B 有 `target_id` 和 `target_class`，B 类别中实见含义未定义的 `F1`、`F2`。 |
| P1A 测试 | `P1A` | `test` | 8,600,592 | 3,313 | A 保留三列标签，B 保留 `target_id` 和 `target_class`。当前文件上述标签列全为空。 |

## A 类输入字段

| V2 和 P1A 实际列名 | 统一名称 | 建议类型、含义与单位 |
| --- | --- | --- |
| `scenario_id`、`data_version` | 同左 | 字符串。场景编号、数据版本。 |
| `pulse_id`、`platform_id` | 同左 | 字符串。脉冲编号、A 类观测平台编号。保留原编号。 |
| `datetime` | 同左 | 原文为字符串。V2 为 `分:秒.小数`，P1A 为 `YYYY-MM-DD HH:MM:SS.sss`。 |
| `toa` | 同左 | 数值。脉冲到达时间，μs。P1A 实测有小数。 |
| `param1`、`param2`、`param3` | 同左 | 数值。三个隐藏参数，单位依次为 MHz、μs、dBm。 |
| `doa` | 同左 | 数值。来波方位，单位 °，正北为 0，顺时针增加，范围为 [0, 360)。 |
| `sensor_lontitude` | `sensor_longitude` | 数值。传感器经度，WGS84 十进制度。 |
| `sensor_latitude`、`sensor_height` | 同左 | 数值。传感器纬度为 WGS84 十进制度，高度单位为 m。 |
| `target_id`、`target_class`、`target_state` | 同左 | 可空字符串。训练真值为目标编号、类别、工作状态。P1A A 类类别为 `R01` 至 `R08`，状态 `0` 搜索、`1` 粗跟踪、`2` 精跟踪。V2 的 A 类训练表实见状态 `0` 和 `1`。 |

## B 类输入字段

| V2 实际列名 | P1A 实际列名 | 统一名称 | 建议类型、含义与单位 |
| --- | --- | --- | --- |
| `scenario_id`、`data_version` | 同左 | 同左 | 字符串。场景编号、数据版本。 |
| `track_id` | 同左 | 同左 | 字符串。航迹编号，航迹的多条观测可以使用同一编号。 |
| `datetime` | 同左 | 同左 | 原文为字符串。V2 为 `YYYY/M/D H:MM`，P1A 为 `YYYY-MM-DD HH:MM:SS`。 |
| `lontitude` | `target_lontitude` | `target_longitude` | 数值。目标经度，WGS84 十进制度。 |
| `latitude` | `target_latitude` | `target_latitude` | 数值。目标纬度，WGS84 十进制度。 |
| `height` | `target_height` | `target_height` | 数值。目标高度，m。 |
| `target_type` | 同左 | 同左 | 字符串。P1A 实见 `small`、`medium`、`large`，V2 实见 `0`，其与 P1A 三档的映射未知。 |
| `target_class`、`target_id` | 同左 | 同左 | 可空字符串。分别为 B 类可提供的目标类别、训练真值目标编号。 |

按批次配对 A/B 文件。检查脉冲时使用 `(scenario_id, data_version, pulse_id)`，检查航迹时使用 `(scenario_id, data_version, track_id)`。同一批次的训练表可用 `target_id` 核对 A/B 的真值对应关系。

V2 B 表的 `datetime` 记录到分钟，A/B 的准确时间对齐方式在本地说明中未知。读取 V2 时保留原时间字段，分别解析两种时间格式。各表内部可以使用相对时间，跨表对齐仍需要共同时间基准。

## 两张结果表

| 结果表 | 表头顺序 |
| --- | --- |
| 脉冲结果 | `scenario_id,data_version,pulse_id,local_cluster_id,object_id,target_class,target_state` |
| 对象航迹关联 | `scenario_id,data_version,object_id,track_id,link_status` |

**官网提交要求（2026-12-03 实际评测反馈）**：结果 ZIP 根层放置 `pulse_predictions.csv`、`object_track_links.csv`，不加场景、版本或队名前缀。旧包使用 `P1A_test_` 前缀，被官网提示“选手结果缺失，名称应为 pulse_predictions.csv 与 object_track_links.csv”。当前提交打包和代码入口已改用官网固定文件名；CSV 内的 `scenario_id`、`data_version` 列仍保留。

赛题正文的 `[场景编号]_[数据版本]_结果表名.csv` 规则继续用于本地历史实验文件，例如 `P1A_test_pulse_predictions.csv`、`m0_test_pulse_predictions.csv`。校验器默认 `prefixed` 模式兼容历史实验；提交前必须使用 `--filename-style platform --strict-filenames`。压缩包仅包含两张表，不套额外目录。

## 运行校验器

在比赛目录用 PowerShell 运行。示例中 `$results` 指向存放两张结果表的目录，按实际位置修改。校验器用 Python 3.11 或更新版本即可运行，使用标准库。

```powershell
$data = 'B04赛题初赛A榜测试数据'
$results = 'work/03_submission/p1a_test_v3'
python -X utf8 'work/00_data_contract/validate_results.py' --input-a "$data/初赛数据_A榜_A类传感器测试数据.csv" --input-b "$data/初赛数据_A榜_B类传感器测试数据.csv" --pulses "$results/pulse_predictions.csv" --links "$results/object_track_links.csv" --filename-style platform --strict-filenames
```

V2 测试批次使用 `B04赛题-赛题原理理解数据V2/testA.csv` 和 `B04赛题-赛题原理理解数据V2/testB.csv`，并将两个结果路径换为实际路径。校验输入为已生成或已解压的 CSV，支持 UTF-8 和 UTF-8 BOM。脉冲索引使用临时磁盘空间，正常退出时自动清理。可用 `--temp-dir` 指定有可用空间的已有目录。

- 检查两张表的列名和顺序、每条输入脉冲是否恰好出现一次、场景版本是否一致、局部和全局对象是否一致，以及 P1A/V2 的类别和状态取值。
- 检查每个融合对象是否出现在关联结果，`matched` 是否引用同批次已有航迹，航迹是否被多个对象占用，以及 `no_match` 的航迹编号是否留空。同时检查重复关联行和同一对象的相反关联状态。
- 同一对象对应多条不同航迹时给出提示，赛题正文只明确限制同一航迹对应多个对象。文件名默认不符时提示，开启 `--strict-filenames` 后按 `--filename-style` 指定的规则将不符判为错误。
- 退出码 `0` 表示校验通过，`1` 表示发现规则错误，`2` 表示文件、表头或运行问题。每类错误给出数量和少量样例。预测是否正确、得分和平台 ZIP 校验需另行核对。

## 校验器全量试跑记录

以下记录整理自 2026 年 11 月 28 日会话中的命令输出。样例结果表和临时索引当时写在临时目录，运行结束后已清理，工作区保留的是校验器和本文记录。

| 输入批次 | 样例结果的构造方式 | 脉冲覆盖 | 关联结果 | 当时的运行结果 |
| --- | --- | ---: | ---: | --- |
| V2 训练 | 用训练真值分组和标注，按 `target_id` 关联 B 表 | 401,649 / 401,649 | 4 行，3 个匹配 | 通过，约 3.4 秒 |
| V2 测试 | 按观测平台生成占位对象，固定类别 `R01` 和状态 `0`，对象均填 `no_match` | 526,199 / 526,199 | 2 行，均未匹配 | 通过，约 3.6 秒 |
| P1A 测试 | 使用相同的占位构造方式 | 8,600,592 / 8,600,592 | 4 行，均未匹配 | 通过，约 65.7 秒 |

同轮还使用了小型错误样例，确认重复或缺失脉冲、错误表头、无效航迹、航迹被多个对象引用等问题能够被检出。上述运行验证校验器在真实数据规模下的覆盖检查和规则检查。V2 基线的独立验收要求算法从观测数据生成结果，随后再调用校验器。

规则依据为[赛题详情 PDF](../../%28公开%29B04目标本体表征与多源数据融合赛题任务详情描述文档-11月15日.pdf)第 4–10 页及 [P1A 平台与型号手册](../../B04赛题初赛A榜训练数据/初赛数据A榜配套资料/%28公开%29D2_平台与型号手册.docx)、[P1A 传感器与观测说明](../../B04赛题初赛A榜训练数据/初赛数据A榜配套资料/%28公开%29D3_传感器与观测说明.docx)。实际表头、行数和标签状态以本地 CSV 核对结果为准。
