# 第五轮：滚动验证、全时间段训练与正式产物

## 复现顺序

从项目根目录使用已安装科学计算依赖的 Python 运行：

```powershell
$taskPython = Join-Path $env:LOCALAPPDATA 'Codex/b04-baseline-env/Scripts/python.exe'
& $taskPython -B -X utf8 work/02_algorithm/iterate_v5.py protocol
& $taskPython -B -X utf8 work/02_algorithm/iterate_v5.py fold --fold block_0300
& $taskPython -B -X utf8 work/02_algorithm/iterate_v5.py fold --fold block_0400
& $taskPython -B -X utf8 work/02_algorithm/iterate_v5.py fold --fold block_0500
& $taskPython -B -X utf8 work/02_algorithm/refine_v5.py protocol
& $taskPython -B -X utf8 work/02_algorithm/refine_v5.py run
& $taskPython -B -X utf8 work/02_algorithm/refine_v5.py coherent-protocol
& $taskPython -B -X utf8 work/02_algorithm/refine_v5.py coherent
& $taskPython -B -X utf8 work/02_algorithm/iterate_v5.py select
# 将配置和滚动结果提交 Git，再查看历史留出段。
& $taskPython -B -X utf8 work/02_algorithm/iterate_v5.py holdout
& $taskPython -B -X utf8 work/02_algorithm/iterate_v5.py final
& $taskPython -B -X utf8 work/03_submission/build_release_v5.py code
& $taskPython -B -X utf8 work/03_submission/抗扰智构_code_v5/src/main.py --data-root B04赛题初赛A榜测试数据 --out-dir work/03_submission/p1a_test_v5 --evidence-dir work/04_report/p1a_test_v5_evidence
& $taskPython -B -X utf8 work/03_submission/build_release_v5.py results
& work/environment/test-b04-container.ps1 -Dataset P1ATest -PackageVersion v5
& work/environment/test-b04-container.ps1 -Dataset P1ATest -PackageVersion v5 -SkipBuild -MockGateway
```

上述命令不上传官网。`holdout` 的模型只拟合 09:06:10 之前的数据；`final` 才拟合整个官方训练文件。
既有模型缓存只供当前已记录的数据和算法复跑。更换数据、算法或选择规则时应另建实验版本和目录，不能直接复用这些缓存。
打包入口拒绝覆盖已有同版本包，避免同名文件内容变化。

## 验证口径

- 外层三段按时间向前滚动；A 和 B 使用相同验证区间。训练仅来自该段开始之前。
- 全部训练观测提供上下文；最后按类别×状态最多 30,000/层抽样拟合。这里的“完整训练”指读取全部公开训练时间段，不能理解为每条脉冲都进入最后的模型拟合。
- 状态特征分组使用训练内部三折交叉预测的类别，不使用 target_id 或真实类别。内部交叉拟合可使用同一外层训练段内较晚时间块。
- 离线整批处理会使用同一观测批次中的前后脉冲，不声称实时因果预测。
- 外层分段共享同一试验及目标实例；历史最终留出段已在旧迭代中查看过，不能作为跨试验泛化或独立盲测证明。
- 选择准则、容许退化范围及有限候选在 `protocol.json` 预先固定。代理分只是本地排序工具，不是官方总分。

## 文件含义

- `protocol.json`：首轮选参前固定的时间边界、候选和取舍规则。
- `refinement_protocol.json`：首轮失败后，依据开发段错误诊断追加的两个几何保护候选；选择规则不变。属于训练内部自适应开发，不宣称全部候选在首轮之前已预设。
- `block_*/metrics.json`：每段的训练规模、验证规模及各候选分项指标。
- `block_*/trained.joblib`：每段仅在过去数据上拟合的模型；大二进制不纳入 Git。
- `coherent_protocol.json`：最后一个对象候选，联合分配多平台航迹并要求同一航迹类别一致。
- `selected_config.json`：只根据滚动段选出的正式配置。
- `historical_holdout/`：冻结之后的历史留出复核；不能再据此改本轮配置。
- `final/`：完整 P1A 训练集重训模型和输入、配置、代码的追溯记录。
- `release_report.md`：完成后的结论、改进和退化、产物与限制。

## Git 版本管理

- `baseline-before-v5` 标签保留此前状态；本轮在 `iteration/v5-rolling` 分支推进。
- 代码、配置、验证指标、报告和发布清单提交 Git；CSV、模型权重和 ZIP 保留本地，使用 SHA-256 对应版本。
- 本轮正式版完成后打发布标签。后续修改先从发布版本创建新分支，使用新的实验目录和提交包版本号。
- 当前仅建立本地仓库；没有配置或推送远程仓库。
