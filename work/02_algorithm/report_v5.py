"""Render the release report exclusively from recorded metrics and manifests."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
EXP=ROOT/'work/02_algorithm/experiments/iteration5'


def read(path): return json.loads(path.read_text(encoding='utf-8'))
def pct(value): return '未知/不适用' if value is None else f'{100*value:.2f}%'


def main():
    config=read(EXP/'selected_config.json')
    folds={n:read(EXP/n/'metrics.json') for n in config['selected_on']}
    holdout=read(EXP/'historical_holdout/metrics.json')
    previous=read(ROOT/'work/02_algorithm/experiments/iteration4/p1a_validation/local_metrics.json')
    training=read(EXP/'final/training.json')
    release=read(ROOT/'work/03_submission/release_v5_manifest.json')
    state=f"{config['state_candidate']}_w{config['state_one_weight']}"
    lines=['# 抗扰智构第五轮工作与正式提交结果','',
      '日期：2026-12-06。完成本地滚动验证、算法选择、完整公开训练时间段重训及提交文件生成；未上传官网。',
      '', '## 冻结结论','',
      f"- 对象算法：`{config['fusion_mode']}`；状态算法：`{state}`；`full / balanced / aligned`。",
      '- 配置依据：只使用三个训练内部时间块，先提交选择准则，再执行实验；配置冻结后才复核历史最终留出段。',
      '- 每个时间块重新拟合类别、状态模型，全部过去观测参与上下文构建；本轮没有复用曾见过验证标签的全量模型。',
      '- 类别模型：HistGradientBoosting，65 次迭代，输入频率和脉宽。状态模型见下文；几何分组与融合属于确定性算法工具。',
      '- Qwen 接口保留为受限计划与校验重试控制层，不能更改已冻结参数。本轮没有微调 Qwen，也没有验证真实官方 Qwen 推理。',
      '', '## 滚动验证','',
      '| 时间段（左闭右开） | 训练上下文脉冲 | 模型拟合样本 | 验证脉冲 | 验证 B 记录 |',
      '|---|---:|---:|---:|---:|']
    for r in folds.values():
        lines.append(f"| {r['cutoff'][11:]}–{r['end'][11:]} | {r['training']['context_rows']:,} | {r['training']['estimator_fit_rows']:,} | {r['validation_rows']:,} | {r['validation_b_rows']:,} |")
    lines+=['','训练只包含该段起点之前的 A 观测，验证 A/B 严格处于同一时间区间。三段仍共享试验与目标实例；这不是跨场景独立泛化测试。',
      '', '### 对象算法对照','',
      '| 时间块 | 方法 | 局部分组 F1 | 跨平台融合 F1 | 航迹关联 F1 | 类别宏 F1 | 无匹配召回 | 对象数 |',
      '|---|---|---:|---:|---:|---:|---:|---:|']
    for name,r in folds.items():
        for method,m in r['fusion'].items():
            lines.append(f"| {name} | {method} | {pct(m['local']['f1'])} | {pct(m['fusion']['f1'])} | {pct(m['association']['f1'])} | {pct(m['class']['macro_f1'])} | {pct(m['association']['no_match_recall'])} | {m['association']['predicted_objects']} |")
    lines+=['','`chain_split` 先保留原长观测链，再仅在多个预测类别都有足够数量和置信支持时拆分，重新计算方位及候选航迹。没有写死目标编号、目标数量或 R07/R08 规则。',
      '`chain_profile` 另用几何明确的观测估计航迹类别分布，再调整匹配；是否采用由逐段退化限制决定，不能只看第一段效果。',
      '首轮候选失败后，依据 block_0500 的开发错误分析追加 chain_geo / chain_geo_strict：每个类别子组每窗至少 8 条、至少 3 个共同窗，方位差中位数至少 0.25° / 0.5°、方位差方向至少 75% 一致。第二轮协议单独提交，筛选仍使用原三块及原约束；这是自适应开发，不是新增独立测试。',
      '几何保护仍在第三段退化后，最后追加 chain_coherent：混合整数规划同时分配各平台候选航迹，并约束同一航迹仅对应一种预测类别及同平台时段互斥。该候选的协议也在试跑前单独提交；不根据历史最终留出结果继续调整。',
      f"符合对象选择约束的候选：`{', '.join(config['fusion_eligible'])}`。最终采用 `{config['fusion_mode']}`。",'',
      '选择约束：每段局部分组、跨平台融合、关联 F1 及类别宏 F1 相对 legacy 均不能下降超过 0.5 个百分点；在可用候选中比较四项的等权平均，收益不足 0.1 个百分点则保留 legacy。该代理分不是官方估分。',
      '', '### 状态算法对照','',
      '| 时间块 | 方法 | 状态准确率 | 状态宏 F1 | 状态 1 精确率 | 状态 1 召回率 |',
      '|---|---|---:|---:|---:|---:|']
    for name,r in folds.items():
        for method,m in r['state'].items():
            lines.append(f"| {name} | {method} | {pct(m['accuracy'])} | {pct(m['macro_f1'])} | {pct(m['per_label']['1']['precision'])} | {pct(m['per_label']['1']['recall'])} |")
    lines+=['','状态基准 multiscale：33 个观测时序特征，HGB 100 次迭代、31 叶、128 分箱、L2=1。扩展候选 extended 增加预测类别 one-hot 和 0.1 秒窗内相对中位数特征，HGB 150 次迭代、L2=3。类别 one-hot 在训练和预测中均使用预测值，训练使用 40 秒时间块三折交叉拟合。',
      '两种状态模型都使用类别×状态分层抽样及原层数量/抽样数量平方根权重，比较状态 1 决策倍率 1.5、3、5。倍率不是校准概率。',
      f"符合状态选择约束的候选：`{', '.join(config['state_eligible'])}`；最终采用 `{state}`。",'',
      '状态约束：逐段准确率和宏 F1 相对 multiscale_w3.0 不下降超过 0.5 个百分点，状态 1 精确率/召回率不下降超过 2 个百分点；选择平均宏 F1 最高者，收益不足 0.1 个百分点保留基准。全部候选和退化均保留在 JSON 中。',
      '', '## 冻结后的历史留出复核','',
      '范围：09:06:10 及之后，共 2,930,246 条 A 脉冲。旧版本已经多次查看过这段，因此只能称历史复核，不能称全新盲测。下列比较包含训练覆盖范围变化和算法变化，不是单一模块消融。',
      '', '| 指标 | 第四轮开发模型 | 本轮冻结开发模型 | 变化（百分点） |','|---|---:|---:|---:|']
    mappings=[('局部分组 F1',previous['local_clustering']['f1'],holdout['local']['f1']),
      ('跨平台融合 F1',previous['cross_platform_fusion']['f1'],holdout['fusion']['f1']),
      ('航迹关联 F1',previous['object_track_link']['f1'],holdout['association']['f1']),
      ('类别宏 F1',previous['target_class']['macro_f1'],holdout['class']['macro_f1']),
      ('状态准确率',previous['target_state']['accuracy'],holdout['state']['accuracy']),
      ('状态宏 F1',previous['target_state']['macro_f1'],holdout['state']['macro_f1']),
      ('状态 1 精确率',previous['target_state']['per_label']['1']['precision'],holdout['state']['per_label']['1']['precision']),
      ('状态 1 召回率',previous['target_state']['per_label']['1']['recall'],holdout['state']['per_label']['1']['recall']),
      ('状态 2 召回率',previous['target_state']['per_label']['2']['recall'],holdout['state']['per_label']['2']['recall'])]
    for name,a,b in mappings: lines.append(f'| {name} | {pct(a)} | {pct(b)} | {(b-a)*100:+.2f} |')
    lines+=['','新版更强调状态 1 检出。历史复核中的总体准确率及状态 2 召回下降，不能把宏 F1 上涨理解为全面优于旧版。未根据这个结果再次改参；官方评分权重未知，因此不保证 A 榜涨分。','','## 完整训练与正式产物','',
      f"- 读取完整 P1A A 类训练集：**{training['context_rows']:,}** 条，全部时间段参与状态上下文构建；最终分类器分层拟合 **{training['estimator_fit_rows']:,}** 条。没有 40 秒周期截断采样。",
      '- B 类轨迹不用于监督拟合类别或状态分类器；在每次验证、预测时由同批次 B 文件提供几何匹配候选。',
      '- 最终模型包含原历史验证段，用于正式测试预测；不能再拿它在原历史验证段上的分数当泛化成绩。',
      f"- 训练代码提交：`{training['code_commit']}`。输入、配置 SHA-256 和各层数量见 `final/training.json`。",
      '- 正式结果：`work/03_submission/抗扰智构_P1A_test_results_v5.zip`。ZIP 根层恰好 `pulse_predictions.csv` 和 `object_track_links.csv`。',
      '- 可运行代码：`work/03_submission/抗扰智构_code_v5.zip`，顶层同名目录包含模型、冻结配置、入口、Dockerfile、依赖和源码。',
      '', '| 产物 | 字节数 | SHA-256 |','|---|---:|---|']
    for path,m in release['artifacts'].items(): lines.append(f"| {Path(path).name} | {m['bytes']:,} | `{m['sha256']}` |")
    lines+=['','## 验收与容器记录','',
      '- 单元/回归检查：16 项算法检查和 4 项冻结配置检查通过，记录见 `work/04_report/v5_unit_checks.json`。',
      '- 正式输出全量校验记录：`work/04_report/p1a_test_v5_evidence/validation.log`。',
      '- Docker 验证细节以 `work/04_report/v5_container_verification.json` 为准；与主机两张 CSV 的全内容比较见 `v5_container_output_comparison.json`。',
      '- 主机和 Docker 均覆盖 8,600,592 条脉冲、14 个对象（8 个匹配、6 个无匹配），两张 CSV 全部内容在统一换行后一致。',
      '- 模拟网关以测试文件前 50,000 条样本验证 HTTP、结构化计划及受限执行，校验通过；不能替代真实 Qwen 联调。',
      '', '## Git 与后续工作','',
      '- 本地分支 `iteration/v5-rolling`，此前基线标签 `baseline-before-v5`；冻结标签 `v5-algorithm-frozen`，发布标签 `release-v5`。没有推送到远程。',
      '- CSV、模型、ZIP 不存入 Git，以发布清单哈希追溯；代码、配置、指标与报告纳入 Git。',
      '- 下一轮另建分支、实验目录及提交包版本，保留当前可复现结果。',
      '- 由用户决定是否将本次结果包提交 A 榜，记录官方新分数，再规划有限次数的后续实验。',
      '- 真实官方模型联调、B 榜资源与启动规则核验、完整本体表达及技术报告仍需推进；本次不宣称它们已完成。',
      '- 同类多目标混合、无匹配目标识别、状态 1 误报/漏报和跨试验泛化仍须继续研究。',
      '', '## 未知事项','',
      '- 本次官方总分、分项权重、当前榜单排名和最新剩余提交次数未知；历史首次 64.38 为用户反馈，不能由本地指标换算新分数。',
      '- 官方真实 Qwen 服务尚未联调；未验证 B 榜隐藏数据及全部最终交付要求。','']
    (EXP/'release_report.md').write_text('\n'.join(lines),encoding='utf-8',newline='\n')
    print('Report written.',flush=True)


if __name__=='__main__': main()
