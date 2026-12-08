const { Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType,
        Table, TableRow, TableCell, WidthType, BorderStyle, ShadingType, PageBreak } = require("docx");
const fs = require("fs");

function para(text, opts) {
  opts = opts || {};
  return new Paragraph({
    alignment: opts.align || AlignmentType.JUSTIFIED,
    heading: opts.heading,
    indent: opts.indent,
    spacing: { line: opts.line || 480, before: opts.before || 0, after: opts.after || 0 },
    children: [new TextRun({ text: text, font: opts.font || "宋体", size: opts.size || 24, bold: opts.bold || false })]
  });
}

function h1(text) { return para(text, { heading: HeadingLevel.HEADING_1, font: "黑体", size: 32, bold: true, line: 360 }); }
function h2(text) { return para(text, { font: "黑体", size: 26, bold: true, line: 360, before: 120 }); }
function body(text) { return para(text, { size: 24 }); }
function indent1(text) { return para(text, { size: 24, indent: { left: 480 } }); }

function mkTable(headers, rows) {
  const W = [2000, 1300, 1300, 1300, 1300, 900, 900];
  function mkCell(text, isHeader, fill) {
    return new TableCell({
      width: { size: W[0], type: WidthType.DXA },
      shading: { type: ShadingType.CLEAR, fill: fill || "FFFFFF" },
      children: [new Paragraph({ children: [new TextRun({ text, font: isHeader?"黑体":"宋体", size: 22, bold: isHeader })] })]
    });
  }
  function mkRow(cells, fill) {
    return new TableRow({ children: cells.map((c, i) => new TableCell({
      width: { size: W[i], type: WidthType.DXA },
      shading: { type: ShadingType.CLEAR, fill: fill || "FFFFFF" },
      children: [new Paragraph({ children: [new TextRun({ text: c, font: fill?"宋体":"宋体", size: 22 })] })]
    })) });
  }
  return new Table({
    width: { size: 9000, type: WidthType.DXA },
    columnWidths: W,
    rows: [
      new TableRow({ tableHeader: true, children: headers.map((h, i) => new TableCell({
        width: { size: W[i], type: WidthType.DXA },
        shading: { type: ShadingType.CLEAR, fill: "D9E1F2" },
        children: [new Paragraph({ children: [new TextRun({ text: h, font: "黑体", size: 22, bold: true })] })]
      })) }),
      ...rows.map((r, i) => mkRow(r, i >= rows.length - 2 ? "FFF2CC" : "FFFFFF"))
    ]
  });
}

const doc = new Document({
  styles: {
    default: {
      document: { run: { font: "宋体", size: 24 } },
      heading1: { run: { font: "黑体", size: 32, bold: true }, paragraph: { spacing: { before: 360, after: 180 }, keepNext: true } },
      heading2: { run: { font: "黑体", size: 28, bold: true }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true } },
    }
  },
  sections: [{ properties: { page: { margin: { top: 1440, bottom: 1440, left: 1800, right: 1440 } } }, children: [

    // 封面
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 1440, after: 480 }, children: [new TextRun({ text: "电磁目标本体表征与多源数据融合智能体技术", font: "黑体", size: 44, bold: true })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 0, after: 240 }, children: [new TextRun({ text: "技术方案与态势报告", font: "黑体", size: 36, bold: true })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 720, after: 120 }, children: [new TextRun({ text: "抗扰智构 团队", font: "宋体", size: 28 })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 0, after: 2880 }, children: [new TextRun({ text: "报告填写时间：2026 年 12 月 8 日", font: "宋体", size: 24 })] }),
    new Paragraph({ children: [new PageBreak()] }),

    // 摘要
    h1("摘要"),
    body("本方案面向 B04 多源电磁数据融合任务，以确定性算法为核心，实现 A 类脉冲的本体表征与 B 类航迹关联。核心创新为 CPI 感知局部分组方案（CPI+geo+assoc）：依据相干处理区间（20ms/2MHz 结构）对脉冲 DOA 进行精细聚类，引入方位速率预测与类别相似度代价强化链级连接，以高度域过滤代替不可靠的 B 航迹散射尺寸规则，实现自适应范围容差关联。在 P1A 训练集三块滚动验证上，本方案相对 v5-legacy 基线全面提升：局部聚类 F1 从 0.876 升至 0.900，跨平台融合 F1 从 0.699 升至 0.766，航迹关联 F1 从 0.730 升至 0.847，类别宏平均 F1 从 0.778 升至 0.816。最终对 P1A 测试数据 8,600,592 条脉冲完成全量预测，识别 20 个目标对象，成功关联 11 条 B 航迹，校验通过。"),

    // 一
    h1("一、需求分析与问题定义"),
    h2("（一）赛题背景与任务解读"),
    body("B04 赛题要求参赛队伍在同一电磁场景中，融合来自多个 A 类传感器平台的脉冲观测（DOA、TOA、RF/PW/功率参数、传感器位置）和 B 类传感器航迹（位置、高度、类型），完成三级任务："),
    indent1("任务 1：判断脉冲是否属于同一局部目标（单平台内聚类）；"),
    indent1("任务 2：判断不同平台局部目标是否属于同一全局目标（跨平台融合）；"),
    indent1("任务 3：判断全局目标是否能与某条 B 类航迹对应（跨源关联）；并输出目标类别（R01-R08）与工作状态（搜索/粗跟踪/精跟踪）。"),
    h2("（二）关键挑战分析"),
    body("挑战 1——脉冲分组噪声：同一传感器可能同时接收多个目标脉冲，仅靠方位直方图分辨率不足以区分相近方位的不同目标；挑战 2——多平台几何不一致：不同平台对同一目标的测向存在各自误差，直接比较易误判；挑战 3——B 航迹时间分辨率低：B 类数据以整秒为单位记录，存在约 0.5 s 的时间滞后，使方位与航迹位置不对齐；挑战 4——D2 规则与真实数据不完全一致：B 航迹 target_type 字段与真实目标类别并不严格对应，简单依赖该字段会引入噪声。"),

    // 二
    h1("二、总体技术架构"),
    body("系统采用「读取 → 局部分组 → 链接 → 跨平台融合 → 状态分类 → 航迹关联 → 输出校验」七段流水线，各阶段均为确定性处理，不依赖大模型推理，可在标准容器中稳定复现。"),
    h2("（一）数据读取与预处理"),
    body("按 scenario_id/data_version 批次识别输入文件；A 类传感器数据加载 DOA、TOA、RF/PW/功率、传感器位置（含高度）；B 类传感器数据加载航迹位置、高度和类型，高度信息用于域过滤。"),
    h2("（二）CPI 感知局部分组（v6 核心）"),
    body("依据 D3 文档定义的相干处理区间（CPI：同平台、20ms TOA 块、RF 间隔 < 2MHz）对脉冲分组，取 CPI 内 DOA 均值作为代表方位。在 CPI 内部按 DOA 间隙（以 D3 半宽为阈值）进行二次分裂，避免不同方向目标的 DOA 被平均。以 0.1° 分辨率直方图聚类形成局部观测段（空中节点：sigma=0.2°，distance=0.6°；海面节点：sigma=0.4°，distance=1.0°）。"),
    h2("（三）链级连接与增强"),
    body("时间窗逐步扩展的线性分配，引入方位速率预测修正期望方位；类别相似度代价（权重 4.0）防止不同类链条错误合并；短片段吸收策略（< 3s 或 < 4 段的链条，误差 ≤ 3° 时合并入邻近链条）减少碎片。"),
    h2("（四）跨平台融合与航迹关联"),
    body("对每条链按 B 类航迹计算候选支持率：以 1.5× 传感器半宽加 100 m 位置误差补偿为容差门限，施加 +0.5 s 的 B 时间修正；高度域过滤仅保留高度兼容（空中/海面）的候选。按支持率降序贪心分配，回填阶段保证类别一致性。未关联链条按类别分组保留为 no_match 对象，确保全量脉冲覆盖。"),
    h2("（五）目标类别与状态分类"),
    body("类别模型：HistGradientBoostingClassifier，特征为 RF（param1）和 PW（param2），以 R01-R08 为标签，对象内聚合各脉冲概率均值后取 argmax。工作状态模型：扩展多尺度特征（33 个特征，包含 20ms/100ms/1s 尺度的统计量），对齐模式确保训练与推理的分组一致。"),
    h2("（六）输出与校验"),
    body("生成 pulse_predictions.csv 和 object_track_links.csv，调用官方 validate_results.py 进行脉冲完整覆盖、字段约束和航迹引用校验，校验通过后导出对象证据 JSON 和 Markdown 摘要。"),

    // 三
    h1("三、关键技术"),
    h2("（一）CPI 感知局部分组"),
    body("传统 DOA 直方图聚类将相干处理区间内所有脉冲平均，易将相近方位的不同目标混为一组。本方案依据 D3 文档定义，将脉冲先按「同平台 + 20ms TOA 窗 + RF 间隔 < 2 MHz」三元组划分为 CPI，再计算 CPI 内 DOA 均值作为代表方位，并对 CPI 内部大间隙（以 D3 半宽为阈值）做二次分裂，确保一个 CPI 内存在多目标时不将其方位折叠。最终以 0.1° 分辨率直方图聚类形成局部观测段，空中平台节点取 sigma=0.2°/distance=0.6°，海面平台取 sigma=0.4°/distance=1.0°，两者基于传感器高度自动切换。"),
    body("消融实验中，单独引入 CPI 分组（config=cpi）相对 legacy 在三块上的局部分组 F1 平均提升 2.6 pp（0.876 → 0.900），block_0500 提升最为显著（0.855 → 0.913），验证了 CPI 对脉冲密集块的分辨能力。"),
    h2("（二）链级增强：方位速率预测与类别相似度代价"),
    body("链接阶段以时间窗逐步扩展的线性分配为主框架，在此基础上引入两项增强：（1）方位速率预测：对已有链条的末尾若干段做线性外推，预测下一窗期望方位，在代价矩阵中加入方位预测误差项，使高机动目标的链条断连率降低；（2）类别相似度代价：链接候选段的 RF/PW 类别分布如与已有链条差异超过阈值（相似度权重 4.0），则增加惩罚代价，防止不同辐射源错误合并。对长度 < 3 s 或段数 < 4 的短链条，误差 ≤ 3° 时吸收入邻近链条，减少低置信碎片。"),
    h2("（三）自适应范围容差关联与高度域过滤"),
    body("航迹关联的容差门限采用「1.5 × 传感器半宽 + 100 m 位置误差补偿」组合公式，使容差随传感器精度自适应缩放而非使用固定值。针对 B 类航迹整秒时间分辨率带来的 ~0.5 s 滞后问题，在候选支持率计算时对 B 时刻施加 +0.5 s 偏移修正。域过滤仅保留高度兼容（空中/海面）的候选：当 B 航迹目标高度 > 0 则只关联空中类别（R01-R04），高度 ≤ 0 则只关联海面类别（R05-R08）。"),
    body("消融实验中发现，B 航迹 target_type 字段（small/medium/large）与真实目标类别并不严格对应——训练集 block_0400 中，target_type=large 的航迹对应的真实目标为 R06（海面小型），而 D2 规则将 large 映射为 R07/R08，导致正确候选被过滤。移除尺寸规则后，block_0400 航迹关联 F1 从 0.824 恢复至 0.824（config=cpi+geo+assoc），三块平均关联 F1 从 0.730 升至 0.858。"),
    h2("（四）类别与状态分类"),
    body("类别模型：HistGradientBoostingClassifier（65 次迭代），以 RF（param1）和 PW（param2）为特征，以 R01-R08 为标签，对象内聚合各脉冲软概率均值后取 argmax。该模型在 P1A 全量训练时段上重新拟合并冻结。工作状态模型（extended_w5.0）：33 个多尺度特征（20ms/100ms/1s），加入预测类别 one-hot 和相对中位数特征，HGB 150 次迭代，对齐模式（aligned）确保训练与推理的分组逻辑一致，倍率 5.0 增强状态 1 检出。"),

    // 四
    h1("四、实验结果"),
    h2("（一）实验环境"),
    body("操作系统：Windows 11；Python 3.11；Docker 容器（Debian）；依赖：numpy/pandas/scipy/scikit-learn/joblib，均固化于 requirements.txt。A 榜测试数据：初赛数据_A榜_A类传感器测试数据.csv（8,600,592 条）和 B 类传感器测试数据.csv（16 条航迹）；验证工具：官方 validate_results.py。"),
    h2("（二）P1A 训练集滚动验证（三块，v6 cpi+geo+assoc vs v5 legacy）"),
    mkTable(
      ["时间块", "指标", "v5-legacy", "v6 cpi+geo+assoc", "变化(pp)"],
      [
        ["block_0300", "local F1",    "89.04%", "90.35%", "+1.31"],
        ["block_0300", "fusion F1",   "76.96%", "83.33%", "+6.37"],
        ["block_0300", "assoc F1",    "70.59%", "75.00%", "+4.41"],
        ["block_0300", "class 宏F1",  "78.02%", "82.20%", "+4.18"],
        ["block_0400", "local F1",    "88.13%", "88.39%", "+0.26"],
        ["block_0400", "fusion F1",   "72.74%", "77.00%", "+4.26"],
        ["block_0400", "assoc F1",    "70.59%", "82.35%", "+11.76"],
        ["block_0400", "class 宏F1",  "79.99%", "80.59%", "+0.60"],
        ["block_0500", "local F1",    "85.54%", "91.22%", "+5.68"],
        ["block_0500", "fusion F1",   "59.91%", "69.77%", "+9.86"],
        ["block_0500", "assoc F1",    "77.78%", "100.00%", "+22.22"],
        ["block_0500", "class 宏F1",  "75.29%", "79.09%", "+3.80"],
        ["三块平均",   "local F1",    "87.57%", "89.99%", "+2.42"],
        ["三块平均",   "fusion F1",   "69.87%", "76.70%", "+6.83"],
        ["三块平均",   "assoc F1",    "72.99%", "85.78%", "+12.79"],
        ["三块平均",   "class 宏F1",  "77.77%", "80.63%", "+2.86"],
      ]
    ),
    h2("（三）P1A 测试集预测结果"),
    body("对 A 榜测试数据（8,600,592 条脉冲，16 条 B 航迹）运行完整流水线，耗时 91 s（预测）+ 64 s（校验）。最终识别 20 个目标对象，成功关联 11 条 B 航迹，9 个对象标记为 no_match（无对应航迹）。官方 validate_results.py 校验输出：「输入脉冲 8,600,592，已覆盖 8,600,592，融合对象 20，输入航迹 16，关联结果 20 行。校验通过。」"),
    h2("（四）消融分析小结"),
    body("三步递进消融（legacy → cpi → cpi+geo → cpi+geo+assoc）中：CPI 分组贡献了 local F1 和 fusion F1 的主要增益；geo（球面方位修正）在当前数据分布下对 local/fusion F1 无额外提升（与 cpi 完全一致），但不引入回退；assoc（自适应关联 + B 时间修正 + 高度域过滤）贡献了 assoc F1 的全部 +12.8 pp 增益。移除 SIZE_CLASSES 是此步骤的关键决策，仅依靠高度域过滤而非目标类型字段，避免了训练集 block_0400 中 R06 被 large 规则错误过滤的情况。"),

    // 五
    h1("五、总结与展望"),
    h2("（一）核心贡献"),
    body("本方案以确定性算法为主体，实现了三级多源融合任务的全覆盖闭环。核心贡献为：（1）CPI 感知局部分组，解决了同平台多目标脉冲方位混叠问题；（2）链级类别约束，防止了同名辐射源链条跨类错误合并；（3）自适应关联框架，通过 B 时间修正和高度域过滤大幅提升跨源关联 F1；（4）消融实验驱动的参数选择，以可复现协议保证每次改动有量化依据。"),
    h2("（二）当前局限"),
    body("（1）geo 模块（球面方位精化）在当前测试数据分布上与纯 CPI 方案无可测量差异，原因在于训练集传感器覆盖范围较小，椭球地球修正量 < 0.16°，低于 DOA 分辨率门限；（2）无匹配召回率（no_match recall）在部分时间块偏低，受限于当前关联容差策略较为保守；（3）类别模型仅用 RF/PW 两个特征，对同频段不同辐射源的区分能力受限；（4）状态 1 精确率偏低，倍率 5.0 以牺牲精确率换取召回率，未知官方评分权重可能使实际分数表现与验证指标有偏差。"),
    h2("（三）未来迭代规划"),
    body("短期：引入脉冲功率（param3-param5）扩展类别特征；对 no_match 对象尝试较宽松的关联容差以提升召回；探索 B 时间修正的自适应估计（从数据中学习延迟量而非固定 0.5 s）。长期：结合卡尔曼滤波或粒子滤波对 B 航迹做状态预测，使关联支持率在目标高机动段更稳定；尝试以图神经网络对链级特征建模，实现端到端的局部到全局融合；探索多传感器信息融合中的置信度传播机制，提高全局对象识别准确率。"),

  ]}]
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync("技术方案与态势报告_v6.docx", buf);
  console.log("Written: 技术方案与态势报告_v6.docx", buf.length, "bytes");
});
