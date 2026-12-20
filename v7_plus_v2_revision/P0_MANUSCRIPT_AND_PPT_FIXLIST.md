# V7-Plus 5 项 P0 与 10 张 PPT 截图硬伤纠错清单

> 所有条款均基于仓库源码与冻结 CSV 逐行核查；Stage 2 Kaggle V2 实验回传后，只需补入 `Rat1P-Mono`、单因素消融与外部基准表格即可完成最终投稿版定稿。

---

## 一、5 项 P0 审稿硬伤替换口径

| 编号 | 原表述问题 | 修正后的权威表述（中文） |
| :--- | :--- | :--- |
| **P0-1 数据血缘** | 未明确交代 4,444 条与 UC-RAIL / Asensio-Delgado 2022（4,396 条）的重叠关系 | 「本数据集核心 HFC-2739 子集源自 UC-RAIL 数据库（Asensio-Delgado 等，*Sep. Purif. Technol.* 2021，DOI: `10.1016/j.seppur.2021.119363`）之 `Table S3. VLE HFCs`，补充基准参考 Chu 等（*Green Chem. Eng.* 2024）。鉴于与 Asensio-Delgado 2022（4,396 条）共享同一原始数据库来源，两数据集存在高度可能的记录级重叠，本文不将其声称为完全独立的实验语料，而聚焦于严格化学组分外推协议与物理边界可靠性。」另注：12 种冷媒对应 12 个互异 InChIKey；1,403 条 LORO 记录中含 13 对 `R152a+[emim][Tf2N]` 吸附/脱附可逆平行测量，对应 **1,390 个唯一热力学状态**。 |
| **P0-2 `Rat1P` 求导** | 漏掉 $P(\partial s/\partial P)$，误称「代数保证 100% 压力单调」 | 原版 `Rat1P` 中 $s=s(P,T,\text{structure})$，正确偏导为 $\frac{\partial\hat{x}_1}{\partial P}=\frac{s+P(\partial s/\partial P)}{(1+Ps)^2}$，**代数上仅保证 $0\le\hat{x}_1<1$ 与 $\hat{x}_1(0)=0$**，`35/35` 等温线与 `288/288 + 287/287` Autograd 符号仅属**经验验证**。**（V2 升级：`Rat1P-Mono` 剔除 `P, P_r` 后严格满足 $\partial s/\partial P\equiv 0$，可证明全域 $\partial\hat{x}_1/\partial P>0$。）** |
| **P0-3 吸收循环工况** | `0.50→0.20 MPa` 与标准循环 `P_gen ≥ P_abs` 矛盾，却称「高温高压发生器」 | 主表切换为物理自洽的**等压 `0.40 MPa (25→90°C)`** 与 **加压发生器 `25°C/0.35 MPa → 74.9°C/0.887 MPa`**，统一叠加短链（`≤C4`）与耐水解（排除 `[BF4]/[PF6]`）工业准入过滤；原 `0.50→0.20 MPa`（`R134a`）和 `0.80→0.30 MPa`（`R32`）更名为「**TSA/PSA 降压辅助脱附参考工况**」。 |
| **P0-4 `AD95` 术语** | 多处误称为「马氏距离（Mahalanobis distance）」 | 源码 `run_v7_plus_thermo_ad_cycle_f.py` L300–305 实际计算 `sqrt(mean(((z - z_mean)/z_std)^2))`（仅使用对角方差，不含 $\Sigma^{-1}$），统一正名为「**标准化均方根欧氏距离（standardized RMS Euclidean distance）**」。 |
| **P0-5 Bootstrap 抽样单位** | 未声明按单状态抽样、忽视等温线组内相关性 | 明确说明原表为状态级重采样（`N=1,390 / 384 / 575`），并同步报告 **`table_v2_cluster_bootstrap_significance.csv`** 中按 `(cat, ani, ref)` 离子对簇及 12 折制冷剂簇的分簇 Bootstrap 95% CI 与 Wilcoxon 检验。 |

---

## 二、补充查实的其他稿件与 PPT 截图硬伤

1. **「V6 发生器 0/391 通过（全部越界失效）」出处核正**：
   - 真实来源为 `run_v7_plus_desktop_benchmark_parity.py` L278 / L429 的 **加压发生器压力测试（`25°C/0.35 MPa → 74.9°C/0.887 MPa`）**，其原注记为 `V6-Henry Ref: 0 / 391 positive (mean dx = -0.424)`——失败原因是 **脱附方向反转（Δx < 0）**，**并非** `0.50→0.20 MPa` 工况，也**并非**「全部数值越界」。同步需修订 `manuscript_full_zh.md` L243/250、`build_chinese_docx.py` L910/933、`06_reviewer_qa_cheat_sheet.md` L41 与 PPT Slide 9。
2. **PPT 图 1 (`22.1×`)**：注明「`Batch=32` 批量筛选吞吐量提速 `22.1×`（`33.74 s → 1.53 s`）；单样本 CPU 延迟为 `12.86 → 7.60 ms`（`1.69×`）」。
3. **PPT 图 2/3 (`越界` 列)**：拆开「越界次数」与「R32 精度崩溃」。`1403-LORO` 汇总表中 `V6` 的 `viol_total` 为空值，明确记录 `21` 次越界的是 `Stage2-599 [5.0, 10.0] MPa` 高压段。
4. **PPT 图 4/5 (Figure 1A/B)**：图 1A 标注为 **5-seed Mean**（非 Ensemble）；图 1B 注明 `Stage2-599` 未绘制 `ExtraTrees`/`V6-Henry` 的原因（V2 `stage2c` 跑完后直接补齐柱子！）。
5. **PPT 图 6 (`强项：未知骨架/外部高压`)**：改为「未知季𬭸骨架（`Clean-C1`）与极高压段（`≥5 MPa`）消除越界」；如实说明 `[2.0, 5.0) MPa` 段 `F4 RMSE=0.3835` 高于 `V6-Henry (0.3297)`。
6. **PPT 图 7 (`V7-A 95.6%`)**：显式加注「早期无物理头探索对照，≠ 最终 V7-Plus F4」（最终 F4 注意力退化为 `0.500/0.500`，`Clean-C1 graph_reliance = 35.6%`）。
7. **PPT 图 8 (`100% 压力单调`)**：按 P0-2 改写（待 V2 `Rat1P-Mono` 跑通后再升级为严格数学保证）。
8. **PPT 图 9 (Slide 6 排版与术语)**：修复 `B1` 行文字重叠；将 `C1` 严格校对为「**季𬭸（Phosphonium，含磷）阳离子**」，禁止写成「季铵」。
9. **IG 完备性误差范围**：正文/摘要不得只写 `0.5%–0.6%`，须如实列出完整范围：**`Clean-C1: 0.61%`、`LORO-R134a: 0.51%`、`LORO-R32: 20.83%`**。
10. **GPT 重构稿第 12 页配图错位**：将第 12 页误放为 `Benchmark 04/05/06`（`Figure_V7Plus_10`）的图 6 换回真正的 `Figure_V7Plus_9_Thermo_AD_and_CycleF.png`。
