# 写作风格参考：Humanoids 2025 Best Oral Paper Finalist

**论文**: *Physically Consistent Humanoid Loco-Manipulation using Latent Diffusion Models*
— Taouil, Zhao, Dai, Khadiv (TUM/NYU), Humanoids 2025 **Best Oral Paper finalist**（见
`dancefleet/notes/humanoids_bestpaper_study.md` Part 2 finalists 列表），arXiv:2504.16843，8 页 IEEE 双栏。
本地 PDF: `_local/reference_paper_ldm_locomanip.pdf`（已验证 8 页有效）。
选它的理由：best-paper study 里点名的 finalist 中**唯一**同时命中我们主题的
（whole-body trajectory optimization + physical consistency + retargeting 环节 + **纯仿真验证**——
和我们一样没有真机，却仍进了 best-oral 决选，是我们最有参照价值的样本）。

## 1. Abstract 结构
一段 ~9 句，节奏是：做什么（用 LDM 生成人-物交互场景引导规划）→ 怎么做（从生成图像抽
contact + robot config，喂进 whole-body TO）→ 怎么验（仿真、多个 long-horizon 场景、
"extensive analysis"）→ 结论句（LDM 信息能生成 physically consistent 轨迹）。
**显著特点：全文摘要零定量数字**——不堆百分比，靠"first pipeline / physically
consistent / long-horizon"这类能力词收束。

## 2. Introduction 铺陈（短，仅 2 段 + bullets，占 p1 左栏大半）
- **段1**（动机漏斗）：humanoid 替代人的大图景 → 难点（高维不稳定动力学、long-horizon
  loco-manip 无法 scale）→ 转机（人形与人同构 + 生成模型能产人类行为）→ 缺口
  （生成结果不守物理，但可以**引导**优化）。一段完成"大→难→机会→缺口"。
- **段2**（我们做什么）：一段话概括 framework（LDM 合成场景，无需 ad hoc heuristics
  或标注数据，retarget 后进 TO 出物理+几何可行轨迹）。
- **贡献列表**：3 条 bullet，每条一句话：① "first, to the best of our knowledge"
  的 pipeline 声明；② 与 whole-body TO 的集成；③ 仿真验证 + extensive analysis with
  baselines。无数字、无子弹套子弹。

## 3. Related Work：独立 §II，紧跟 Intro，约 0.6–0.75 页
按方法家族组织 3 大段（classical planning/control → DRL → imitation learning/teleop），
每段末尾一句"为什么它做不了 long-horizon humanoid loco-manip"把矛头引回自己。
不放表格（我们 humenoids 版也删掉了 related-work 表，一致）。

## 4. 图表密度：6 图 + 1 表 / 8 页（图大而少）
- Fig1 teaser：p1 右栏 6 格快照网格；Fig2 pipeline 总览**通栏近半页**（p3 顶）；
  Fig3/4 方法环节小图；Fig5 四联曲线图（结果）；Fig6 **通栏半页**消融柱状图阵列，
  放在**最后一页顶部**、参考文献绕排其下。
- 只有 1 张表（Table I：全部 cost 项 + 公式 + 权重数值，可复现性姿态拉满）。
- 风格 = "少而大、hero 图敢占半页"；定量结果宁可画图（Fig5/6）不列表。

## 5. 贡献列表怎么写
3 条、每条一句、动词开头（introduce / integrate / validate），第一条抢 "first" 优先权，
最后一条永远是 evaluation。数字全部留给正文。

## 6. 实验章组织（§V，~1.5 页）
开头两段先立**路线图**："First, we demonstrate… Second, we perform an ablation…
Third, we carry out…"——读者未读先知有 3 个实验。随后小节标题全部写成**结论句**：
*A. Physically Plausible Trajectories*、*B. Geometry Improves Contact Transfer*、
*C. Keyframes Reduce Penetration*（C 内再分 1) S1、2) S2、3) Discussion）。
主结果 = 提出法 vs naive baseline 的对比曲线，消融各占一小节。

## 7. Limitations：**不单列**
局限全部折进 Conclusion 第二段的 future work（真机部署、去掉 high-level plan 假设），
以"Future work will focus on…"的口吻出现，不设防御性清单。

## 8. 结论长度
§VI 仅两小段（~150 词）：段1 复述做了什么+验证结论，段2 future work（兼当 limitations）。

## 9. 数学密度
14 组编号公式全部集中在 §IV（TO formulation），带 (2a)–(2d) 子编号约束组；
方法叙事段（§III）几乎无公式。无定理/命题环境。

---

## 我们的稿子 vs 它（速览对比）

- **Limitations**：它折进 future work 不单列；我们单列 Limitations 于 Conclusion 前——
  对我们这种"诚实分析型"论文，单列是**优势**（reviewer 找得到），保留不改。
- **摘要数字**：它零数字靠能力词；我们摘要带多个统计量——分析型论文数字就是卖点，
  保留，但学它的克制：每个数字在摘要只出现一次、砍掉可移入正文的公式/t 统计量
  （我们 7-23 的摘要重写已经做了这一步，方向验证正确）。
- **小节标题句式**：它实验小节标题全是结论句（"Keyframes Reduce Penetration"）；
  我们 §IV-D "corrections are null-space-aligned far beyond chance" 已同款——可检查
  其余小节（AMASS、oracle）是否也能改成 finding 句，最后一轮 polish 值得做。
- **实验章路线图段**：它开篇 "First… Second… Third…" 一段列全实验清单；我们实验节
  若还没有这样一段 2–3 句的导览，加上成本极低、可读性收益大。
- **图表密度**：它 6 图 1 表、hero 图敢占半页 + 末页大图绕排参考文献；我们 3 图 3 表
  偏"表重"。8 页已锁死不必重排，但 camera-ready/arXiv 版可考虑把 Fig4（kinematic
  ceiling hero）放大到通栏半页——finalist 的经验是 hero 图值得版面。
- **理论装置**：它无任何定理环境、纯工程叙事也能进决选；我们的 Proposition 1 是
  超出该场档均值的形式化——保留，但正文围绕它的解释要像它一样口语化（venue 是
  hardware/systems 会，证明放紧凑、直觉给足）。
