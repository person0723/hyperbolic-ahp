# 双曲检索的非对称降维（AHP）

[阅读完整 PDF](AHP.pdf) · [LaTeX 源稿](AHP.tex) · [实验说明](experiment/README.md) · [汇总结果](experiment/summary.csv)

目标是为固定双曲文档库选取一个低维子空间，保留新查询对文档的相对排序。文档用一个附加坐标存储投影残差长度，查询将该坐标置零后归一化。全文给出映射、误差恒等式、子空间最优性、近邻召回下界、随机化方案与反例。

## 由文档点云生成随机方向，每篇文档单独选取子空间

[实验与代码](ragbench/random_charts/README.md) · [误差与随机矩阵推导](ragbench/random_charts/THEORY.md)

在 Potion 的 12 个测试领域，每篇文档用 64 字节存时间、13 个系数和方向掩码。共享矩阵用 8 位整数存储，查询计算 58 个方向。前十重合率达到 64.11%，标注 Recall@10 达到 51.41%。这是按存储预算评测的非对称索引，放宽了所有查询和文档必须共用一个 16 维双曲空间的限制。

## 连续补偿实验

[数学推导](ragbench/interpolation/THEORY.md) · [验证曲线、测试结果与复现代码](ragbench/interpolation/README.md)

从 AHP 到完全归一化，逐步补回投影损失的长度。Potion 256 → 16 维时，按原前十重合率选出的补偿强度为 0.3862，测试重合率从 44.55% 升至 48.74%。按相关文档召回率选出的强度为 0.7903，测试 Recall@10 从 29.88% 升至 43.58%。两项使用不同参数，均只用验证集选取。

## RAGBench 真实文本实验

[实验报告与逐领域对照](ragbench/README.md) · [复现协议](ragbench/PROTOCOL.md) · [全部汇总](ragbench/results/summary.csv)

在 12 个 test 子集的 Potion 256 → 16 维实验中，AHP 的原前十重合率为 44.55%，RAP 为 25.16%。按已知相关文档计的 Recall@10 则分别为 29.88% 和 35.33%。只看 HypRAG 报告的五个子集，换用 MiniLM 384 → 16 维时，该召回率分别为 44.22% 和 38.58%。这组真实数据说明，保持原邻居与找回相关文档需要分别评价。双曲表示由冻结编码器与 OEM 式池化构造，未使用 HyTE-H 训练权重。原 PDF 和合成实验保留为原始研究笔记。

## 合成实验

从 128 维降到 16 维，每组文档 1024 篇。每种半径设定有 8640 次查询，各分布等权。Recall@10 衡量降维前后十近邻集合的重叠比例。

| 半径 | 方法 | 全局顺序保持率 | 第 10 和 11 名的顺序保持率 | Recall@10 |
|---|---|---:|---:|---:|
| 均匀分布于 [2,4] | RAP | 89.11% | 51.28% | 38.98% |
| 均匀分布于 [2,4] | AHP | 98.38% | 53.95% | 67.76% |
| 固定为 3 | RAP | 66.87% | 49.97% | 15.54% |
| 固定为 3 | AHP | 87.28% | 50.60% | 23.87% |

结果只覆盖合成分布。投影最小化特定的加权分数误差，第一近邻仍可能改变。若只做内积评分，16 方向的直接评分对照在变半径时达到 68.08%。若关注文档间几何，详见 PDF 第 6、10 节。

## 编译文档

AHP.tex 是完整论文式笔记源稿，图形用 TikZ 绘制，无外部图片依赖。请安装 TeX Live、fontspec、TikZ、Noto Serif CJK SC、Noto Sans CJK SC。运行两次 `xelatex AHP.tex` 以生成书签。若无这些字体，直接替换源稿中的 setmainfont 和 setsansfont 即可。

## 数值复现

进入 experiment 目录。已附逐组结果，无需重新跑即可查看。重新生成 CSV 会覆盖同名文件，建议在副本中运行。Python 3.12.16、NumPy 2.3.5、SciPy 1.17.0，主脚本使用四或五个进程。可先将 OPENBLAS_NUM_THREADS 和 MKL_NUM_THREADS 设为 1。

```sh
python order.py > order.csv
python summary.py
python lift.py > lift.csv
python docpairs.py
python docstats.py
python verify.py
```

- 第 1–5 节的矩阵构造见 order.py 中 projection 与 lift。设 eps=op_eps=0 得确定性版。projection 的随机旋转版本要求 2h≤d。脚本为实验写作，使用适合本批半径的平方差公式计算残差。对非常小的残差可按正文第 7 节显式计算。
- 第 8–9 节用 summary.csv 和 seed_intervals.csv。更细的列定义见 experiment/README.md。RAP 是按文中映射实现的比较基线，没有调用论文作者的程序。绘图读数保留两位小数。
- 第 10 节使用两个额外实验。lift.csv 中 exact15 对应确定性 AHP，raw_mae 是降维后查询与文档距离的 MAE，corrected_mae 是校正 MAE。RAP 和 PCA 不做此项校正。margin_cert 是通过区间检查的查询比例。
- docpairs.csv 无表头，按顺序为文档数、分布、种子、等半径标记、方法、平均原距离、平均压缩距离、平均绝对误差、平均相对绝对误差、相对绝对误差的 95% 分位、文档近邻图 Recall@10。same 是同一投影后方向归一化。正文仅取文档数 1024 的数据，72 为附加测试。
- verify.py 对比两次独立评分程序的召回，运行第 6 节反例 2，并对 17280 个查询检查定理 3 用到的两步不等式。它是数值检查，数学证明见正文。

## 延伸研究 · 对称 RAP 与 AHP 的同库比较

- [双曲空间降维研究报告，16 页](symmetric-rap/Hyperbolic_RAP_Study.pdf) 与 [代码、原始结果、复现指南](symmetric-rap/README.md)
- [同一批新查询上比较 AHP、PCA、Full 及幂插值](symmetric-rap/bridge.md)，含 5 组合成分布与 4 组冻结双曲嵌入。上文表格对应原始 AHP 实验，两套协议的绝对数字不宜混用。
- [高斯 RAP 下相同半径候选的换位概率](symmetric-rap/gaussian-order.md)，给出有限维一维积分、推导与数值验证。

第一版 AHP 文件与实验目录保留不变。补充研究由 AI 辅助推导、编程和测试，尚未经独立同行审查。
