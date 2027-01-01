# 双曲空间降维中的距离与近邻排序

[阅读完整报告](Hyperbolic_RAP_Study.pdf) · [报告源稿](report/paper.tex) · [回到 AHP](../README.md)

## 后续研究

- [在随机矩阵中加入谱信息](spectrum/README.md) 推导偏差与方差的谱分配、归一化后高斯残差的有限维精确风险和四维临界现象。附 45 次主实验和 4096 次条件重抽。

- [如何从文档库的几何求出最优指数 p](exponent/README.md) 给出局部分数的闭式近似、确定性误差界，以及 Recall 和逆序率的连续全局经验优化。附 45 次新划分、128 点复现和反例。

- [同库比较与幂插值](bridge.md) 统一比较对称与非对称投影。独立复测中，仅在两个端点间按库内结果选择，九组等权 Recall@10 为 65.59%。扩大到九个指数后为 65.84%。
- [等半径候选的高斯换位概率](gaussian-order.md) 给出由三点 Gram 矩阵决定的一维积分。固定半径小实验中，输出为 8 维时，原第 10 和第 11 名的预测换位率为 49.27%，实测 49.24%。
- 两万篇文档的合成聚类对照见 [初测](fullpool.csv) 与 [新种子复测](confirm.csv)。复测中，完整候选池把 Recall@10 从 24.77% 提高到 37.45%。平均距离误差分别为 1.69% 和 1.70%。

## 第一版研究

配套 16 页报告。先读第 2 至 6 页的证明，再看第 13 页的选模与第 15 页的两万文档实验。报告中的百分数在 CSV 中按比例保存。所有模型只保留一个按行排列的 k×d 矩阵，Split 还要区分前部维数，Tangent 会改变半径。

## 快速复核

使用 Python 3.12，建议在解压后的工作副本中重跑。程序按同名覆盖该副本的 CSV、示例矩阵和补充文档中的自动生成表格。运行前可保留原压缩包作比对。

~~~bash
python -m pip install -r requirements.txt
python reproduce.py --quick
~~~

快速版无须真实数据。重做配对实验、基线、优化版本，检验梯度、谱下界、条件数分布、12 行历史实验一致性及接口。完整运行用 python reproduce.py，按单线程 BLAS 设置，可耗时数分钟以上。公开嵌入首次运行从 GitHub 下载到项目上一级的 data 文件夹，使用 SHA-256 校验。若已缓存正确版本则直接加载。此次计算从 GitHub 仓库取得原始文件，已核对文件散列与内容。未把第三方原始嵌入重新打包。各项指标的原始结果和合成小实验输入已在包内。

## 在自己的嵌入库上拟合

~~~python
import numpy as np
from deploy import fit_rap, project
from dataio import dataset
U,r,_=dataset('cluster',640,64,16,10,'../data')
A=fit_rap(U[:640],r[:640],16,method='Full',seed=10)
directions,radii=project(A,U[640:],r[640:])
~~~

U 每行是单位方向，r 是原空间的测地半径，曲率为 -c，默认 c=1。对单位庞加莱球 x，r=2 arctanh(||x||)。非单位球应按具体坐标约定换算。先去掉重复点，原点独立映到原点，零像需要换矩阵或扰动后重新验证。处理极高半径、近重合点和大量并列时应改用更稳健的对数分数和确定性的并列规则。Full 的双曲余弦分数对大半径小夹角可能有消减误差。参考实现使用双精度，适合报告中的数值范围。

- deploy.py 提供 Trace、PCA、Dist、Joint、Prox 和 Full。Full 适合需要在全库定义局部损失的场景，内存为锚点数乘库大小量级，百万级需再做流式分块。
- select_model.py 中 fit、score 和 experiment 展示库内拟合、独立验证及最后测试。新查询不参与拟合。选择后不再回填验证集。
- example.npz 为 64→16 聚类数据种子 10 的留出选择矩阵，distance 对应 Dist，retrieval 对应 Joint。参考库 512 点，128 个验证查询。full_A.npy 为 128→32 的 20000 点聚类库种子 2，使用 Full。可用 verify_full.py 重算。矩阵只适用于各自的坐标与训练分布。
- model.py 为距离、投影、迹松弛、稠密优化和基线实现。fullpool.py 与 confirm.py 在同一批锚点上扩大局部比较池。单独加入的有限差分和稀疏梯度对照用于检查实现。
- 训练版本都采用固定步数预算。主实验中三种优化方法均达到 40 步上限。status=1 对应迭代预算耗尽。没有据此声称收敛。不同 BLAS、CPU 与包版本可能影响非光滑优化路径。计时尤其依赖硬件。

## 结果索引

| 文件 | 内容 |
|---|---|
| pilot/ | 配对小实验脚本和输出，含全部原始矩阵、邻居列表及失败例 |
| small.csv | 小实验与新查询，3 种子，共 108 行 |
| dev.csv | 开发观察，种子 100。Prox 在此后加入 |
| main.csv | 9 组主实验，5 个种子，9 种方法，库内与样本外分开，共 810 行 |
| extra.csv、scale.csv | 压缩率、曲率和大库压力测试 |
| bounds.csv、weights.csv | 角目标下界及两种加权谱法。主实验的下界审计只取前 128 个拟合点，不能视为全库证书 |
| ablation.csv | 局部、集合、纯排序和正交初始化消融，剩余对照从 main.csv 取相同种子 |
| selection.csv | 选模协议。pickD、pickJ 是验证集选择标记，val 开头为验证指标，其余评价按测试查询计算 |
| fullpool.csv、confirm.csv | 第一次全候选实验及 3 个新种子复测。confirm 的非 Full 行只导出关键指标，其他列为空 |
| latency.csv | Python 调用下的批量与单点投影计时 |
| tables/ | 分组均值和样本标准差、报告用表和图 |
| checks.txt | 已运行的数值自检摘要 |
| report/ | XeLaTeX 源文件。包含生成时的表格与图，运行汇总脚本后可从 tables 复制更新。进入 report 后运行 xelatex paper.tex，需安装 Noto Serif CJK SC、Noto Sans CJK SC 和 DejaVu Serif |

db 排除查询自身，new 只查文档库。worst 是被评估点对中的实际最大相对误差。fit_ 开头的召回与逆序及 bound 列在拟合池上计算，同一组训练诊断值会随两种 side 重复写出。threshold 列为原第 K 与 K+1 距离中点的漏召比例上界，截断到 1。gap10 是第 11 与第 10 距离差除第 10 距离。perfect 是集合完全一致的查询比例。p90query 是逐查询平均误差的 90% 分位数。大型实验库内仅抽 384 查询。fit_s 不含生成数据与评估，Gaussian、Tangent 的零表示未计抽样时间。latency.csv 中 draw_us 另测一次矩阵抽取。

## 论文和数据

- [Liu 等，RAP，v1](https://arxiv.org/abs/2611.34298v1)
- [Benjamini 与 Makarychev，上半空间路线](https://arxiv.org/abs/0710.1343)
- [广义 Wielandt 不等式](https://arxiv.org/abs/1201.6294) 与 [典型角保持](https://arxiv.org/abs/1907.06166)
- [HoroPCA](https://proceedings.mlr.press/v139/chami21a.html) 与 [Nested Hyperbolic Spaces](https://arxiv.org/abs/2112.03402)
- [低秩相关矩阵](https://arxiv.org/abs/cond-mat/0403477)、[ADAGIO](https://arxiv.org/abs/1609.05388)、[Precision at the Top](https://proceedings.mlr.press/v37/kar15.html)
- [HoroPCA 的三个图嵌入](https://github.com/HazyResearch/HoroPCA/tree/main/data/embeddings)，文件名为数据名加 _50_poincare.npy，本地缓存简化为数据名加 .npy
- [Gensim 哺乳动物庞加莱词向量](https://github.com/piskvorky/gensim/blob/develop/gensim/test/test_data/poincare_vectors.bin)，1182 个词项，10 维

本研究由 AI 辅助完成数学推导、实现与数值探索，未复跑 RAP 论文的所有主表。结果不代表工业语义检索准确率。完整引用和局限见报告。
