# RAGBench 降维实验协议

本实验比较两个已有映射在真实文本上的表现。原始问题、文档和相关句键来自 RAGBench test。双曲坐标由以下固定流程生成，未使用 HyTE-H 训练权重。实验覆盖向量检索，不含生成器、LLM 裁判或 RAGAS 分数。

## 1. 数据和相关性定义

每个子集有独立的文档库与投影。将 test 中所有 `documents` 按完整原文精确去重，将 `question` 按完整字符串精确去重，顺序为首次出现顺序。每个问题在本子集全部文档上穷举检索。不同子集之间不共享文档。每个子集先对问题取平均，再对各子集等权平均。原始行、文档与问题计数见 [counts.csv](results/counts.csv)。

1. 对每一行，把 `all_relevant_sentence_keys` 中的键去掉首尾空白和末尾句点，再与 `documents_sentences` 的句键精确匹配。文档至少含一条匹配句才作为已知正例。未匹配键不根据前缀猜测，按行去重后的计数为 `unmatched`。
2. 同一问题重复出现时，对其候选文档和已知正例分别取并集。一篇文档只要有一次被标为相关，就按正例处理。未使用模型的回答文本。泛化表述的同名问题可能合并不同语境，CUAD 尤其明显，其每行仅附一篇文档。汇总中另报去掉 CUAD 的结果。
3. 未关联正例的问题仍用于近邻保持。评价标注检索时只用至少有一个已知正例的问题。只有原附带文档集合内同时出现正例与未标记文档的问题进入候选对评价。
4. 标注只覆盖每个问题的一部分语料，源自数据集的自动标注，未标注项不等于不相关。全库 Recall 统计已知正例的覆盖，nDCG 将未标记项记为零收益。它们无法评价全部语义相关性。原附带候选上的 AUC 不引入库中额外的未判断文档，但仍受标签噪声和候选选择偏差影响。

## 2. 从文本到双曲面

主实验使用 [potion-base-8M](https://huggingface.co/minishlab/potion-base-8M) 的 256 维预训练静态词元向量。用原分词器，不加特殊词元，不截断，忽略未知词元。覆盖全部 12 个测试子集。第二组使用 [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) 的 384 维上下文词元向量，使用量化 ONNX 模型，最多 256 个词元，保留特殊词元，去掉补齐位置。按长度稳定排序，每批 24 条。第二组仅覆盖 HypRAG 论文表中列出的 CovidQA、CUAD、DelucionQA、Emanual、ExpertQA。长文档截断与动态量化都可能影响结果。

记词元向量为 $h_i$，令 $t_i=\sqrt{1+\|h_i\|^2}$，提升到曲率 $-1$ 的双曲面。依照 HypRAG 第 4.3 节的加权思路，取等权、$p=1$，令

$$
(s,v)=\sum_i t_i^2(t_i,h_i),\qquad x=\frac{(s,v)}{\sqrt{s^2-\|v\|^2}}.
$$

这给出主设置 OEM。归一化时，求和与求均值的公共因子抵消。这里明确采用 Lorentz 范数重投影。编码器冻结，未作双曲对比训练。两种编码器均用相同规则处理问题与文档，不把原词向量的范数解释为经过监督学习的语义层级。

- **OEM128** 先按下节文档谱基取前 128 列，把 OEM 空间向量投影并缩放回各自原范数，然后两种方法共用同一份 128 维表示。该对照的近邻参照也是这份 128 维表示。它用于对应早期的 128 → 16 设置，已包含一次数据依赖的预处理，不能当作原生 128 维编码器测试。
- **Fixed** 沿用 OEM 方向并统一将双曲半径设为 1，此时原始排序等价于余弦相似度排序。**Mean** 直接以词元算术均值为双曲面空间坐标，再计算时间坐标。这两种对照都重新计算自身的高维近邻。
- 编码缓存中的三个切片依次为 Mean、$p=0$ 和 $p=1$。中间切片仅作缓存，不纳入报告。

## 3. 同一输入上的降维比较

记文档为 $(t_i,v_i)$，查询为 $(s,u)$。升序排列原分数 $g_i=st_i-u^\top v_i$。所有方法均使用相同文档库和精确检索，不用近似索引。文档按首次出现编号，分数相等时编号小者优先。

- **Full** 保留全部输入维度。**RAP** 在每个种子下用同一标准高斯矩阵投影查询与文档方向，各自恢复原空间范数。固定种子 0 至 9，按矩阵逐次计算指标后取均值，不对多次分数集成。对于同样的维数和种子，各领域使用同一随机矩阵。
- **AHP** 只用文档 Klein 坐标组成的矩阵（每行为 $v_i^\top/t_i$），取未中心化前 $k-1$ 个右奇异向量 $P$。计算 $st_i-(P^\top u)^\top(P^\top v_i)$。这是 [AHP 第 2 节](../AHP.pdf) 的等价排序分数。最后一维存储文档正交残差长度，查询对应坐标为零。每个设置抽查前 12 个查询的双曲面约束、评分等价性、残差界及全排序一致性。标签与查询均不用于拟合 $P$。
- **SameP_norm** 取与 AHP 完全相同的 $k-1$ 列，但两端分别归一化方向并恢复半径。**Klein_norm** 按相同规则取前 $k$ 列再归一化，是使用完整维度预算的谱投影基线。**ScoreK** 用 $k$ 列直接做未归一化双线性评分，不提供 $k$ 维双曲面上的两种映射。
- AHP 具备利用文档库的优势。RAP 的高斯矩阵不依赖文档，适合无离线拟合需求的设置。两者目标双曲维数相同，拟合成本不同。AHP 的稠密拟合时间为 $O(Nd^2+d^3)$，编码单个向量与 RAP 同为 $O(dk)$。本实验不主张线上运行速度提升。

## 4. 指标定义

| CSV 字段 | 解释 |
|---|---|
| overlap5、overlap10 | 降维前后前 K 名集合交集大小除以 K。参照为同一编码器、同一输入模式的 Full |
| top1 | 最高名次文档不变的问题比例 |
| boundary10 | 原第十名的分数仍优于原第十一名的比例。原始平局跳过，预测平局计一半 |
| rel_recall5、rel_recall10 | 每个问题前 K 名包含的已知正例数除以该问题的全部已知正例数 |
| hit10 | 前十有至少一篇已知正例的问题比例 |
| ndcg10 | 二元收益，按 1/log₂(名次+1) 折扣，用理想前十的折扣收益归一化 |
| candidate_auc | 每个问题在原配套候选中，已标正例排在未标记候选之前的文档对比例，平局计一半 |

[effects.csv](results/effects.csv) 中 delta 为 AHP 减去 RAP，won 按该领域 AHP 高于 RAP 十种子均值计数。low、high 是独立有放回重抽领域和 RAP 种子的配对差百分位区间（5000 次，随机种子 20270101），在每个抽到的领域和种子组合内保留方法配对。rap_seed_sd 为各 RAP 种子领域均值的样本标准差。该区间描述在现有领域与随机种子上重抽的波动，不估计编码器训练、未标注相关文档或领域外泛化的不确定性。仅五个领域时尤其应谨慎。未进行多重比较校正。

## 5. 复现

使用 Python 3.12，在本目录新建虚拟环境，安装本目录的依赖。首次运行需联网下载公开的 RAGBench test 文件与两个模型。具体版本及 SHA-256 见 [inputs.json](inputs.json)。下载器优先使用固定版本，若服务仅提供 main 则仍要求哈希相同。无需 API 密钥。下载完成后可离线运行。

```bash
python -m pip install -r requirements.txt
python prepare.py
python static_encode.py
python encode.py
python evaluate.py potion
python evaluate.py minilm
python summarize.py
python diagnose.py
```

若仅运行 12 个子集的静态编码实验，改用 `python prepare.py --potion-only`，跳过 `encode.py` 和 `evaluate.py minilm`，最后执行 `python summarize.py --potion-only` 和 `python diagnose.py --potion-only`。汇总会覆盖 results 中的同名文件。修改 MiniLM 模型或编码参数后，需移走 cached 目录以免复用旧缓存。不同推理后端、BLAS 和量化硬件可能导致微小差异。

## 6. 来源

- Friel、Belyi、Sanyal，[RAGBench 数据集与说明](https://huggingface.co/datasets/galileo-ai/ragbench)，CC BY 4.0。本文对原始 test 作去重、相关句键匹配与统计，仓库不重新分发原始文本、模型或嵌入。
- Madhu 等，[HypRAG](https://arxiv.org/abs/2602.07739)，第 4.3 节及 RAGBench 实验。本文只沿用其池化思路与五个子集范围，没有复现其训练、生成及判分流程。
- Liu 等，[Radial-Angular Random Projection](https://arxiv.org/abs/2611.34298)。本文按定义独立实现高斯 RAP，RAGBench 结果由本仓库测得。
