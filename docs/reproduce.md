# 复现流程 · Reproduction

[中文首页](../README.md) · [English](../README.en.md) · [数据字典](protocol.md) · [实验说明](../说明.md)

## 标准库核验 · Standard-library replay

在项目根目录使用 Python 3.11 或更新版本。以下命令读取随仓库交付的文件，全程离线。

```bash
python -B -X utf8 -m countermem --episode test-0001 --policy hybrid_replan_101
python -B -X utf8 -m countermem check
python -B -X utf8 -m countermem.check_extras
python -B -X utf8 -m unittest discover -s tests -v
```

The reference implementation replays sets, validates message provenance and disjointness, and checks the action sequences against the published metrics. The additional checker validates the development lock, 20 selected policies and both alternative SQL exports. NumPy enables vectorized tests.

## 重新训练 · CPU reproduction

记录环境为 Python 3.12.4、NumPy 2.5.5、PyTorch 2.9.1。训练使用两个 CPU 线程。仓库含冻结分数和模型检查点。若只需重新评测，可跳过数据生成、主实验训练和补充训练三条命令。重训在单独的仓库副本中进行，`--replace` 会重写该副本的模型参数及训练曲线。

Use a separate copy for a fresh run. The commands below overwrite generated data, models and reports in that copy. To rescore the supplied checkpoints, skip `dataset`, `train` and `calibrate`. Install the pinned CPU dependencies from a local wheel directory when working offline.

```bash
python -m pip install --no-index --find-links /path/to/wheels -r requirements.txt
python -m countermem.dataset
python -m countermem.train --replace
python -m countermem.evaluate
python -m countermem.fixed
python -m countermem.stress
python -m countermem.storage
python -m countermem.gradient
python -m countermem.directions
python -m countermem.calibrate --replace
python -m countermem.score_calibration
python -m countermem.figures
python -B -X utf8 -m unittest discover -s tests -v
```

主实验的 `--view lex`、`--view hybrid`、`--seed 101` 可分别限制训练范围。默认覆盖全部五个种子和两类特征。模型由线性权重和最后一行偏置组成，均用 NumPy 数组存储，加载时禁用 pickle。每个模型文件含 warm、sft、rtg、fixed、replan 五个数组。测试读取阶段核对训练输入、权重和批次摘要。

## 可选编码 · Optional local encoder

`data/qwen/logits.npy` 保存 12,960 × 8 个 float32 分数，训练使用前六列。若在本地 NVIDIA GPU 上重新计算，准备 Qwen3-4B-Instruct-2507 的模型目录与 [编码依赖](../requirements-encoder.txt)。推理使用本地 safetensors、BF16 和左侧填充，末位隐状态与 A 至 H 的输出权重做 float32 内积。

The supplied score cache supports the full CPU experiment. To regenerate it, run the next commands before CPU training. The local model must provide its tokenizer and safetensors.

```bash
python -m countermem.catalog
python offline_gpu.py --folder work/qwen --model /path/to/Qwen3-4B-Instruct-2507 --mode logits
python -m countermem.features
```

原始提示 SHA-256 为 `d2c31b9d3faf2919d42d3d43f1395ef0ed08756ecf826ee8400486baced7abd8`。完整的模型配置摘要、词表编号、系统提示和分数文件摘要见 [cache.json](../data/qwen/cache.json)。

## 同样本干预与精确梯度 · Matched interventions and exact gradients

[interventions.csv](../results/interventions.csv) 对四类检查点各做 108,800 次干预。先按同一组参数生成贪心动作表，再强制跳过某一轮。固定回放沿用事实后缀，重新决策回放依新槽状态重新查表。表中的后续步数是每条反事实轨迹所涉及的后续动作之和，一次省略可改变多步。

| 模型检查点 | 两种回报差不同的省略次数 | 重新决策改变的后续动作数 | 固定后缀的无效写入数 |
|---|---:|---:|---:|
| 字符 fixed | 10,074 | 19,770 | 52,452 |
| 字符 replan | 7,613 | 19,046 | 44,156 |
| 混合 fixed | 13,086 | 23,274 | 39,971 |
| 混合 replan | 7,511 | 21,070 | 40,152 |

[directions.py](../countermem/directions.py) 选择测试集中每槽恰好访问四次的全部等频会话，分别是 8 步 2 槽、16 步 4 槽、32 步 8 槽，各 68 段。策略只查看当前消息及目标槽是否为空，总回报可逐槽相加，因此可以拆成 952 个四步子过程。每个子过程用局部事件位集合表示状态，前向递推得到占用概率，反向递推得到动作价值 Q 与期望回报 V。

For an action a at state s, the exact replanned advantage is Q(s,a) − Q(s,SKIP). The fixed suffix requires an additional state pair (s,u). Let D be the expected reward gap when a policy follows the factual state s and applies each chosen action to both states. At the horizon D = 0. Stepping backward gives

```text
D_t(s,u) = Σ_a π_t(a|s) [
    r_t(s,a) − r_t(u,a)
    + D_{t+1}(T_t(s,a), T_t(u,a))
]
A_fixed(s,a) = r_t(s,a) + D_{t+1}(T_t(s,a),s)
```

跳过当轮后不改变状态，立即奖励为零。对每个状态的优势按动作分布减去期望值，乘以动作概率和状态占用概率，再通过线性层输入投影到参数空间。参考梯度直接用 Q 做相同计算。每个检查点分别沿参考梯度、固定后缀误差方向及一个随机方向做中心差分，步长为 10⁻⁵。30 次校验中最大绝对误差为 3.99 × 10⁻¹⁰。另一个独立的[三步例子](../countermem/gradient.py) 直接枚举全部 75 条合法路径。

## 补充校准 · Follow-up calibration

[calibration.json](../calibration.json) 固定三个候选。它们都把中心化动作分数除以 5，在对应的 6 × 6 权重块初始化单位矩阵，其余参数初始化为零。分数块和偏置相对初始值的平方和系数为 0.0025，词特征权重的平方和系数为 0.00001。

| 候选 | 词向量系数 | 额外正则 |
|---|---:|---|
| scores | 0 | 仅分数与偏置残差 |
| residual | 0.1 | 词特征与分数残差 |
| anchor | 0.1 | 再加 0.08 × KL(冻结分布 ∥ 当前策略) |

Each objective reuses the primary split, epoch counts, rewards, seeds, batches and rollout draws. Epoch selection maximizes development return independently per seed. Candidate selection sums the five development returns within each objective. Development ties favor the earliest epoch and the first listed candidate. The calibrated SQL export uses the higher-development-return counterfactual objective. [Selection hashes](../results/calibration/selection.json) precede [test evaluation](../results/calibration/evaluation.json).

检索召回率按参考检索中实际调用检索的比例计算，检索精确率按实际调用中确有检索请求的比例计算。二者只核对操作类型，严格读取率还要求返回完整正确的集合。

## 逐次读取 · Query handoff

| 文件 | lex 字段 | hybrid 字段 |
|---|---|---|
| [reads.jsonl.gz](../results/reads.jsonl.gz) | 主实验 replan | 主实验 replan |
| [reads_fixed.jsonl.gz](../results/reads_fixed.jsonl.gz) | 主实验 fixed | 主实验 fixed |
| [reads_calibrated.jsonl.gz](../results/reads_calibrated.jsonl.gz) | 主实验 fixed | 校准 fixed |

三份导出均按相同的 5,311 个 (episode, turn) 记录对齐。主实验中的最近提及基线只比较 4,619 次非空目标，查询触发由参考事件提供。跨项目组合方式见[联合 SQL 评测](../integration/README.md)。
