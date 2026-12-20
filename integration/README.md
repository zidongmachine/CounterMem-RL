# 将记忆载荷编译为 SQL 范围

[逐题命中位](outcomes.jsonl.gz) · [组合与输入指纹](manifest.json) · [汇总](summary.json) · [对照实例](examples.json)

将 4,619 个有非空参考范围的读取位置，与 1,536 道 SQL 测试题按固定随机种子 511709 排列配对。按写入轮次编号生成数据分区，每个分区有单独的订单、件数和价格。读取到的事件集合编译成 `AND s.segment IN (...)`，每组查询都在三份 SQLite 实例上执行，并用独立 Python 算术核算。

严格成功要求模型读出完全相同的范围、三个结果都与参考查询相等，并且所有工具动作正确。对照使用相同的 5 个种子。recent 取同槽最近出现的载荷，lex 和 hybrid 为固定后缀反事实的词特征及混合特征策略，replan 为重决策反事实混合策略。expected 使用参考范围，衡量查询与工具模块的表现。

| 组 | 查询策略 | 工具提示 | 记忆读取 | 范围正确 | 工具正确 | 严格成功 | 多条目严格成功 |
|---|---|---|---|---:|---:|---:|---:|
| A | base | 原提示 | recent | 56.98% | 0.00% | 0.00% | 0.00% |
| B | sft | 原提示 | recent | 56.98% | 95.08% | 52.85% | 0.00% |
| C | branch | 原提示 | recent | 56.98% | 94.06% | 52.14% | 0.00% |
| D | base | 元技能 | recent | 56.98% | 57.61% | 26.39% | 0.00% |
| E | branch | 元技能 | recent | 56.98% | 78.86% | 44.06% | 0.00% |
| F | branch | 元技能 | hybrid | 70.32% | 78.86% | 53.83% | 37.26% |
| G | branch | 原提示 | hybrid | 70.32% | 94.06% | 64.34% | 45.05% |
| H | branch | 元技能 | lex | 41.14% | 78.86% | 31.28% | 14.95% |
| I | branch | 原提示 | lex | 41.14% | 94.06% | 37.68% | 17.74% |
| J | sft | 原提示 | hybrid | 70.32% | 95.08% | 64.83% | 45.21% |
| K | base | 原提示 | hybrid | 70.32% | 0.00% | 0.00% | 0.00% |
| L | branch | 原提示 | expected | 100.00% | 94.06% | 91.55% | 91.24% |
| M | branch | 原提示 | replan | 50.95% | 94.06% | 46.79% | 34.64% |
| N | branch | 元技能 | replan | 50.95% | 78.86% | 39.05% | 28.94% |

手册仅进入第三步起的工具回执。前两步仍由同一个模型选择聚合式和区域。G 和 M 分别将固定回放与重决策接入同一查询流程，C 为最近一条基线。F 和 N 进一步加入技能手册。

在 1,088 段会话上按整段重采样 2,500 次，保留同一会话和题目配对内的所有种子。每道 SQL 配对 3 或 4 次，第二个区间同时对会话与 SQL 题号独立重采样，以双方出现次数的乘积作为权重。单位为百分点。

| 对照 | 差值 | 会话聚类 95% 区间 | 双向聚类 95% 区间 |
|---|---:|---:|---:|
| G-C | +12.20 | [+10.72, +13.71] | [+9.84, +14.58] |
| M-C | -5.35 | [-7.11, -3.57] | [-8.24, -2.48] |
| G-I | +26.66 | [+25.40, +27.93] | [+24.60, +28.77] |
| F-G | -10.52 | [-11.40, -9.69] | [-12.43, -8.64] |
| N-M | -7.75 | [-8.48, -7.02] | [-9.27, -6.27] |
| J-G | +0.49 | [+0.26, +0.71] | [+0.01, +0.95] |
| L-G | +27.21 | [+25.94, +28.47] | [+25.40, +29.15] |
| M-G | -17.55 | [-18.50, -16.57] | [-19.11, -15.90] |

```bash
python integration/joint.py verify
python integration/joint.py prompt --model /path/to/Qwen3-4B-Instruct-2507
python integration/joint.py eval
```

第一条仅依赖已打包的逐题记录和 NumPy。后两条为联合复测，需将三个仓库并列放置，并按各自主协议生成模型参数、行动预测、锁定手册和读取日志。

## English

A memory operation selects a set of event IDs. The integration test compiles them into a SQL filter, executes three databases and checks scope, values and all tool decisions together. The last two columns show the strict joint success rate over all nonempty reference reads and over multi-value reads. Paired intervals use memory episodes as clusters. Verification is standalone. Full replay expects the other two repositories as siblings with their local outputs available.
