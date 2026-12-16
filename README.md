# RSI for MoE dispatch

这是一个可审计的最小 Harness 自改进实验。四个发送端向四个接收端分发模拟词元，程序根据以往调度的成本修改下一轮的策略树和候选特征优先级。无需下载数据、模型或 API 密钥。全程使用 Python 标准库。这里的时间都是仿真 tick，不能解释为 GPU 实测加速。

## 快速复现

使用 CPython 3.12（验证版本 3.12.14），在仓库根目录运行以下命令。Windows 可将 python 换成 py -3.12。

~~~sh
python -m unittest -v
python run.py --out rerun
python analyze.py rerun
python run.py --aligned --out rerun_aligned
python analyze.py rerun_aligned
python verify.py
~~~

最后一步比对两组重跑结果与随仓库给出的 22 个输出文件。若只想查看已提交的结果，可运行 python analyze.py 或 python analyze.py aligned。每轮完整树和修改信息保存在 trace_0.json 至 trace_9.json，分种子汇总在 scores.csv。无需安装第三方依赖。

## 闭环在何处发生

1. run.py 的 workload 生成 4×4 计数矩阵。evaluate 在相同输入下评估 cyclic、greedy、fluid 三种调度。每个端口每 tick 传 1 个词元。代价包含假定的计划开销，未测设备运行时间。
2. improve 从仅有 cyclic 动作的根节点开始。propose 只读训练反馈，每轮挑一个特征，遍历可行叶子和分割点，分别给左右子树选择代价最小的动作。叶子至少 12 条，最大深度 5。每轮只提交一个补丁。
3. 验证成本严格降低才保留新树。credit 记录各特征的近期收益，未选中的优先级每轮整除 2，所选特征写入本轮非负验证收益。前五轮遍历特征，此后偶数轮按优先级提案，奇数轮按原序轮转。相同优先级选靠前者。循环上限 16 轮。评分器、动作定义和学习规则固定。
4. 每个种子拟合完所有变体再创建两套测试数据。用历史反馈训练一棵决策树属于有限的策略优化。只有后续搜索也依赖历史收益这一部分触及改进过程本身。本实验不支持模型权重发生更新或系统具备开放式自我改写的结论。

## 如何核验一次回退

打开 results/trace_0.json 的 adaptive 列表。第 4 轮沿 RL 分支，以 window ≤ 48 提议划分，训练集总成本下降 583，验证集总成本从 100719 升至 100736，accepted 为 false。比较第 3 和第 4 轮 tree，两者一致。第 5 轮再用 pair_pct 提案。test_run.py 中的 test_replay_and_rollback 会独立重算每轮候选及验证值。可用以下命令格式化轨迹。

~~~sh
python -m json.tool results/trace_0.json
~~~

树用空字符串表示根，L 表示小于等于阈值，R 表示大于阈值。splits 记录特征编号和阈值，actions 记录动作编号，编号顺序见 run.py 的 FEATURES 与 ACTIONS。tokens 是每行总数，peak_pct 是最大列和相对行和的百分数，density 是非零格数，window 是可重叠时间，pair_pct 是最大单格占行和的百分数。整数百分数向下取整。

## 结果与对照

主实验取 10 个种子，单个种子按 768 / 384 / 768 / 768 划分训练、验证、同分布测试和偏移测试。主实验随机排列热点，aligned 让非共享热点与循环调度相位对齐。偏移测试同时将共享热点概率从 0.35 提至 0.85，将可拆分调度的假定计划成本从 98 提至 196。两个因素的影响不可由该组单独拆分。

|方法|同分布均值|偏移均值|
|---|---:|---:|
|cyclic 固定循环|322.014|372.009|
|greedy 大流优先|269.414|373.554|
|fluid 可拆分匹配|319.199|523.600|
|adaptive 闭环|261.111|361.202|
|fixed 轮转提案，仍更新树|261.109|361.116|
|shuffled 打乱训练输入和成本的对应关系，保留真实验证|269.378|373.502|
|ungated 仅看训练增益接纳，优先级仍用验证反馈|261.019|361.047|
|oracle 逐样本事后最小值|257.882|358.613|

同分布下 adaptive 相对 greedy 节省 3.08%。固定提案与自适应提案差异很小，不能把收益归功于修改提案顺序。对齐反例中 adaptive 与 cyclic 同为 253.454。analyze.py 打印的配对差等于对照减去 adaptive，正值表示闭环成本更低。95% 区间采用 10 个种子差值的 t 区间，未作多重比较校正。p95 为每个种子内的最近秩分位数。

## 适用范围

模拟器能对三个动作做全信息反事实评估，真实系统一次通常只能运行一个动作。忽略路由计算、策略推断开销、缓存、网络干扰与梯度同步，未执行真实 MoE 训练。验证集反复使用，保留的树仍可能过拟合。若修改生成器、预算或代价，请使用新的独立测试种子，保留原始结果便于对照。

研究背景可见 [STOP](https://arxiv.org/abs/2310.02304)、[Darwin Gödel Machine](https://arxiv.org/abs/2505.22954) 和 [FAST](https://www.usenix.org/system/files/nsdi26-lei-yiran.pdf)。本仓库为独立简化模拟，不复现这些论文的系统或性能。
