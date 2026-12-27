# V3.6 本地开发指南

V3.6 是数据采集与评价层的版本。底层仍是 [V3.4](https://github.com/yw-lan/three-tank-leaching-sim/tree/700e373bd5f95eb59fd6108a6b292922ecdf83b2/V3)，因此 `V3.VERSION` 仍返回 `3.4.0`。单独运行 `python -m V3` 仍走原演示入口。下文的命令才会启用成熟接管、正式采集或配对评价。

**建议第一次开发先用训练库前 96 条。** 正式归档保留 192 条。已有 V3.5c 正式数据包时，可直接跳到第 3 节，无需再次生成数据。[本轮验收记录](../results/v36/REPORT.md)列出了实测数据、响应和闭环复核的范围。

## 1　环境与运行位置

从仓库根目录运行，或者只复制大写 `V3` 到一个新工作目录，在其上一级启动 Python。无需安装旧版环境。数据、模型和结果建议放到 `V3/runs/` 下，Git 已忽略该目录。所有示例使用不同输出名，重复试验请换目录名。目录与脚本路径可含中文，建议使用 UTF-8。

Windows PowerShell 首次安装如下。在已有仓库内可跳过克隆步骤。若 PowerShell 不允许激活环境，直接使用虚拟环境中的解释器即可。

```powershell
git clone https://github.com/yw-lan/three-tank-leaching-sim.git
cd three-tank-leaching-sim
py -3.12 -m venv .venv
$env:PATH = "$PWD\.venv\Scripts;$env:PATH"
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -m pip install -r V3/requirements.txt
python -m unittest discover -s V3/tests -v
```

Linux 或 WSL2 下，在同一仓库根目录运行以下命令。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install -r V3/requirements.txt
python -m unittest discover -s V3/tests -v
```

参考环境为 Linux、CPython 3.12、NumPy 2.3.5、单线程 BLAS。下文带 `--fast` 的命令使用 V3.4 自带的 GCC 动态编译加速，需 Linux 或 WSL2、可用的 `gcc` 和允许加载共享库的临时目录。原生 Windows、macOS 或无编译器时，**删除命令里的 `--fast`** 即使用原 Python 仿真路径。长轨迹运行会慢得多。已生成的 NPZ 可直接跨平台读取，NumPy 训练无需 GCC。跨平台重新训练可能因浮点运算差异产生不同权重。

## 2　先用独立小样本跑通全部接口

以下命令生成 2 条训练、1 条验证和 1 条测试主轨迹，另有 1 条配对替换。种子 36901–36904 与正式库隔离。每条仍运行五天。模型只训练 10 步，分数没有性能含义。

```bash
python -m V3.offline.generate --smoke --workers 2 --fast --out V3/runs/smoke
python -m V3.offline.verify V3/runs/smoke
python -m V3.offline.train V3/runs/smoke --out V3/runs/smoke_model --size 2 --pools mix --inits 11 --steps 10
python -m V3.offline.benchmark V3/runs/smoke_model --seeds 36904 --hours 1 --fast --output V3/runs/smoke_score.csv
```

检查 `SMOKE` 标记和 `summary.json`。小样本不参加正式验收。`--workers` 表示进程数，默认 1，按 CPU 与内存调整。Windows 下把并行调用放进自己的脚本时请使用 `if __name__ == "__main__":` 保护入口。

## 3　取得正式离线库

**已有 V3.5c 数据包**，将五个文件 `train.npz`、`valid.npz`、`test.npz`、`replacements.npz`、`pair_index.txt` 解压在同一个目录，例如 `V3/runs/formal`。直接运行下面的 verify 命令。旧包不要求有新的 manifest。

**从种子生成**，从下面两条命令开始。正式包约 148 MiB，运行时请预留至少 1 GiB 临时空间和足够内存。仿真进程与归档进程分开，采集完成后才发布数据目录。中途异常不会把部分数据标成正式集。

```bash
python -m V3.offline.generate --size 192 --workers 6 --fast --out V3/runs/formal
python -m V3.offline.verify V3/runs/formal --reference
```

普通 `verify` 会检查数据字段、形状、时间对齐、奖励、边界、配对初始历史及外生流量，并核验新包的清单与文件校验和。`--reference` 还会对解压后各数组的数值指纹逐一核对 [V3.5c 参考值](reference.json)。若普通校验成功而严格指纹不同，请分别检查版本、加速选项和浮点环境，保留差异报告。

| 分组 | 母轨迹数 | 五分钟转移 | 仪表分钟合格率 | 分配 |
|---|---:|---:|---:|---|
| train | 192 | 276,480 | 72.0809% | 120 常规 + 72 轻量增强 |
| valid | 12 | 17,280 | 69.8032% | 常规 |
| test | 24 | 34,560 | 71.5515% | 常规 |
| 同母全常规训练对照 | 192 | 276,480 | 71.0670% | 仅替换原来的 72 条增强分支 |

**不把 72 条替换轨迹追加到训练库。** 正式划分共有 228 个独立初态。详细顺序见 [split.csv](split.csv)。训练母种子为 35901–35948、36301–36444，验证为 36001–36012，测试为 36501–36524。每个连续的 16 条分组有 10 条常规和 6 条增强。按既定顺序截取前 16、32、48、96 或 192 条，不先打乱。也可以在生成时指定小规模，验证和测试仍完整保留。先按整条母轨迹划分，再在训练集内切窗和拟合标准化参数。

### 采集机制

1. `warmup_minutes(seed)` 由独立随机流预先选择 4,320–7,195 分钟的五分钟网格时刻。V3.4 首段保持名义指令，其余预热由原 FixedPI 接管。没有按 pH 筛选起点。交接保留反应库存、阀位、输送、仪表及最近 24 个完整观测块。采集员使用独立新记忆，PI 参考控制器按原规则接管。
2. [Routine](behavior.py) 在 15 个八小时班次内对三种操作习惯各安排五班，常规检查周期分别为 20、25、30 分钟，并保留死区、单槽选择、总酸纠偏、换配与紧急分支。
3. Enhanced 只启用 V3.5b-3 定稿的 light。先执行常规判断，常规本步要动作时直接照做。每 15 分钟复核一次，在 pH、趋势、给矿、流量和分担比例均满足门槛时才有资格补充。通过门槛后触发概率 0.65，两类都可行时同步概率 0.68。同步每阀 ±1.5，换配每阀反向 2 m³/h，最短间隔 60 分钟，每班最多 4 次。37.5% 指轨迹占比。
4. 轻量增强和全常规对照从同一个成熟快照 `fork("exact")`。每对核对起始历史与逐分钟五路外生来料。每个运行检查物料收支、酸碱残差和实际调节限幅。

## 4　读取数据并接入自己的模型

以下代码无需仿真，也不依赖实验目录。`load_split` 返回只读数组。第一维为轨迹，训练时逐条构造窗口或抽取小批次，可以避免一次复制全部重叠历史。

```python
from pathlib import Path
from V3.offline.reader import load_split, transitions, summary, to_total_split, from_total_split

root = Path("V3/runs/formal")
train = load_split(root, n=96)
control = load_split(root, n=96, regular=True)
valid = load_split(root, "valid")
test = load_split(root, "test")
print(summary(train))
episode = transitions(train, 0, history_min=120)
t = 0
history = episode["window"][t]        # (24, 8)，决策 t 的可见输入
action = episode["proxy_delta"][t]    # (2,)，决策后才能得到
reward = episode["reward"][t]
next_history = episode["next_window"][t]
sz = to_total_split(action)
print(history.shape, sz, from_total_split(sz), reward, next_history.shape)
```

| 数组 | 每轨形状 | 使用方式 |
|---|---|---|
| rows | 1464 × 8 | 前 24 行为预热末段的完整五分钟均值，后 1440 行为接管后均值 |
| minute | 7200 × 8 | 接管后逐分钟仪表值 |
| proxy_delta | 1440 × 2 | 对相邻两个五分钟区间的两路废酸均值作差，作为主动作标签 |
| tail_proxy_delta、tail_valid | 1440 × 2、1440 | 末两分钟对照，首步无前一段分钟数据，零占位且无效 |
| reward | 1440 | 每步五个分钟奖励的平均值 |
| terminated、truncated | 各 1440 | 无吸收终止，只有最后一步标记采集时限截断 |

通道 0 为三号槽出口 pH，1、2 为一号、二号槽废酸流量，3–5 为三槽焙砂量，6、7 为一号槽酸上清与混合液流量。液体单位 m³/h，干焙砂单位 t/h。主数据无化验、设定、真值、种子和班组标签。`audit/episodes.csv` 中的真值统计、`manifest.json` 中的种子及行为身份仅供复验。不能将它们拼入训练特征。

- 决策 t 可用的 120 分钟历史为 `rows[t:t+24]`。动作是 `rows[t+24,1:3] - rows[t+23,1:3]`。执行后的 pH、同一步的实测动作及奖励不能进入当前策略。下一窗口只平移一行。
- 令每分钟 `d=abs(pH-3.25)/0.25`，单分钟奖励为 `-(0.25*d + int(d>1) + max(d-1,0))`。先算分钟奖励再取均值。五分钟 pH 均值不能替代原始分钟 pH 计分。
- 总量坐标 `S=a1+a2`，偏移坐标 `Z=a1-0.72*S`。反变换还原两阀流量增量。Z 的单位是 m³/h。连续标签不做方向阈值化。动作门槛 1 或 0.75 只用于覆盖统计。
- 改成 180 或 240 分钟历史时，读取器分别跳过历史不完整的前 12、24 步，`time_min` 从 60、120 开始。不要跨轨迹拼窗。公平的长历史消融应统一从 t=24 开始，末端不足未来评价窗口的样本另行截尾。最后一步的自举仍用本轨后继，不能跨到下一条的起点。

## 5　闭环评价新策略

原控制器的入口如下。`--split valid` 为开发验证，`--split test` 为本轮 24 工况。可用 `--seeds 37001 37002` 替代 `--split` 选择独立评估种子。输出每个工况、每个策略一行。

```bash
python -m V3.offline.evaluate --split valid --policies pi rec light --hours 120 --fast --output V3/runs/valid_controls.csv
```

自定义算法只需提供工厂函数。每次接管都会创建新策略实例。示例为保持当前设定的策略，用自己的推理函数替换 `__call__` 即可。默认不加速，Linux 下可在调用 evaluate 时使用 `with accelerated():`，从 `V3.accelerate34` 导入。

```python
import numpy as np
from V3.offline.design import VAL
from V3.offline.evaluate import evaluate, write_csv

class Hold:
    def __call__(self, window):
        assert window.shape == (24, 8)
        return np.zeros(2)

scores = evaluate(VAL[:1], {"hold": Hold, "PI": "pi", "routine": "rec"}, hours=1)
write_csv("V3/runs/my_policy.csv", scores)
```

外部策略收到截至当前的完成区间均值副本，输出两个相对上次下发设定的增量请求。V3 原调度器负责限幅、边界及机械响应。离线实测差分与指令增量有偏差，研究时要保留这层映射。示例 IQL 自身逐阀裁剪到 ±9 m³/h，环境的单步请求投影界限为 ±12 m³/h。通用评价器不强加学习模型的 ±9 限制。

`burn_min` 为正式接管前常规运行的分钟数，`hours` 为接管后的小时数，两者合计不超过 120 小时。`skip_min` 只改变统计的起点。验证长历史可用 `history_min=240, burn_min=120, hours=118`。每轮都从指定母轨迹的同一成熟状态和未来来料重放。

| 字段 | 定义 |
|---|---|
| true、meas | 真值、仪表分钟 pH 位于闭区间 [3.00,3.50] 的百分比 |
| mae、mae_meas、reward | 相对 3.25 的平均绝对误差和实测每决策步平均奖励 |
| low、high、deep、worst | 低侧、高侧、偏离目标超过 0.5 的真值分钟百分比及最长连续越界分钟数 |
| tv、tv_locked、tv_flow_true | 双槽指令、机械目标、实际流量的每日总变差，单位 m³/h，反映调节负担，不能直接解释成耗酸量 |
| effective、limited | 任一阀机械目标改变或请求受到限制的步比例，采用百分数 |
| balance、residual | 相对物料收支误差和 pH 残差，供仿真审计 |

闭环的比例列采用 0–100，覆盖和响应的比例列采用 0–1。对同一工况应先对优化种子等权平均，再作工况配对比较。测试轨迹上的行为奖励不能当作新控制器的闭环回报。

## 6　复现 V3.5c 主要训练对照

所有命令使用同一正式数据目录。训练默认在全常规 rec 和混合 mix 各自训练 IQL 和配对 BC，默认初始化为 11、22、33。训练只读 train。可用 `--pools mix --inits 11` 快速开发，`--workers` 对训练最多 4，内存紧张时用 1。基线只需要 NumPy。

```bash
python -m V3.offline.train V3/runs/formal --size 96 --steps 6000 --workers 2 --out V3/runs/m96
python -m V3.offline.benchmark V3/runs/m96 --split valid --hours 24 --fast --workers 4 --output V3/runs/m96_valid.csv
python -m V3.offline.benchmark V3/runs/m96 --split test --fast --workers 4 --reference --output V3/runs/m96_test.csv

python -m V3.offline.train V3/runs/formal --size 192 --steps 6000 --workers 2 --out V3/runs/m192
python -m V3.offline.benchmark V3/runs/m192 --split test --fast --workers 4 --reference --output V3/runs/m192_test.csv

python -m V3.offline.train V3/runs/formal --size 192 --steps 12000 --iql-only --workers 2 --out V3/runs/m192_long
python -m V3.offline.benchmark V3/runs/m192_long --split test --fast --workers 4 --reference --output V3/runs/m192_long_test.csv
```

训练目录包含 `config.json`、`training.csv` 和每个策略的六个参数数组。支持重新推理，未保存优化器或价值网络断点。`benchmark` 默认在验证工况运行，也支持独立 `--seeds`。`--reference` 适用于以上完整 test 配置，逐项对照 [reference.json](reference.json) 的七个主要指标，绝对容差 1e−8。有平台差异时可以省略该选项。严格对照失败时会保留实测 CSV，便于排查。

主实验用最近水平和五个历史差值分组，共 54 维，动作二维。Q、V 与策略网络各有两层 64 单元 ReLU。IQL 采用双 Q、折扣 0.97、期望分位参数 0.70、目标软更新 0.005、优势指数系数 3、权重上限 100。批量 128，Adam 初始学习率 0.0007。BC 共享初值和批序。6,000 次更新对应 96 条库约 5.56 遍与 192 条库约 2.78 遍。12,000 次更新同时改变了学习率衰减日程。

**只有显式提供 `--history-min` 才切换到 72 维的等维度历史消融。** 即使指定 120，也和主实验的 54 维不同。消融统一去掉每轨前 24 步并屏蔽窗口以外的统计分组。先由常规策略运行 2 小时，自动接管剩余 118 小时。将 120 替换为 60、180、240 可比较其他窗口，输出另取新目录。

```bash
python -m V3.offline.train V3/runs/formal --pools mix --size 192 --history-min 120 --steps 12000 --iql-only --workers 2 --out V3/runs/history120
python -m V3.offline.benchmark V3/runs/history120 --split test --fast --workers 4 --output V3/runs/history120.csv
```

## 7　动作支持和同工况响应

```bash
python -m V3.offline.coverage V3/runs/formal --output V3/runs/support.csv
python -m V3.offline.coverage V3/runs/formal --threshold 0.75 --output V3/runs/support075.csv
python -m V3.offline.probes V3/runs/formal V3/runs/diagnostics/probes.npz --fast --workers 4
python -m V3.offline.response V3/runs/formal V3/runs/diagnostics/probes.npz --output V3/runs/response.csv
```

覆盖查询固定为测试组常规轨迹。`clock_center` 每 30 分钟检查 pH 在 3.15–3.35 且半小时矿量变化绝对值小于 2 t/h。`swap` 以已发生的换配动作回顾选点，不作在线输入。`W60` 按 32 个当前及历史统计量匹配，同时要求过去 30、60 分钟相近。`three` 要求两个换配方向和任一同步方向，`four` 要求两个同步方向也分别有支持。`min_seeds` 统计各类匹配到的不同母轨迹。`--threshold 0.75` 仅改变训练动作识别，固定测试查询。区间按测试母轨迹重抽 5,000 次。

同状态分叉从每条测试轨迹按时间分层抽 24 个时刻。五臂按保持、两阀各加 1.5、两阀各减 1.5、向一号转移 2、向二号转移 2 排列。单位 m³/h。仅第一步调整，保持至 120 分钟。诊断文件含真值和未来来料作用后的结果，必须与训练库分开。生成分叉和原测试集时建议使用同一平台及加速选项。

`response` 用实测训练序列拟合带负荷交互的 ARX，冻结上轮由验证集选定的岭系数 0.0001，固定历史和评价窗口各 120 分钟。双阀与只留总酸量两种输入共用测试分支。分叉真值只用于评分。`miss` 表示实际任一分钟越界而预测所有五分钟块均安全的候选占全部实际越界候选的比例，`swap_pair_error` 为两种换配排序错误率，预测并列计半。

## 8　常见问题

- `No module named V3` 通常是启动目录不对。请先到能看见 `V3` 文件夹的父目录。使用 `python -m V3.offline.generate --help` 等模块入口。
- 输出目录存在时换一个实验名，生成器不会主动清空已有路径。`--size 96` 单独生成的目录只能取 96 及以下标准前缀。
- 运行速度过慢时先设置单线程 BLAS。训练并行优先受内存约束，仿真并行优先受 CPU 核数约束。正式训练集约 95 MiB 是压缩文件大小，展开及构建训练数组需要更多内存。
- 论文对照请冻结数据和预算，再比较历史表征、价值函数、阀门代价和尾部风险。当前 TEST 已用于多轮设计审查，论文最后的盲评应在方案冻结后另取未使用的种子。`--seeds` 只用于重放，不改变任何训练清单。
