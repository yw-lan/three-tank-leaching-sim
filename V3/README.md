# 三槽锌中性浸出 V3.6

**[V3.6 离线数据与本地开发指南](offline/README.md)** · [复现实验验收记录](results/v36/REPORT.md) · [固定训练、验证、测试清单](offline/split.csv)

本次新增 `V3.offline`。物理层、来料扰动和原 PI 使用 V3.4 原实现，`V3.VERSION` 仍标识底层版本。正式库为 192 条训练、12 条验证和 24 条测试轨迹，可直接取前 96 条开发。已有 V3.5c 数据包可直接读。首次从源码运行可先执行以下两条命令，Linux 或 WSL2 安装 GCC 后可在第一条末尾加 `--fast`。

```bash
python -m V3.offline.generate --smoke --out V3/runs/check36
python -m V3.offline.verify V3/runs/check36
```

## 原仿真入口与版本记录

此目录可单独复制。仿真、验收和数据分析仅需 Python 3.12 与 NumPy，重新绘图另需 Matplotlib 和中文字体。原仓库根目录的 `run_demo.py`、`envs` 和 `behavior_policies` 继续运行 V2.8，V3 单轨演示入口为 `python -m V3`。

| 阶段 | 已实现 | 复查位置 |
|---|---|---|
| V3.0 | 冻结 V2.8 代码标识，保留默认 D10 和 3 套原策略的复现入口 | [baseline.json](baseline.json) · [freeze.py](freeze.py) |
| V3.1 | 完成区间观测、双槽设定增量、实测流量代理、离线转移与权限分表 | [env.py](env.py) · [dataset.py](dataset.py) |
| V3.2 | 共用双阀调度、实流动态、配对噪声、延迟化验、pH 奖励与评分 | [control.py](control.py) · [instruments.py](instruments.py) · [process.py](process.py) |
| V3.3 | 每槽 10 态、在途积分出量、慢相三档逐槽传播、物料收支和版本对照 | [plant.py](plant.py) · [chemistry.py](chemistry.py) · [verify_physics.py](verify_physics.py) |
| V3.4 | 因果来料、独立压力试验、给定计划及条件未来分叉 | [feeds34.py](feeds34.py) · [ore34.py](ore34.py) · [stress34.py](stress34.py) |
| V3.6 | 成熟接管、常规与增强采集、成对数据、动作响应、IQL 与闭环评价 | [使用说明](offline/README.md) · [验收](results/v36/REPORT.md) |

**[V3.4 验收与长轨迹对照，含六张图](results/v34/REPORT.md)** · [V3.3 验收与对照实验，含五张图及原始响应](results/v33/REPORT.md) · [V3.0–3.2 历史验收](VERIFICATION.md) · [配置](config.py) · [测试](tests/)

## 1　迁移和运行

在仓库根目录执行。若只复制了 V3 文件夹，请保留大写目录名，工作目录使用它的上一级。以下命令适用于 Windows PowerShell。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r V3/requirements.txt
.\.venv\Scripts\python.exe -B -X utf8 -m V3.freeze
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s V3/tests -v
.\.venv\Scripts\python.exe -B -X utf8 -m V3 --steps 24
```

在 Linux 或 macOS 中将上述解释器路径替换成 `.venv/bin/python`。下文的 `python` 均指同一虚拟环境里的解释器。未指定 `--out` 时只打印可读的 JSON 结果。

```sh
python -B -m V3 --steps 1440 --seed 10023 --out V3/runs/pi_10023
python -B -m V3 --steps 24 --delay 5 --labs --extra-ph-delay 10
python -B -m V3 --steps 24 --history 36 --mean-only
python -B -m V3.verify_proxy
```

输出目录必须不存在，以免覆盖先前运行。示例使用固定分配前馈 PI。控制表现及短时越界均如实记录。仅作离线研究，不能用于现场直接下发。

## 2　接入自己的控制器

```python
from V3 import make_env, FixedPI

env = make_env(episode_steps=24, delay_min=2)
obs, info = env.reset(seed=10023)
pi = FixedPI()
while True:
    delta = pi.request(obs["window"][-1], env.command)
    obs, reward, terminated, truncated, info = env.step(delta)
    if terminated or truncated:
        break

print(env.evaluate())
tables = env.transitions(trajectory_id="trial-10023")
```

- **动作口径已改变。** `env.step([3, -3])` 请求在上次已发设定基础上，1 号增加 3、2 号减少 3 m³/h。`step([0, 0])` 保持。若控制器输出绝对设定，调用 `step_absolute([99, 34])`。不要把 V2.8 的绝对指令直接传入新版 step。
- `env.command` 是调度器自己保留的上一对设定，读取时返回副本。PI 用它把目标值转换为增量。纯历史策略只读 `obs["window"]` 并直接返回请求增量。没有公开的历史命令串、未来计划或隐藏真值。
- `info["action"]` 是投影后的已发增量，`info["command"]` 是本次绝对设定，`info["limited"]` 表示每路是否发生投影。控制器、探针和外部策略共用同一调度器。只有已完成转移才有这些标签。
- 1 号设定范围 20–175，2 号为 0 或 0.5–105。两路每 5 分钟最大改动各 12 m³/h。2 号请求低于 0.5 且一步允许关断时归零。物理阀每分钟另有 0.6/0.4 静摩擦与 0.5 分时间常数，先将误差限到 ±12 再乘 1−exp(−2)，单分钟实流最大变化约 10.38。
- 配置默认 1,440 步，命令行演示默认 24 步。每步 5 分钟，每分钟 24 个 RK4 子步。两段额外输送各默认为 2 分，`delay_min` 可选 5 或 10 等。默认预热 240 分，名义稳态起步，第一段保持，随后由固定分配 PI 接管，预热不计分。时间上限产生 truncated。自然越界继续运行。

## 3　观测与奖励

`window` 为从旧到新的 24×8 实测矩阵，或指定 `history_steps`，长度不能超过预热。t 时刻最后一行是 [t−5,t) 已结束五分钟的均值。各分钟先推进阀与三槽，再采集该段流量和分钟末出口 pH。首个正式样本在 t=0 决策，t=5 才会得到下一行和奖励。Python 接口中的 `COLUMNS` 提供精确列名。

| 列号，从 0 起 | 含义 | 单位 |
|---|---|---|
| 0 | 3 号槽出口仪表 pH | pH |
| 1、2 | 1、2 号废酸实测流量 | m³/h |
| 3、4、5 | 1、2、3 号干焙砂给料 | t/h |
| 6、7 | 1 号酸上清、混合液 | m³/h |

`labs=True` 额外返回独立的 `lab`，依次为废酸浓度 g/L、焙砂可溶性比例、两个有效标志和两个样龄（分钟）。从预热起点起分别每 240、480 分钟取样，延后 60、120 分钟发布，样龄超过两倍采样周期失效。无效值用零和标志表示。默认关闭。开启化验不改变过程或仪表随机序列。额外读数延迟只作用于 pH。

分钟损失为 0.25d + 1{d>1} + max(d−1,0)，其中 d=|pH−3.25|/0.25。奖励为 5 个实测分钟损失均值的负值。只具备五分钟均值的现场对照启用 `mean_only=True`，先求均值再计损失。合格带 [3,3.5] 包含两个端点。无总变差、酸矿比、配比或真值奖励项。

## 4　离线导出和现场数据

`env.transitions()` 在内存中同时提供两种动作，供采集端核对。训练应只加载对应的单表。指定命令行 `--out` 时写入下列文件。

| 文件 | 用途 |
|---|---|
| field.npz | action 为当前完成段与前一段两路酸均值之差。另有末 2 分钟均值差及有效标志用于敏感性检查 |
| simulation.npz | action 为已发设定增量，剔除首个未知交接值时按 action_valid 筛选 |
| audit.npz | 独立的请求、下发、限幅、分钟测量与奖励，仅供审计 |
| run.json | 参数、版本、种子、轨迹摘要、代理动作统计与分开的实测及模拟真值评分 |

两个训练表均含 window、next_window、step、time_min、trajectory_id、reward、reward_basis、action、action_kind、action_valid、terminated、truncated。开启化验时还有 lab 和 next_lab。用 `np.load(path, allow_pickle=False)` 读取。**模型输入只选 window 和允许的当前 lab**，不得将代理动作标签、next_window、轨迹标识、未来化验或审计表拼入当前状态。

现场无命令记录时可直接使用以下接口。按独立生产段调用，先分段再切窗口。

```python
from V3.dataset import build_transitions, save_tables

# rows 为 N+24 行、8 列，end_minutes 为每行的区间结束分钟
t = build_transitions(rows, times_min=end_minutes, trajectory_id="campaign-01")
save_tables("V3/runs/field_01", t)
```

缺测、五分钟间断需先分段，禁止未来插值。上述调用只导出 field.npz。缺分钟数据时用均值计分，不能判断区间内短时越界。代理动作是事后观察到的实现量，不能唯一反推阀令。已知起始设定时可给 `commands` 和 `initial_command` 导出设定动作表，缺起始设定则用末行实测交接并将首步设定增量标为无效。

## 5　物理版本和诊断

从 V3.3 起，`Config().physics` 默认为 `"v33"`。V3.4 单独把 `disturbances` 默认为 `"causal"`。两项独立选择，三种物理模式共用 PI、阀门与仪表。复跑 V3.3 用 `--physics v33 --disturbances legacy`，复跑 V3.2 用 `--physics v32 --disturbances legacy`。

| 选项 | 输送与库存 | 新批慢相活性的作用 |
|---|---|---|
| v32 | 冻结的 24 态，队列记录子步末浓度 | 三槽现存慢相同时换倍率 |
| flux | 新的积分出量队列和数值核查，慢相只放在中档 | 三槽同时换倍率，供消融对照 |
| v33 | 30 态，两个队列都保存体积与 10 项积分出量 | 仅新料按活性分档，已入槽及在途物料保留原档 |

`env.material_balance()` 是独立诊断，含预热和两条输送队列，v32 返回 None。Zn、Fe、SO4、酸当量守恒组合用 kmol，液体体积用 m³。计量范围仅为模型包含的活性物质及溶质。只在离线验收时使用，策略侧仍为七路实测流量和出口 pH，化验需显式开启。

`Plant.state` 返回副本，列序见 `Plant.names`。每行是一槽，固相和金属为 g/L，形式净酸、总硫酸根为 mol/L。物理层的 `snapshot()/restore()` 含槽、队列、时钟和账本，不含外部阀门、仪表、控制器或来料发生器。只支持相同配置与物理模式的内存续跑。积分细分仍失败时，`failure_record()` 提供该分钟前快照、输入、分钟、子步和槽号。V3.2 的瞬态不能直接补零变为 V3.3，需用原始输入历史重新预热。

## 6　复现 V3.3 实验

在 V3 的上一级运行。对照实验请新建独立输出路径。先跑 compare，再跑 verify_dose，后者要读取前者保存的各次仿真中间文件。

```sh
python -B -m V3.verify_physics
python -B -m V3.compare --directory V3/runs/v33
python -B -m V3.analyze V3/runs/v33/channels.npz
python -B -m V3.verify_dose --directory V3/runs/v33
python -B -m V3.trace_activity --directory V3/runs/v33 --csv-only
```

直接复核随仓库发布的配对结果只需 `python -B -m V3.analyze V3/results/v33/channels.npz`。下列命令会重新生成五张图，系统无中文字体时在两个命令末尾分别加 `--font 字体文件路径`。

```sh
python -m pip install matplotlib
python -B -m V3.plot_comparison --directory V3/runs/v33
python -B -m V3.trace_activity --directory V3/runs/v33
```

## 7　V3.4 来料与快照

原有七路流量与出口 pH 观测列不变。正式样本从预热 240 分钟后开始。新的来料生成器不读取总运行时长、不提前计算全轨。上清目标只参考过去一分钟及更早的总矿指数均值。配额按新段独立抽取，允许负荷连续，按常、低、高指定 `load_weights=(.70,.15,.15)`。可选 `beta_theta_corr` 控制焙砂批次创新的相关系数，默认 0。

```python
from V3 import make_env, FixedPI

env = make_env(labs=True)
obs, _ = env.reset(seed=10023)
pi = FixedPI()
for _ in range(60):
    obs, *_ = env.step(pi.request(obs["window"][-1], env.command))

saved = env.snapshot(pi)                 # 在下次调用 pi.request 之前保存
exact, pi0, x0 = saved.fork()            # 原样续演
planned, pi1, x1 = saved.fork("plan", seed=9001)
future, pi2, x2 = saved.fork("main", seed=9001)
for j in range(24):
    branch, controller, x = saved.fork("main", seed=40000+j)
    for _ in range(24):                 # 120 分钟共同保持基准
        x, reward, done, cut, info = branch.step([0., 0.])
    ph = branch.audit(include_truth=True)["ph_true"][-120:]
    print(j, ph[-5:].mean())
```

- `snapshot(policy)` 深复制仿真状态、时钟、队列、随机流、控制器与已完成日志。用于同一运行环境下的研究，控制器应支持深复制。若省略实参，返回的控制器为 None。快照不传给策略。分支沿用父轨迹的计时、已执行步数和截断边界，评分时只取分叉后段。
- `exact` 保留全部状态。另两种模式只能用于 causal 生成器。决策时 t 的入口已经提交，可能已有化验取样，故各分支的第一个物理分钟相同。从 t+1 的入口创新起允许变化。当前报告、在途化验、已开始的物料斜坡和已安排的分段给料均保留。
- `plan` 冻结给矿、液体平台计划、未来批次时钟与坡长，仅重抽连续扰动和未确定的批次属性。平台的基准路径仍然逐分钟演化，不能把整条未来计划当作策略观测。
- `main` 加上重抽未承诺计划和时钟。均匀整数持时 D 在已存活 a 分钟的条件下，改从 [max(下限,a+1),上限] 抽取总时长。连续状态保持，后续 OU 创新重新抽样。
- 给每个父场景与起点分配互不重复的分支种子。同一快照、模式、种子的不同控制器共享外生来料和仪表创新。默认重抽未来的传感器与化验误差，可设 `resample_sensors=False` 固定原仪表随机流。控制器若自带随机流，需在比较协议中单独管理。
- 可用 `make_env(overlay=FlowReplay(rows))` 注入真实或清洗后的五路入口历史，行列依次为 M1、M2、M3、酸上清、混合液，单位 t/h 及 m³/h。默认从物理分钟 0 开始，需覆盖预热、计分和最终边界，共 7441 行。阀令仍自由，隐藏属性按所选生成器生成，未根据历史反推。
- 压力测试另开。示例 `saved.fork(overlay=Stress("acid", 541, 72, amplitude=10, ramp=30))` 从上例绝对分钟 540 的下一分钟入口起叠加酸浓度扰动。可用 `Stress.at_random("transfer", 300, 7000, 71)` 或 `Stress.at_random("pump", 300, 7000, 71)` 在整条轨迹试一次，传给 make_env 的 overlay。未完成、取消和限幅要保留。主实验未加这些事件。
- `--sensitivity temperature` 或 `--sensitivity return` 单独开启 68–72 ℃ 温度漂移或 0–3.2 m³/h 未测回液。工程假设为相关 180 分钟、平滑 40 分钟，温度中心 70 ℃、标准差 0.85，回液中心 1.6、标准差 0.8，回液沿用 0.5 g/L 酸与 80 g/L 锌。主版 70 ℃、无未测回液。

## 8　复现 V3.4 对照

运行当前包不依赖额外编译器。以下在仓库根目录运行，输出使用新的工作目录。完整对照对 CPU 有一定要求。可在前三个命令后加 `--fast` 使用可选的 Linux/GCC 实验加速，默认使用原始 V3.3 Python 积分器。绘图需要 Matplotlib 和可用中文字体，若自动查找失败请给绘图命令加 `--font 字体路径`。

```sh
python -B -m V3.experiment34 --directory V3/runs/34
python -B -m V3.cross34 --directory V3/runs/34 --out V3/runs/34/results
python -B -m V3.probe34 --directory V3/runs/34
python -B -m V3.demand34 --directory V3/runs/34 --out V3/runs/34/results
python -m pip install matplotlib
python -B -m V3.long_stats34 --directory V3/runs/34 --out V3/runs/34/results
python -B -m V3.plot34 --out V3/runs/34/results
python -B -m V3.timeline34 --directory V3/runs/34 --out V3/runs/34/results
```

先用 `python -B -m V3.experiment34 --part parents --seeds 10023 --directory V3/runs/check` 核对一对长轨迹。只复核随仓库发布的 7,200 条分支时，将 `V3/results/v34` 复制一份至 `V3/runs/recheck`，执行 `python -B -m V3.demand34 --out V3/runs/recheck`，无需重新仿真。统计脚本会覆盖指定工作目录内同名结果。

验收依据见 [V3.4 报告](results/v34/REPORT.md)。本版本没有改动行为策略或拟合现场统计。原仓库根目录和冻结的 V2.8 文件保持原样。

