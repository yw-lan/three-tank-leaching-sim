# 三槽锌中性浸出 V3.3

此目录可单独复制。仿真、验收和数据分析仅需 Python 3.12 与 NumPy，重新绘图另需 Matplotlib 和中文字体。原仓库根目录的 `run_demo.py`、`envs` 和 `behavior_policies` 继续运行 V2.8，V3 入口为 `python -m V3`。

| 阶段 | 已实现 | 复查位置 |
|---|---|---|
| V3.0 | 冻结 V2.8 代码标识，保留默认 D10 和 3 套原策略的复现入口 | [baseline.json](baseline.json) · [freeze.py](freeze.py) |
| V3.1 | 完成区间观测、双槽设定增量、实测流量代理、离线转移与权限分表 | [env.py](env.py) · [dataset.py](dataset.py) |
| V3.2 | 共用双阀调度、实流动态、配对噪声、延迟化验、pH 奖励与评分 | [control.py](control.py) · [instruments.py](instruments.py) · [process.py](process.py) |
| V3.3 | 每槽 10 态、在途积分出量、慢相三档逐槽传播、物料收支和版本对照 | [plant.py](plant.py) · [chemistry.py](chemistry.py) · [verify_physics.py](verify_physics.py) |

**[V3.3 验收与对照实验，含五张图及原始响应](results/v33/REPORT.md)** · [V3.0–3.2 历史验收](VERIFICATION.md) · [配置](config.py) · [测试](tests/)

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

从 V3.3 起，`Config().physics` 默认为 `"v33"`。在 Python 中可用 `make_env(physics="v32")` 复跑 V3.2。在命令行使用 `--physics v32`、`--physics flux` 或 `--physics v33`。三者使用相同的 PI、阀门、仪表和原来料生成器。

| 选项 | 输送与库存 | 新批慢相活性的作用 |
|---|---|---|
| v32 | 冻结的 24 态，队列记录子步末浓度 | 三槽现存慢相同时换倍率 |
| flux | 新的积分出量队列和数值核查，慢相只放在中档 | 三槽同时换倍率，供消融对照 |
| v33 | 30 态，两个队列都保存体积与 10 项积分出量 | 仅新料按活性分档，已入槽及在途物料保留原档 |

`env.material_balance()` 是独立诊断，含预热和两条输送队列，v32 返回 None。Zn、Fe、SO4、酸当量守恒组合用 kmol，液体体积用 m³。计量范围仅为模型包含的活性物质及溶质。只在离线验收时使用，策略侧仍为七路实测流量和出口 pH，化验需显式开启。

`Plant.state` 返回副本，列序见 `Plant.names`。每行是一槽，固相和金属为 g/L，形式净酸、总硫酸根为 mol/L。物理层的 `snapshot()/restore()` 含槽、队列、时钟和账本，不含外部阀门、仪表、控制器或来料发生器。只支持相同配置与物理模式的内存续跑。积分细分仍失败时，`failure_record()` 提供该分钟前快照、输入、分钟、子步和槽号。V3.2 的瞬态不能直接补零变为 V3.3，需用原始输入历史重新预热。

## 6　复现实验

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

## 7　版本边界

`_baseline/` 的四个原始模块与冻结 Git blob 一致，原仓库的 V2.8 入口保持原样。设备容积固定，关闭初态随机抖动和未测回液。相同预热与种子下，不超过 120 小时的标准短跑取同一计划的前缀。旧扰动计划有跨时段统计依赖，本次尚未实现独立未来重抽。新来料生成、条件分叉和行为采集留给后续版本。当前 PI 与换配试验仅供研究。
