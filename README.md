# 三槽中性浸出共享平台 · V2.8

从这里运行一次三槽浸出仿真，或在自己的实验中调用环境与行为策略。默认采用 D10，两个槽间传递环节各延迟 10 分钟。工艺模型沿用 V2.2，行为策略沿用 V2.8。

[仿真器说明](envs/ENV_SPEC.md) · [行为策略说明](behavior_policies/POLICY_SPEC.md) · [运行示例](run_demo.py) · [核对记录](tests/VERIFICATION.md)

## 运行一次闭环

仿真只需要 CPU 和 NumPy。下例使用 Python 3.12。建议在独立的 Python 环境中运行，参考环境为 Windows、CPython 3.12.13 和 NumPy 2.5.4。

```powershell
git clone https://github.com/yw-lan/three-tank-leaching-sim.git
cd three-tank-leaching-sim
python -m pip install -r requirements.txt
python -B -X utf8 run_demo.py --policy focus --delay 10 --seed 10023 --steps 24
```

24 步对应接管后的 2 小时。上述例子应调整 4 次，末步双阀设定为 98.877 和 46.007 m³/h，累计奖励约为 22.061848。脚本只打印摘要。要跑满 120 小时，将 `--steps` 改成 `1440`。

| 参数 | 含义 | 默认值 |
|---|---|---|
| `--policy` | `regular` 常规、`explore` 探索、`focus` 时序补充 | `regular` |
| `--delay` | 每段传递时滞，可选 2、10、20 分钟 | 10 |
| `--seed` | 环境和行为策略共用的非负整数种子 | 10023 |
| `--steps` | 决策次数，范围 1 至 1,440 | 24 |

## 在 Python 中调用

在本目录启动 Python，或者把本目录加入实验项目的模块搜索路径。无需加载旧版本工程。

```python
from envs import make_env
from behavior_policies import make_policy

seed = 10023
env = make_env(delay=10)
agent = make_policy("focus", seed=seed)
obs, info = env.reset(seed=seed)

for _ in range(24):
    command = agent.act(obs)
    obs, reward, terminated, truncated, info = env.step(command)
    if terminated or truncated:
        break

print(info["step"], info["fa2d_cmd_m3h"], obs["window"][-1, 0])
```

每步调用一次 `agent.act(obs)`，再把返回的两路物理设定交给 `env.step(command)`。新一条轨迹开始时，对环境和策略分别调用 `reset(seed=...)`。比较策略时，建议保持环境种子、时滞和反应速度系数一致。

## 检查安装和复现

```powershell
# 5 项常规测试，含三档时滞、重置、输入检查和三种策略的前 24 步
python -B -X utf8 -m unittest discover -s tests -v

# D10，同一来料下三种策略各运行完整的 120 小时
python -B -X utf8 -m tests.verify_full

# 扩展到 D10-30A 全组及 D2、D20 对照，可按本机条件调整进程数
python -B -X utf8 -m tests.verify_full --all --workers 10
```

完整检查逐条重新仿真，在内存中与原日志的 SHA-256 摘要比对。迁移时用的 D10-30A 指 10 个来料种子各运行 3 种行为策略，共 30 条训练轨迹。它只定义一组复核条件，平台可以用其他种子运行。

## 目录与使用边界

| 目录 | 用途 |
|---|---|
| [envs](envs/) | 工艺机理、仪表、扰动、预运行控制器和统一接口 |
| [behavior_policies](behavior_policies/) | 三种行为策略、随机序列与调用接口 |
| [tests](tests/) | 独立运行和复现检查，仅保存测试配置及摘要 |
| [data_collector](data_collector/) | 预留给以后设计的采集脚本，仅保留占位文件 |
| [datasets](datasets/) | 预留给以后选定的数据集，仅保留占位文件 |

本目录不包含离线轨迹、审计记录、模型权重或强化学习训练脚本。所有模拟输出均供方法研究。需要改动工艺机理或策略时，建议保留原版校验值，为新实验另记版本。
