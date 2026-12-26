"""Run a V2.8 closed loop without saving any trajectory or audit files."""
from __future__ import annotations

import argparse

from behavior_policies import MODES, make_policy
from envs import make_env


def main() -> None:
    parser = argparse.ArgumentParser(description="三槽中性浸出 V2.8 闭环仿真（仅打印摘要）")
    parser.add_argument("--policy", choices=MODES, default="regular", help="行为策略")
    parser.add_argument("--delay", type=int, choices=(2, 10, 20), default=10, help="单段时滞，分钟")
    parser.add_argument("--seed", type=int, default=10023, help="仿真与策略共用的非负整数种子")
    parser.add_argument("--steps", type=int, default=24, help="决策步数，1 到 1440，默认 24")
    args = parser.parse_args()
    if args.seed < 0 or not 1 <= args.steps <= 1440:
        parser.error("seed 必须非负，steps 必须在 1 到 1440 之间。")
    env = make_env(delay=args.delay)
    policy = make_policy(args.policy, seed=args.seed)
    print(f"V2.8  D{args.delay}  {args.policy}  seed={args.seed}  {args.steps} 步", flush=True)
    state, _ = env.reset(seed=args.seed)
    ph0 = state["window"][-1, 0]
    moves = 0
    total = 0.0
    for _ in range(args.steps):
        previous = state["prev_commands"][-1]
        action = policy.act(state)
        state, reward, terminated, truncated, info = env.step(action)
        total += reward
        moves += int(abs(info["fa2d_cmd_m3h"] - previous).max() > 1e-4)
        if terminated or truncated:
            break
    f1, f2 = info["fa2d_cmd_m3h"]
    print(f"已运行 {info['step']} 步（{info['step'] * env.decision_minutes / 60:g} 小时），"
          f"调整 {moves} 次，累计奖励 {total:.6f}")
    print(f"出口 pH 五分钟测量均值  {ph0:.5f} → {state['window'][-1, 0]:.5f}")
    print(f"末步双阀设定  {f1:.3f} / {f2:.3f} m³/h")
    print(f"terminated={terminated}  truncated={truncated}")


if __name__ == "__main__":
    main()
