"""Optional 120-hour closed-loop checks. Only reference hashes are stored."""
from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from behavior_policies import make_policy
from envs import make_env

# Keys are (minutes per link, seed, behavior). The values are SHA-256
# digests of the five original V2.8 arrays, concatenated in the order below.
REFERENCE = {
    (10, 10021, "regular"): "a32b6b230b53a0b6915a84dda3ab0103f5df5f287442a428c5a0a88faea39347",
    (10, 10021, "explore"): "0ba72e930a076da2358aff5744e1ee720a8f5ff1453113c514d0311a5a8695c0",
    (10, 10021, "focus"): "cab510f0c0aeddc56a7a3a9b7b588e57c9c467c28f0eed9fd9e637e30986f782",
    (10, 10023, "regular"): "96af68ec07b056d014cd5174c033a8a06743a58f7b405dda8d0186436788641a",
    (10, 10023, "explore"): "7469c760409d60dfe6131327fa20ec9ed87718a8715ad47c906136aab7005d53",
    (10, 10023, "focus"): "95979b0fe5eb44d68902cba3c1c3c864118a71e8c1fe2e85e973a6baa41146c6",
    (10, 10049, "regular"): "5d0ffc8275ec31e4cda5ea2c15182fad0873ed2c5af1ef567667665628ca1b4b",
    (10, 10049, "explore"): "6bfff1980834d346deb03d20bd404125b60149d529a1f52c50b454826adc5874",
    (10, 10049, "focus"): "0fd40e0f4724b643be199015b6031999e866c5b8d7f59b85aa1e922a4b2e9a45",
    (10, 10091, "regular"): "0a3ee2b6feefba25b753cac54f098cd105e34508756abb2f6535495d05853ede",
    (10, 10091, "explore"): "fc07e277e8b30a08de6799a35cc7781735d6388034c81c1d3522ab1ceb08d59f",
    (10, 10091, "focus"): "464bce1595d3467a8736528789b204749a1c9947c8dd1c7113380ff91e09432b",
    (10, 10115, "regular"): "f76de87081ba101dd2f7fc79036e456fccd07164f59c22937c6f454293f59746",
    (10, 10115, "explore"): "db6ea13f94360fda36d63db305475f3cef26d96754238638a43959f1e7348350",
    (10, 10115, "focus"): "9ad4cd6115bd8d8e83d1f7fecdf09e3e2b2bdb1fa021dce063f0cc87bfbd7a73",
    (10, 10161, "regular"): "26bdd3b459f283cea6d4a6c66a8716ef7352127c1e23467d4b624f2a72d95910",
    (10, 10161, "explore"): "7c6b7d82b0e6e0636c176085261fdc1cfc6426942c319f317a76de2ddad56424",
    (10, 10161, "focus"): "e2911545a4a52d3a69927cddfd11c9f259bf1b9d0058c5c72e7f877097769113",
    (10, 10166, "regular"): "0045b9dd4a5aea0d489655cd172b15fc27b112fc5bd0c85eacc0f664d78f7dca",
    (10, 10166, "explore"): "bde04b202d5a0bf358be018b37f07e17b53653672ec7cdb46e5e0ee6079e7596",
    (10, 10166, "focus"): "41df9335c293af3400b34f94a7f2a62c737678dc9d7344aabc2b9694a5c21745",
    (10, 10283, "regular"): "f571ff24515304d74393543bb79ab83815735e718eba029d10ae7b5970eadaed",
    (10, 10283, "explore"): "a7d789b45497212fe7f15795736aca4b81a530d3b65764845ebd7de95bb0ed1e",
    (10, 10283, "focus"): "45caec593863d30014406a65d6caa8d6ed00236cb19beb677826a8aec178742d",
    (10, 10370, "regular"): "00a77b1e370031c6c7170a44858815c34c5670da11bfea5fce7581fffe28bec0",
    (10, 10370, "explore"): "77046d986ebfaf8b50645176eb83ba0f3f83a2a53aa13cd6aeb6c2426d368a3f",
    (10, 10370, "focus"): "27e0d440306d3b541fef130c7b2de2f29d8b6f400b5b7291917c126daaefe95e",
    (10, 10390, "regular"): "d423533f8c9a2bcb6a7d59b3444397fe73eaf67a5fb25fd51ab5be25a52bb2ac",
    (10, 10390, "explore"): "3a69e8e740f51235cbc577b1ce35b19f2f53fd18c3907b980b909e6324f38a98",
    (10, 10390, "focus"): "b547c2c3ca526d9d375144bcf6f15376b37b1a05e766abec2cee51c91f00c3e2",
    (2, 10023, "regular"): "1e5715adc36af26439b45ad75bd7611d1bbeac6a26b7eee313e42b1c0b0a64bc",
    (2, 10023, "explore"): "fbd3dc818ecabe6546bcc7d9996318d4dc119162caa6550d93089af6e90bfd21",
    (2, 10023, "focus"): "7d9e0799532d886b1b2a871986b7c98cdf866bba7d7cd3ed776f7c52ee89372d",
    (20, 10023, "regular"): "95e40f6c1ab6081fd17d4e6f286003fb63234af3e7db59279fa93d393bdc79b2",
    (20, 10023, "explore"): "dd14c677db6cd9e102459470cd7129a9e8416e19653f3c279069d87c8f9a10be",
    (20, 10023, "focus"): "5ea9a2ada4919393bf3770c1decad75b9a4de99100df4555c5a199e3a94bd27b",
}


def check_episode(case):
    delay, seed, mode = case
    env = make_env(delay)
    policy = make_policy(mode, seed=seed)
    obs, _ = env.reset(seed=seed)
    # Feed only the current observation to the policy. The arrays below live
    # in memory for the comparison and are released when this check returns.
    x = np.empty((1460, 8), dtype="<f4")
    u = np.empty((1460, 2), dtype="<f4")
    rewards = np.empty(1440, dtype="<f4")
    terminated = np.empty(1440, dtype=bool)
    truncated = np.empty(1440, dtype=bool)
    x[:20] = obs["window"]
    u[:20] = obs["prev_commands"]
    for t in range(1440):
        if not (np.array_equal(x[t:t + 20], obs["window"])
                and np.array_equal(u[t:t + 20], obs["prev_commands"])):
            raise AssertionError(f"{case} history mismatch at step {t}")
        obs, rewards[t], terminated[t], truncated[t], info = env.step(policy.act(obs))
        x[t + 20] = obs["window"][-1]
        u[t + 20] = info["fa2d_cmd_m3h"]
    digest = hashlib.sha256()
    for arr in (x, u, rewards, terminated, truncated):
        digest.update(arr.tobytes(order="C"))
    if digest.hexdigest() != REFERENCE[case]:
        raise AssertionError(f"{case} differs from V2.8, got {digest.hexdigest()}")
    return f"D{delay}  seed={seed}  {mode}"


def main():
    parser = argparse.ArgumentParser(description="在内存中复跑 V2.8 并比对 120 小时轨迹摘要")
    parser.add_argument("--all", action="store_true", help="核对 D10-30A 全组和两档时滞对照")
    parser.add_argument("--workers", type=int, default=3, help="并行进程数，默认 3")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    cases = [c for c in REFERENCE if args.all or c[:2] == (10, 10023)]
    print(f"开始核对 {len(cases)} 条 120 小时轨迹", flush=True)
    with ProcessPoolExecutor(max_workers=min(len(cases), args.workers)) as pool:
        for i, case in enumerate(pool.map(check_episode, cases), 1):
            print(f"[{i}/{len(cases)}]  OK  {case}", flush=True)
    print(f"全部匹配，共 {len(cases) * 1440:,} 步。")


if __name__ == "__main__":
    main()
