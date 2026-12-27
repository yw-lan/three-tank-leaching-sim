"""Recompute all paired statistical summaries, including the pulse flow check."""
import argparse
import json
from pathlib import Path
import numpy as np
from .compare import MODELS, ACTIONS


def stats(series):
    peak = np.max(np.abs(series), axis=-1)
    return dict(median=float(np.median(peak)), maximum=float(np.max(peak)))


def band(values):
    inside = np.abs(values - 3.25) <= .25
    crossed = inside.all(-1)
    return dict(count=int(crossed[0].size), old=int(crossed[0].sum()),
                new=int(crossed[1].sum()), flips=int((crossed[0] != crossed[1]).sum()),
                minute_disagreements=int((inside[0] != inside[1]).sum()))


def analyze(data):
    np.testing.assert_array_equal(data["actions"], ACTIONS)
    np.testing.assert_array_equal(data["models"], MODELS)
    y, flows = data["y"], data["flows"]
    if not np.isfinite(y).all() or not np.isfinite(flows).all():
        raise ValueError("Non-finite trial")
    z = y.copy()
    z[:, :, :, 1:] -= y[:, :, :, :1]
    report = {}
    for c, label in enumerate(("prior", "switch")):
        context = report[label] = {}
        for i, j in ((0,1), (1,2), (0,2)):
            d = z[j,:,c] - z[i,:,c]
            context[f"{MODELS[i]}_to_{MODELS[j]}"] = {
                k: stats(d[:,m]) for m,k in enumerate(ACTIONS)}
        context["v33_responses"] = {k: stats(z[2,:,c,m]) for m,k in enumerate(ACTIONS) if m}
        context["band"] = {k: band(y[[0,2],:,c,g]) for k,g in
                           (("hold", slice(0,1)), ("5min", slice(1,7)), ("90min", slice(7,9)))}
        # Half the difference between opposite commanded pulses. The two
        # responses share the initial valve state but not necessarily the
        # response of a held valve inside its static-friction deadband.
        for a,b,sign,name in ((3,4,1,"synchronous"), (5,6,-1,"redistribution")):
            flow = (flows[:,c,a] - flows[:,c,b]) / 2
            target = np.array([.5, .5 * sign])
            np.testing.assert_allclose(flow.sum(axis=1)/60 - target, 0., atol=1e-10)
            np.testing.assert_allclose(flow[:,-1], 0., atol=1e-10)
            delta = (y[:,:,c,a] - y[:,:,c,b]) / 2
            context["centered_"+name] = stats(delta[2] - delta[0])
    nominal_swap = (flows[:,:,5] - flows[:,:,0]).sum(axis=(-1,-2)) / 60
    report["swap_5min_vs_hold_total_m3"] = [float(nominal_swap.min()), float(nominal_swap.max())]
    report["changes"] = []
    for s,c,k in np.argwhere((abs(y[0]-3.25)<=.25).all(-1) != (abs(y[2]-3.25)<=.25).all(-1)):
        old, new = y[[0,2],s,c,k]
        peak = int(abs(new - 3.25).argmax())
        base = y[2,s,c,0,peak] - y[0,s,c,0,peak]
        report["changes"].append(dict(seed=int(data["seeds"][s]), context=("prior","switch")[c],
            action=ACTIONS[k], minute=peak+1, old_peak=float(old.max()), new_peak=float(new.max()),
            minutes_out_new=int((np.abs(new-3.25)>.25).sum()),
            base_delta=float(base), increment_delta=float(new[peak]-old[peak]-base),
            net_delta=float(new[peak]-old[peak])))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    with np.load(parser.parse_args().file, allow_pickle=False) as f:
        print(json.dumps(analyze(f), indent=2, allow_nan=False))
