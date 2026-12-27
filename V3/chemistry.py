"""V3.3 material inputs and effective M5 sources for one well-mixed tank.

Solids and dissolved metals are g/L, formally signed H and sulfate are mol/L.
Time is in minutes. The integrator checks all intermediate inventories before
calling source(), including the two intermediate RK4 half steps.
"""
from __future__ import annotations

import math
import numpy as np

from ._baseline.leach_plant import M_FE, M_FE2O3, M_FEOH3, M_H2SO4, M_ZN, M_ZNO, R_GAS

STATE_NAMES = ("fast", "slow_low", "slow_mid", "slow_high", "feox", "feoh3",
               "h_total", "zn", "fe3", "so4")
ACTIVITIES = (0.90, 1.00, 1.10)


def activity_weights(a: float) -> tuple[float, float, float]:
    """Nonnegative adjacent-bin fractions preserving both mass and inlet activity."""
    lo, mid, hi = ACTIVITIES
    if not lo <= a <= hi:
        raise ValueError("slow activity outside [0.90, 1.10]")
    if a <= mid:
        w = (mid - a) / (mid - lo)
        return w, 1.0 - w, 0.0
    w = (a - mid) / (hi - mid)
    return 0.0, 1.0 - w, w


def feed_fluxes(cfg, u, *, global_activity=False):
    """Local inlet flow in m³/min and rates in kg/min or kmol/min.

    Dry calcine goes directly to its own tank. Only the entering slow ZnO
    sees a new tag. The global-activity ablation keeps a single middle bin.
    """
    theta = cfg.theta_fast_zno if u.theta_fast_zno is None else u.theta_fast_zno
    if not (0 <= theta <= 1 and 0 <= u.beta_sol <= 1):
        raise ValueError("invalid fast or soluble fraction")
    w_oxide_zn = cfg.w_zn_tot * u.beta_sol - cfg.w_zn_sulf
    w_active = w_oxide_zn * M_ZNO / M_ZN
    if not (0 <= cfg.w_zn_tot <= 1 and cfg.w_zn_sulf >= 0 and cfg.w_fe2o3_react >= 0
            and 0 <= w_active <= 1 - cfg.w_fe2o3_react - cfg.w_zn_sulf):
        raise ValueError("invalid calcine mass allocation")
    weights = activity_weights(1.0 if global_activity else u.mult_slow)
    q = np.zeros(3)
    j = np.zeros((3, 10))
    for i, m in enumerate((u.m1_th, u.m2_th, u.m3_th)):
        if not math.isfinite(m) or m < 0:
            raise ValueError("invalid calcine flow")
        dry = m * (1000.0 / 60.0)
        j[i, 0] = dry * w_active * theta
        slow = dry * w_active * (1.0 - theta)
        j[i, 1:4] = [slow * w for w in weights]
        j[i, 4] = dry * cfg.w_fe2o3_react
        j[i, 7] = dry * cfg.w_zn_sulf
        j[i, 9] = j[i, 7] / M_ZN

    fe_sup = cfg.fe3_sup_gl if u.fe3_sup_gl is None else u.fe3_sup_gl
    for i, flow, acid, zn, fe in (
        (0, u.fa1_m3h, u.cf_gl, cfg.zn_fa_gl, cfg.fe3_fa_gl),
        (1, u.fa2_m3h, u.cf_gl, cfg.zn_fa_gl, cfg.fe3_fa_gl),
        (0, u.fsup_m3h, u.csup_gl, cfg.zn_sup_gl, fe_sup),
        (0, u.fmix_m3h, u.cmix_gl, cfg.zn_mix_gl, cfg.fe3_mix_gl),
        (0, u.f_unmeas_m3h, u.cf_unmeas_gl, u.zn_unmeas_gl, 0.0),
    ):
        if any(v < 0 or not math.isfinite(v) for v in (flow, acid, zn, fe)):
            raise ValueError("invalid liquid feed")
        volume = flow / 60.0
        q[i] += volume
        j[i, 6] += volume * (2 * acid / M_H2SO4)
        j[i, 7] += volume * zn
        j[i, 8] += volume * fe
        j[i, 9] += volume * (acid / M_H2SO4 + zn / M_ZN + 1.5 * fe / M_FE)
    return q, j


class Kinetics:
    """Temperature factors are fixed over one minute. No stored inventory is relabeled."""

    def __init__(self, cfg, u, *, global_activity=False):
        if cfg.enable_graded_fe_hydrolysis:
            raise ValueError("V3.3 supports the M5 iron closure only")
        if not (math.isfinite(u.temp_c) and u.temp_c > -273.15):
            raise ValueError("invalid temperature")
        if not math.isfinite(u.mult_fast) or u.mult_fast < 0:
            raise ValueError("invalid fast reaction factor")
        activity_weights(u.mult_slow)
        dt = u.temp_c - cfg.temp_nom_c
        factor = (1 / (cfg.temp_nom_c + 273.15) - 1 / (u.temp_c + 273.15)) / R_GAS
        self.kf = cfg.k_zno_fast * math.exp(cfg.ea_zno_fast * factor) * u.mult_fast
        self.ks = cfg.k_zno_slow * math.exp(cfg.ea_zno_slow * factor)
        self.kfe = cfg.k_feox_diss * math.exp(cfg.ea_feox * factor)
        self.hyd = cfg.k_fe_hyd
        self.red = cfg.k_fe_rediss / M_FEOH3
        self.ksp = cfg.ksp_fe_ref * math.exp(-0.035 * dt)
        self.passiv = 10.0 ** (-cfg.ph_passiv_onset)
        self.exponent = cfg.passiv_exponent
        self.coverage = cfg.passiv_feoh3_gain
        self.activity = (u.mult_slow,) * 3 if global_activity else ACTIVITIES
        self.ka = cfg.ka2_ref * math.exp(-0.012 * dt)
        self.kw = cfg.kw_ref * math.exp(0.038 * dt)
        self.kz = cfg.kh_zn_ref * math.exp(0.045 * dt) / M_ZN
        self.free = cfg.f_free_so4
        self.gamma = cfg.gamma_h
        self.max_residual = 0.0

    def _acid(self, total, zinc, sulfate):
        """Solve g(h)=0 for h>0. Do not floor sulfate or signed acid.

        Replacing Ka+h by Ka gives a lower bound. Omitting sulfate gives
        an upper bound. Use a stable positive quadratic root near neutrality.
        """
        ka = self.ka
        b = self.free * sulfate
        k = self.kw + self.kz * zinc
        scale = 1.0 + b / ka
        root = math.sqrt(total * total + 4.0 * k * scale)
        lo = ((total + root) / (2.0 * scale) if total >= 0
              else (2.0 * k) / (root - total))
        h = lo
        for _ in range(8):
            denom = ka + h
            buf = b * h / denom
            alk = k / h
            error = h + buf - alk - total
            if abs(error) < 1e-14:
                break
            # Newton in log(h), i.e. h_new = h * exp(-g / (h dg/dh)).
            move = -error / (h + buf * ka / denom + alk)
            h *= math.exp(max(-2.5, min(2.5, move)))
        else:
            root = math.sqrt(total * total + 4.0 * k)
            hi = ((total + root) / 2.0 if total >= 0 else 2.0 * k / (root - total))
            for _ in range(80):
                h = 0.5 * (lo + hi)
                error = h + b * h / (ka + h) - k / h - total
                if abs(error) < 1e-14:
                    break
                if error > 0:
                    hi = h
                else:
                    lo = h
            if not abs(error) <= 1e-9:
                raise FloatingPointError("acid balance did not converge")
        if abs(error) > self.max_residual:
            self.max_residual = abs(error)
        return self.gamma * h

    def ph(self, x):
        return -math.log10(self._acid(x[6], x[7], x[9]))

    def source(self, x):
        fast, low, mid, high, oxide, precip, total, zinc, iron, sulfate = x
        a = self._acid(total, zinc, sulfate)
        w = (self.passiv / max(1e-9, a)) ** self.exponent
        acid_factor = 1.0 / (1.0 + w)
        film_factor = (1.0 + w) / (1.0 + (1.0 + self.coverage * precip) * w)
        phi = acid_factor * film_factor

        mf = fast / M_ZNO
        rf = self.kf * phi * mf / (mf + 1e-5) ** (1 / 3) * a ** 0.60
        # Shared area A(m_s) times m_j / m_s. Cancel m_s analytically
        # so an empty class or a completely empty inventory has zero rate.
        ms = (low + mid + high) / M_ZNO
        per_mass = self.ks * phi * a ** 0.75 / ((ms + 1e-5) ** (1 / 3) * M_ZNO)
        a0, a1, a2 = self.activity
        r0, r1, r2 = per_mass * a0 * low, per_mass * a1 * mid, per_mass * a2 * high
        rz = rf + r0 + r1 + r2
        mo = oxide / M_FE2O3
        ro = self.kfe * mo / (mo + 1e-5) ** (1 / 3) * a ** 1.15
        rp = self.hyd * max(0.0, iron / M_FE - self.ksp * a ** 3) - self.red * precip * a
        return (-M_ZNO * rf, -M_ZNO * r0, -M_ZNO * r1, -M_ZNO * r2,
                -M_FE2O3 * ro, M_FEOH3 * rp, -2.0 * rz - 6.0 * ro + 3.0 * rp,
                M_ZN * rz, M_FE * (2.0 * ro - rp), 0.0)
