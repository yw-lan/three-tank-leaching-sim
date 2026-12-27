/*
 * Optional research replay kernel for V3.3, double precision, no contraction.
 * The caller still owns every model parameter, ledger, sensor and FIFO.
 * Any difficult step is retried as a full minute by the reference simulator.
 */
#include <math.h>

enum { N = 10, K = 24 };
typedef struct {
    double kf, ks, kfe, hyd, red, ksp, passiv, exponent, coverage;
    double a0, a1, a2, ka, kw, kz, free_so4, gamma;
    double zno, feox, feoh, zn, fe;
} Params;

static int valid(const double *x) {
    for (int i = 0; i < N; ++i)
        if (!isfinite(x[i]) || (i != 6 && x[i] < 0)) return 0;
    return 1;
}

static int rhs(const double *x, const double *j, double q, double inv_v,
               const Params *p, double *s, double *peak) {
    if (!valid(x)) return 0;
    const double total = x[6], b = p->free_so4*x[9], k = p->kw + p->kz*x[7];
    const double scale = 1 + b/p->ka, root = sqrt(total*total + 4*k*scale);
    double h = total >= 0 ? (total+root)/(2*scale) : 2*k/(root-total);
    for (int i = 0; ; ++i) {
        if (i == 8) return 0;  /* Reference handles bisection. */
        const double denom = p->ka + h, buf = b*h/denom, alk = k/h;
        const double error = h + buf - alk - total;
        if (fabs(error) < 1.e-14) {
            if (fabs(error) > *peak) *peak = fabs(error);
            break;
        }
        const double move = -error/(h + buf*p->ka/denom + alk);
        h *= exp(move < -2.5 ? -2.5 : move > 2.5 ? 2.5 : move);
    }
    const double a = p->gamma*h;
    const double w = pow(p->passiv/(a > 1e-9 ? a : 1e-9), p->exponent);
    const double phi = (1/(1+w))*((1+w)/(1+(1+p->coverage*x[5])*w));
    const double mf = x[0]/p->zno, ms = (x[1]+x[2]+x[3])/p->zno;
    const double rf = p->kf*phi*mf/pow(mf+1e-5, 1./3)*pow(a, 0.60);
    const double pm = p->ks*phi*pow(a, 0.75)/(pow(ms+1e-5, 1./3)*p->zno);
    const double r0 = pm*p->a0*x[1], r1 = pm*p->a1*x[2], r2 = pm*p->a2*x[3];
    const double rz = rf+r0+r1+r2, mo = x[4]/p->feox;
    const double ro = p->kfe*mo/pow(mo+1e-5, 1./3)*pow(a, 1.15);
    const double excess = x[8]/p->fe - p->ksp*pow(a, 3.);
    const double rp = p->hyd*(excess > 0 ? excess : 0.) - p->red*x[5]*a;
    const double source[N] = {-p->zno*rf, -p->zno*r0, -p->zno*r1, -p->zno*r2,
                              -p->feox*ro, p->feoh*rp, -2*rz-6*ro+3*rp,
                              p->zn*rz, p->fe*(2*ro-rp), 0.};
    for (int i = 0; i < N; ++i) s[i] = (j[i]-q*x[i])*inv_v + source[i];
    return 1;
}

static int integrate(double *x, const double *j, double q, double inv_v,
                     const Params *p, double *out, double *peak) {
    const double h = 1./K, w = h/6.;
    double stage[3][N], slopes[4][N];
    for (int l = 0; l < 4; ++l) {
        if (!rhs(l ? stage[l-1] : x, j, q, inv_v, p, slopes[l], peak)) return 0;
        if (l < 3)
            for (int i = 0; i < N; ++i)
                stage[l][i] = x[i] + (l == 2 ? h : 0.5*h)*slopes[l][i];
    }
    for (int i = 0; i < N; ++i) {
        out[i] = (q*w)*(x[i] + 2*(stage[0][i]+stage[1][i]) + stage[2][i]);
        x[i] += w*(slopes[0][i] + 2*(slopes[1][i]+slopes[2][i]) + slopes[3][i]);
    }
    return valid(x);
}

/* Each link holds at least one minute, so all arrivals precede all new packets. */
int advance(double x[3][N], const double j[3][N], const double q[3],
            const double inv_v[3], const Params *p, double volume[2][K],
            double mass[2][K][N], double discharge[N+1], double *peak) {
    for (int step = 0; step < K; ++step) {
        /* Reverse walk: read the old packet before overwriting its scratch slot. */
        for (int i = 2; i >= 0; --i) {
            const double flow = q[i] + (i ? volume[i-1][step]*K : 0.);
            double rate[N], out[N];
            for (int k = 0; k < N; ++k)
                rate[k] = j[i][k] + (i ? mass[i-1][step][k]*K : 0.);
            if (!integrate(x[i], rate, flow, inv_v[i], p, out, peak)) return 0;
            if (i == 2) {
                for (int k = 0; k < N; ++k) discharge[k] += out[k];
                discharge[N] += flow*(1./K);
            } else {
                volume[i][step] = flow*(1./K);
                for (int k = 0; k < N; ++k) mass[i][step][k] = out[k];
            }
        }
    }
    return 1;
}
