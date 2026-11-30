import math
import numpy as np

# ============================================================
# FORWARD MODEL: EPS (MIRONOV)
# ============================================================
def compute_eps_mironov(sm, clay, freq=1.4e9):
    eps_inf = 4.9
    eps0 = 8.854e-12
    C = np.float32(clay)
    C = C*100

    nd = 1.634 - 0.00539 * C + 2.748e-5 * C**2
    kd = 0.03952 - 0.0004038 * C
    mvt = 0.02863 + 0.0030673 * C
    eps0b = 79.8 - 0.854 * C + 0.00327 * C**2
    tau_b = 1.062e-11 + 3.45e-14 * C
    sigma_b = 0.3112 + 0.00467 * C
    sigma_u = 0.3631 + 0.01217 * C
    eps0u = 100.0
    tau_u = 8.5e-12

    def debye(eps0x, taux, sigmax):
        w = 2 * np.pi * freq
        denom = 1.0 + (w * taux)**2
        eps_r = eps_inf + (eps0x - eps_inf) / denom
        eps_i = ((eps0x - eps_inf) * w * taux) / denom + sigmax / (2 * np.pi * eps0 * freq)
        return eps_r, eps_i

    def refr_index(eps_r, eps_i):
        mod = np.sqrt(eps_r**2 + eps_i**2)
        n = np.sqrt((mod + eps_r) / 2.0)
        k = np.sqrt((mod - eps_r) / 2.0)
        return n, k

    eps_rb, eps_ib = debye(eps0b, tau_b, sigma_b)
    eps_ru, eps_iu = debye(eps0u, tau_u, sigma_u)
    nb, kb = refr_index(eps_rb, eps_ib)
    nu, ku = refr_index(eps_ru, eps_iu)

    mv = np.clip(np.float32(sm), 0.0, 0.6)

    '''if mv <= mvt:
        nm = nd + (nb - 1.0) * mv
        km = kd + kb * mv
    else:
        nm = nd + (nb - 1.0) * mvt + (nu - 1.0) * (mv - mvt)
        km = kd + kb * mvt + ku * (mv - mvt)'''
    nm = np.where(
    mv <= mvt,
    nd + (nb - 1.0) * mv,                                   # Formula se la condizione è Vera
    nd + (nb - 1.0) * mvt + (nu - 1.0) * (mv - mvt)         # Formula se la condizione è Falsa
    )

    # Calcolo vettorializzato per km
    km = np.where(
        mv <= mvt,
        kd + kb * mv,                                           # Formula se la condizione è Vera
        kd + kb * mvt + ku * (mv - mvt)                         # Formula se la condizione è Falsa
    )

    return np.float32(nm**2 - km**2)

def mv2alpha_Mir(mv,freq,ca,theta_rad):
    eps_s_re = compute_eps_mironov(mv, ca, freq=freq)
# Calcolo alpha_HH e alpha_VV
    cs_0_ini = np.cos(theta_rad)
    sn_0_ini = np.sin(theta_rad)
    beta1_HH = np.sqrt(eps_s_re - sn_0_ini**2)
    alpha_HH = np.absolute(1.0 - eps_s_re) / np.absolute((cs_0_ini + beta1_HH)**2)
    alpha_VV = np.absolute((1.0 - eps_s_re)*(sn_0_ini**2 - eps_s_re*(1.0 + sn_0_ini**2))) / np.absolute((eps_s_re * cs_0_ini + beta1_HH)**2)
    return eps_s_re, alpha_HH, alpha_VV


# ============================================================
# INVERSIONE ANALITICA: EPS ? SM (MIRONOV PIECEWISE)
# ============================================================
def _quad_roots(a2, a1, a0):
    """Radici dell'equazione a2*x^2 + a1*x + a0 = 0, vettoriali.
    Dove non esistono reali o a2 ~ 0 restituisce NaN (come l'originale: nessuna radice)."""
    D = a1 * a1 - 4.0 * a2 * a0
    ok = (D >= 0) & (np.absolute(a2) > 1e-12)       # NaN in input -> False
    sq = np.sqrt(np.where(D >= 0, D, 0.0))
    den = np.where(ok, 2.0 * a2, 1.0)
    r1 = np.where(ok, (-a1 + sq) / den, np.nan)
    r2 = np.where(ok, (-a1 - sq) / den, np.nan)
    return r1, r2


def compute_sm_mironov_analytic(eps_target, clay, freq=1.4e9):
    """Inversione analitica eps -> sm (Mironov a tratti). Accetta scalari o array (anche 2D)."""
    eps_target = np.asarray(eps_target, dtype=np.float64)
    C = np.asarray(clay, dtype=np.float64) * 100.0

    # parametri
    nd = 1.634 - 0.00539 * C + 2.748e-5 * C**2
    kd = 0.03952 - 0.0004038 * C
    mvt = 0.02863 + 0.0030673 * C

    # Debye
    eps_inf = 4.9
    eps0 = 8.854e-12
    w = 2 * np.pi * freq

    def debye(eps0x, taux, sigmax):
        denom = 1.0 + (w * taux)**2
        eps_r = eps_inf + (eps0x - eps_inf) / denom
        eps_i = ((eps0x - eps_inf) * w * taux) / denom + sigmax / (2 * np.pi * eps0 * freq)
        return eps_r, eps_i

    eps0b = 79.8 - 0.854 * C + 0.00327 * C**2
    tau_b = 1.062e-11 + 3.45e-14 * C
    sigma_b = 0.3112 + 0.00467 * C
    sigma_u = 0.3631 + 0.01217 * C
    eps0u = 100.0
    tau_u = 8.5e-12

    eps_rb, eps_ib = debye(eps0b, tau_b, sigma_b)
    eps_ru, eps_iu = debye(eps0u, tau_u, sigma_u)

    def refr_index(eps_r, eps_i):
        mod = np.sqrt(eps_r**2 + eps_i**2)
        return np.sqrt((mod + eps_r) / 2.0), np.sqrt((mod - eps_r) / 2.0)

    nb, kb = refr_index(eps_rb, eps_ib)
    nu, ku = refr_index(eps_ru, eps_iu)

    # ---- Caso mv <= mvt
    a = nb - 1.0
    b = kb
    A2 = a * a - b * b
    A1 = 2.0 * (nd * a - kd * b)
    A0 = nd * nd - kd * kd - eps_target
    r1a, r2a = _quad_roots(A2, A1, A0)

    # ---- Caso mv > mvt
    ndp = nd + (nb - nu) * mvt
    kdp = kd + (kb - ku) * mvt
    c = nu - 1.0
    B2 = c * c - ku * ku
    B1 = 2.0 * (ndp * c - kdp * ku)
    B0 = ndp * ndp - kdp * kdp - eps_target
    r1b, r2b = _quad_roots(B2, B1, B0)

    # Selezione con la stessa priorità dell'originale (i confronti con NaN sono False)
    cond = [
        (r1a >= 0.0) & (r1a <= mvt) & (r1a <= 0.6),
        (r2a >= 0.0) & (r2a <= mvt) & (r2a <= 0.6),
        (r1b > mvt) & (r1b <= 0.6),
        (r2b > mvt) & (r2b <= 0.6),
    ]
    out = np.select(cond, [r1a, r2a, r1b, r2b], default=np.nan)

    return float(out) if out.ndim == 0 else out

'''def compute_sm_mironov_analytic(eps_target, clay, freq=1.4e9):
    C = np.float32(clay)
    C = C*100


    # parametri
    nd = 1.634 - 0.00539 * C + 2.748e-5 * C**2
    kd = 0.03952 - 0.0004038 * C
    mvt = 0.02863 + 0.0030673 * C

    # Debye
    eps_inf = 4.9
    eps0 = 8.854e-12
    w = 2 * np.pi * freq

    def debye(eps0x, taux, sigmax):
        denom = 1.0 + (w * taux)**2
        eps_r = eps_inf + (eps0x - eps_inf) / denom
        eps_i = ((eps0x - eps_inf) * w * taux) / denom + sigmax / (2 * np.pi * eps0 * freq)
        return eps_r, eps_i

    eps0b = 79.8 - 0.854 * C + 0.00327 * C**2
    tau_b = 1.062e-11 + 3.45e-14 * C
    sigma_b = 0.3112 + 0.00467 * C
    sigma_u = 0.3631 + 0.01217 * C
    eps0u = 100.0
    tau_u = 8.5e-12

    eps_rb, eps_ib = debye(eps0b, tau_b, sigma_b)
    eps_ru, eps_iu = debye(eps0u, tau_u, sigma_u)

    def refr_index(eps_r, eps_i):
        mod = np.sqrt(eps_r**2 + eps_i**2)
        return np.sqrt((mod + eps_r) / 2.0), np.sqrt((mod - eps_r) / 2.0)

    nb, kb = refr_index(eps_rb, eps_ib)
    nu, ku = refr_index(eps_ru, eps_iu)

    # ---- Caso mv <= mvt
    a = nb - 1.0
    b = kb

    A2 = a*a - b*b
    A1 = 2.0 * (nd*a - kd*b)
    A0 = nd*nd - kd*kd - eps_target

    roots = []
    D = A1*A1 - 4*A2*A0
    if D >= 0 and np.absolute(A2) > 1e-12:
        r1 = (-A1 + np.sqrt(D)) / (2*A2)
        r2 = (-A1 - np.sqrt(D)) / (2*A2)
        roots += [r1, r2]

    for r in roots:
        if 0.0 <= r <= mvt and 0.0 <= r <= 0.6:
            return r

    # ---- Caso mv > mvt
    ndp = nd + (nb - nu) * mvt
    kdp = kd + (kb - ku) * mvt
    c = nu - 1.0

    B2 = c*c - ku*ku
    B1 = 2.0 * (ndp*c - kdp*ku)
    B0 = ndp*ndp - kdp*kdp - eps_target

    roots = []
    D = B1*B1 - 4*B2*B0
    if D >= 0 and np.absolute(B2) > 1e-12:
        r1 = (-B1 + np.sqrt(D)) / (2*B2)
        r2 = (-B1 - np.sqrt(D)) / (2*B2)
        roots += [r1, r2]

    for r in roots:
        if mvt < r <= 0.6:
            return r

    return np.nan'''


'''theta_rad = np.deg2rad(30)
clay = 0.67
freq = 5.3e9
eps, alpha_VV, alpha_HH = mv2alpha_Mir(0.01, freq, clay, theta_rad)
mv = compute_sm_mironov_analytic(eps, clay , freq=freq)
print(mv)'''
