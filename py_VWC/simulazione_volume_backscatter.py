"""
Confronto tra la formula esatta del backscattering di volume (cross-pol, VH)
e le sue due approssimazioni semplificate (regime x>>1 e regime x<<1).

Formula esatta (eq. 68/(15) nel documento):
    sigma_VH^veg = A_VH * VWC * cos(theta) * (1 - exp(-(b_VV + b_HH) * VWC * sec(theta)))

Approssimazioni (eq. 69/(16)):
    x = b_VH * VWC * sec(theta)
    sigma_VH^veg ~ A_VH * VWC * cos(theta)              per x >> 1   (attenuazione satura)
    sigma_VH^veg ~ A_VH * b_VH * VWC^2                  per x << 1   (sviluppo di Taylor al 1° ordine)

NOTA: nel testo la formula esatta usa il coefficiente combinato (b_VV + b_HH),
mentre le formule approssimate (e la Tabella 1) usano b_VH. Nel documento
originale i due coefficienti di attenuazione sono trattati come equivalenti/
intercambiabili in questo contesto (b_VH viene usato come rappresentativo del
termine di attenuazione totale). Qui lasciamo i due parametri distinti ma,
di default, li impostiamo allo stesso valore (b_eff) in modo da riprodurre
esattamente la logica del documento; puoi separarli cambiando B_VV_PLUS_HH.
"""

import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# GLOBAL PLOT STYLE: thicker lines, larger bold fonts
# ----------------------------------------------------------------------
plt.rcParams.update({
    "font.size": 14,
    "font.weight": "bold",
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.labelsize": 14,
    "axes.labelweight": "bold",
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "legend.title_fontsize": 13,
    "lines.linewidth": 3.0,
    "axes.linewidth": 1.5,
    "figure.titlesize": 18,
    "figure.titleweight": "bold",
})

# ----------------------------------------------------------------------
# PARAMETRI SINTETICI (modifica liberamente questi valori)
# ----------------------------------------------------------------------
A_VH = 0.10          # [-] coefficiente di proporzionalita' (valore di esempio)
B_EFF = 0.10          # [m^2/kg]^-1  coefficiente di attenuazione b_VH usato nelle
                       # formule approssimate e per il calcolo di x (come in Tabella 1)
B_VV_PLUS_HH = 0.10   # [m^2/kg]^-1  coefficiente (b_VV + b_HH) usato nella formula
                       # ESATTA. Di default = B_EFF per coerenza col documento;
                       # cambialo se vuoi esplorare uno scostamento tra i due.

VWC = np.linspace(0.01, 8.0, 400)          # kg/m^2, contenuto d'acqua della vegetazione
ANGLES_DEG = [20, 30, 40, 50]               # angoli di incidenza da confrontare [deg]

# ----------------------------------------------------------------------
# FUNZIONI
# ----------------------------------------------------------------------
def sigma_exact(vwc, theta_rad, A=A_VH, b_sum=B_VV_PLUS_HH):
    """Formula esatta, eq. (68)."""
    sec = 1.0 / np.cos(theta_rad)
    return A * vwc * np.cos(theta_rad) * (1 - np.exp(-b_sum * vwc * sec))


def sigma_approx_high_x(vwc, theta_rad, A=A_VH):
    """Approssimazione valida per x >> 1 (attenuazione totale, satura)."""
    return A * vwc * np.cos(theta_rad)


def sigma_approx_low_x(vwc, theta_rad, A=A_VH, b=B_EFF):
    """Approssimazione valida per x << 1 (sviluppo di Taylor al 1° ordine)."""
    return A * b * vwc**2


def x_param(vwc, theta_rad, b=B_EFF):
    sec = 1.0 / np.cos(theta_rad)
    return b * vwc * sec


# ----------------------------------------------------------------------
# FIGURA 1: confronto delle tre curve per ciascun angolo
# ----------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
axes = axes.ravel()

for ax, theta_deg in zip(axes, ANGLES_DEG):
    theta = np.radians(theta_deg)

    y_exact = sigma_exact(VWC, theta)
    y_high = sigma_approx_high_x(VWC, theta)
    y_low = sigma_approx_low_x(VWC, theta)
    x_vals = x_param(VWC, theta)

    ax.plot(VWC, y_exact, color="black", lw=3.5, label="Exact formula (68)")
    ax.plot(VWC, y_high, color="tab:red", ls="--", lw=3.0, label="Approx. $x \\gg 1$")
    ax.plot(VWC, y_low, color="tab:blue", ls="--", lw=3.0, label="Approx. $x \\ll 1$")

    # highlight the point where x = 1 (threshold between the two regimes)
    idx_cross = np.argmin(np.abs(x_vals - 1))
    ax.axvline(VWC[idx_cross], color="gray", ls=":", lw=2)
    ax.text(VWC[idx_cross], ax.get_ylim()[1]*0.02, "  x=1",
            rotation=90, va="bottom", fontsize=11, fontweight="bold", color="gray")

    ax.set_title(f"Incidence angle = {theta_deg}°")
    ax.set_xlabel("VWC [kg/m$^2$]")
    ax.set_ylabel(r"$\sigma_{VH}^{veg}$")
    ax.grid(alpha=0.3)

axes[0].legend(loc="upper left")
fig.suptitle("Exact formula vs. simplified approximations")
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig("confronto_curve.png", dpi=150)
plt.close(fig)

# ----------------------------------------------------------------------
# FIGURA 2: errore relativo (%) delle due approssimazioni rispetto all'esatta
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for theta_deg in ANGLES_DEG:
    theta = np.radians(theta_deg)
    y_exact = sigma_exact(VWC, theta)
    y_high = sigma_approx_high_x(VWC, theta)
    y_low = sigma_approx_low_x(VWC, theta)

    err_high = 100 * (y_high - y_exact) / y_exact
    err_low = 100 * (y_low - y_exact) / y_exact

    axes[0].plot(VWC, err_high, lw=3.0, label=f"{theta_deg}°")
    axes[1].plot(VWC, err_low, lw=3.0, label=f"{theta_deg}°")

axes[0].set_title(r"Relative error, approx. $x \gg 1$")
axes[1].set_title(r"Relative error, approx. $x \ll 1$")
# Near VWC->0 the exact formula tends to 0 faster than the linear one
# (x>>1), so the relative error diverges: we clip the Y axis to keep the
# practically relevant range readable.
axes[0].set_ylim(-20, 400)
for ax in axes:
    ax.axhline(0, color="black", lw=1.2)
    ax.set_xlabel("VWC [kg/m$^2$]")
    ax.set_ylabel("Relative error [%]")
    ax.grid(alpha=0.3)
    ax.legend(title="Angle")
fig.tight_layout()
fig.savefig("errore_relativo.png", dpi=150)
plt.close(fig)

# ----------------------------------------------------------------------
# FIGURA 3: parametro x in funzione di VWC e angolo (mappa di validita')
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5.5))
for theta_deg in ANGLES_DEG:
    theta = np.radians(theta_deg)
    x_vals = x_param(VWC, theta)
    ax.plot(VWC, x_vals, lw=3.0, label=f"{theta_deg}°")

ax.axhline(1, color="red", ls="--", lw=2.5, label="threshold x = 1")
ax.set_yscale("log")
ax.set_xlabel("VWC [kg/m$^2$]")
ax.set_ylabel("x = b$_{VH}$ · VWC · sec(${\theta}$)  [log]")
ax.set_title("Parameter x: identifying the valid regime")
ax.grid(alpha=0.3, which="both")
ax.legend(title="Angle")
fig.tight_layout()
fig.savefig("parametro_x.png", dpi=150)
plt.close(fig)

# ----------------------------------------------------------------------
# TABELLA RIASSUNTIVA numerica (stampata anche a schermo)
# ----------------------------------------------------------------------
print(f"{'theta':>6} {'VWC':>6} {'x':>8} {'exact':>10} {'approx_high':>12} {'approx_low':>11} {'err_high%':>10} {'err_low%':>10}")
sample_vwc = [0.5, 1, 2, 3, 4, 6, 8]
for theta_deg in ANGLES_DEG:
    theta = np.radians(theta_deg)
    for v in sample_vwc:
        v_arr = np.array([v])
        xe = x_param(v_arr, theta)[0]
        ye = sigma_exact(v_arr, theta)[0]
        yh = sigma_approx_high_x(v_arr, theta)[0]
        yl = sigma_approx_low_x(v_arr, theta)[0]
        eh = 100*(yh-ye)/ye
        el = 100*(yl-ye)/ye
        print(f"{theta_deg:>6} {v:>6.1f} {xe:>8.2f} {ye:>10.4f} {yh:>12.4f} {yl:>11.4f} {eh:>10.1f} {el:>10.1f}")

print("\nFigures saved to /mnt/user-data/outputs/:")
print(" - confronto_curve.png")
print(" - errore_relativo.png")
print(" - parametro_x.png")
