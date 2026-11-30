"""
Confronto tra la formula esatta del backscattering di volume (cross-pol, VH)
e la sua approssimazione semplificata per il regime x << 1, che e' quella
rilevante per questa applicazione (VWC medio-bassi). Il caso x >> 1 e' stato
rimosso dai grafici di confronto in quanto il suo errore relativo e' troppo
elevato per essere considerato accettabile.

In aggiunta, questo script include l'analisi dell'incertezza del metodo di
retrieval "raffinato" (approssimazione quadratica), sviluppato per gestire
correttamente anche i valori di VWC medio-alti in cui x non e' ne' << 1 ne'
>> 1.

Formula esatta (eq. 68/(15) nel documento):
    sigma_VH^veg = A_VH * VWC * cos(theta) * (1 - exp(-(b_VV + b_HH) * VWC * sec(theta)))

Approssimazione (eq. 69/(16), caso x << 1):
    x = b_VH * VWC * sec(theta)
    sigma_VH^veg ~ A_VH * b_VH * VWC^2                  per x << 1  (sviluppo di Taylor al 1° ordine)

Metodo di retrieval raffinato (quadratico, sviluppato successivamente):
    dato x(j) (noto) e R(j) = sigma_VH^veg(j+1) / sigma_VH^veg(j) (misurato),
    si risolve A*x(j+1)^2 + B*x(j+1) + C = 0 con
        A = exp(-x(j))
        B = 1 - exp(-x(j))*(1 + x(j))
        C = -R(j) * x(j) * (1 - exp(-x(j)))
    prendendo la radice positiva.

NOTA: nel testo la formula esatta usa il coefficiente combinato (b_VV + b_HH),
mentre le formule approssimate (e la Tabella 1) usano b_VH. Nel documento
originale i due coefficienti di attenuazione sono trattati come equivalenti/
intercambiabili in questo contesto. Qui li impostiamo allo stesso valore
(b_eff) di default; puoi separarli cambiando B_VV_PLUS_HH.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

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
A_VH = 0.10            # [-] coefficiente di proporzionalita' (valore di esempio)
B_EFF = 0.10           # [m^2/kg]^-1  coefficiente di attenuazione b_VH usato nelle
                       # formule approssimate e per il calcolo di x (come in Tabella 1)
B_VV_PLUS_HH = 0.10    # [m^2/kg]^-1  coefficiente (b_VV + b_HH) usato nella formula
                       # ESATTA. Di default = B_EFF per coerenza col documento;
                       # cambialo se vuoi esplorare uno scostamento tra i due.

VWC_MAX = 4.0                                # kg/m^2 -- range operativo di interesse
VWC_MAX_RAFF = 6.0
VWC = np.linspace(0.01, VWC_MAX, 400)        # kg/m^2, contenuto d'acqua della vegetazione
ANGLES_DEG = [20, 30, 40, 50]                 # angoli di incidenza da confrontare [deg]

# ----------------------------------------------------------------------
# FUNZIONI - formula esatta e approssimazione x << 1
# ----------------------------------------------------------------------
def sigma_exact(vwc, theta_rad, A=A_VH, b_sum=B_VV_PLUS_HH):
    """Formula esatta, eq. (68)."""
    sec = 1.0 / np.cos(theta_rad)
    return A * vwc * np.cos(theta_rad) * (1 - np.exp(-b_sum * vwc * sec))


def sigma_approx_low_x(vwc, theta_rad, A=A_VH, b=B_EFF):
    """Approssimazione valida per x << 1 (sviluppo di Taylor al 1° ordine)."""
    return A * b * vwc**2


def x_param(vwc, theta_rad, b=B_EFF):
    sec = 1.0 / np.cos(theta_rad)
    return b * vwc * sec


# ----------------------------------------------------------------------
# FUNZIONI - metodo di retrieval raffinato (approssimazione quadratica)
# ----------------------------------------------------------------------
def x_next_true(x0, R):
    """Soluzione esatta (numerica) di x1*(1-exp(-x1)) = R*x0*(1-exp(-x0)).
    Rappresenta il valore "vero" di x(j+1), usato come riferimento per
    valutare l'errore dei metodi di retrieval."""
    target = R * x0 * (1 - np.exp(-x0))
    f = lambda x1: x1 * (1 - np.exp(-x1)) - target
    return brentq(f, 1e-9, 50)


def x_next_quadratic(x0, R):
    """Metodo raffinato: espansione di Taylor di e^-x(j+1) centrata su x(j),
    che porta a un'equazione quadratica in x(j+1) (radice positiva)."""
    beta = x0
    A = np.exp(-beta)
    B = 1 - np.exp(-beta) * (1 + beta)
    C = -R * x0 * (1 - np.exp(-x0))
    disc = B**2 - 4 * A * C
    return (-B + np.sqrt(disc)) / (2 * A)


# ----------------------------------------------------------------------
# FIGURA 1: confronto formula esatta vs. approssimazione x << 1
# ----------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
axes = axes.ravel()

for ax, theta_deg in zip(axes, ANGLES_DEG):
    theta = np.radians(theta_deg)

    y_exact = sigma_exact(VWC, theta)
    y_low = sigma_approx_low_x(VWC, theta)

    ax.plot(VWC, y_exact, color="black", lw=3.5, label="Exact formula ")
    ax.plot(VWC, y_low, color="tab:blue", ls="--", lw=3.0, label="Approx. $x \\ll 1$")

    ax.set_title(f"Incidence angle = {theta_deg}°")
    ax.set_xlabel("VWC [kg/m$^2$]")
    ax.set_ylabel(r"$\sigma_{VH}^{veg}$")
    ax.grid(alpha=0.3)

axes[0].legend(loc="upper left")
fig.suptitle("Exact formula vs. the $x \\ll 1$ approximation")
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig("confronto_curve.png", dpi=150)
plt.close(fig)

# ----------------------------------------------------------------------
# FIGURA 2: errore relativo (%) dell'approssimazione x << 1
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 5.5))

for theta_deg in ANGLES_DEG:
    theta = np.radians(theta_deg)
    y_exact = sigma_exact(VWC, theta)
    y_low = sigma_approx_low_x(VWC, theta)
    err_low = 100 * (y_low - y_exact) / y_exact
    ax.plot(VWC, err_low, lw=3.0, label=f"{theta_deg}°")

ax.axhline(0, color="black", lw=1.2)
ax.set_title(r"Relative error, approx. $x \ll 1$")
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

X_LOW_THRESHOLD = 0.1  # reference level below which x << 1 is considered to hold
#ax.axhline(1, color="red", ls="--", lw=2.5, label="threshold x = 1")
ax.axhline(X_LOW_THRESHOLD, color="tab:blue", ls="--", lw=2.5,
           label=f"x $\\ll$ 1 reference (x = {X_LOW_THRESHOLD})")
ax.set_xlabel("VWC [kg/m$^2$]")
ax.set_ylabel("x = b$_{VH}$ · VWC · sec(θ)")
ax.set_title("Parameter x: identifying the valid regime")
ax.grid(alpha=0.3, which="both")
ax.legend(title="Angle")
leg = ax.legend(title="Angle")
leg._legend_box.align = "left"
fig.tight_layout()
fig.savefig("parametro_x.png", dpi=150)
plt.close(fig)

# ----------------------------------------------------------------------
# FIGURA 4 (NUOVA): analisi dell'incertezza del metodo di retrieval
# raffinato (quadratico), come funzione di VWC(j) e dell'ampiezza della
# variazione VWC(j+1)/VWC(j), per i diversi angoli di incidenza.
# Nota: la relazione tra errore relativo e la coppia (x(j), variazione %)
# e' in realta' indipendente dall'angolo (dipende solo da x, non da VWC in
# se'). Cio' che cambia con l'angolo e' la corrispondenza tra x(j) e VWC(j)
# (tramite k = b_VH*sec(theta)): ad angoli piu' alti, lo stesso VWC(j)
# corrisponde a un x(j) piu' grande, quindi l'errore a parita' di VWC(j)
# cresce con l'angolo di incidenza.
# ----------------------------------------------------------------------
VWC0_GRID = np.linspace(0.05, VWC_MAX_RAFF, 200)   # VWC(j), valore noto al passo precedente
PCT_CHANGES = [-0.3, -0.1, 0.1, 0.3, 0.5]      # variazioni relative VWC(j+1) vs VWC(j)

fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True)
axes = axes.ravel()

for ax, theta_deg in zip(axes, ANGLES_DEG):
    theta = np.radians(theta_deg)
    k_theta = B_EFF / np.cos(theta)   # x = k_theta * VWC (== B_EFF * sec(theta))

    for pct in PCT_CHANGES:
        err_quad = np.full_like(VWC0_GRID, np.nan)
        for i, vwc0 in enumerate(VWC0_GRID):
            x0 = k_theta * vwc0
            vwc1_true = vwc0 * (1 + pct)
            if vwc1_true <= 0:
                continue
            x1_true = k_theta * vwc1_true
            R = (x1_true * (1 - np.exp(-x1_true))) / (x0 * (1 - np.exp(-x0)))
            x1_quad = x_next_quadratic(x0, R)
            err_quad[i] = 100 * (x1_quad - x1_true) / x1_true

        ax.plot(VWC0_GRID, err_quad, lw=3.0, label=f"{pct*100:+.0f}%")

    ax.axhline(0, color="black", lw=1.2)
    ax.set_title(f"Incidence angle = {theta_deg}°")
    ax.set_xlabel("VWC(i) [kg/m$^2$]")
    ax.set_ylabel("Relative error on\nretrieved VWC(i+1) [%]")
    ax.grid(alpha=0.3)

axes[0].legend(title="VWC(i+1) vs VWC(i)", loc="lower left")
fig.suptitle("Refined quadratic approach: retrieval uncertainty by incidence angle")
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig("incertezza_metodo_raffinato.png", dpi=150)
plt.close(fig)

# ----------------------------------------------------------------------
# TABELLA RIASSUNTIVA numerica (stampata anche a schermo)
# ----------------------------------------------------------------------
print(f"{'theta':>6} {'VWC':>6} {'x':>8} {'exact':>10} {'approx_low':>11} {'err_low%':>10}")
sample_vwc = [0.5, 1, 1.5, 2, 3, 4]
for theta_deg in ANGLES_DEG:
    theta = np.radians(theta_deg)
    for v in sample_vwc:
        v_arr = np.array([v])
        xe = x_param(v_arr, theta)[0]
        ye = sigma_exact(v_arr, theta)[0]
        yl = sigma_approx_low_x(v_arr, theta)[0]
        el = 100 * (yl - ye) / ye
        print(f"{theta_deg:>6} {v:>6.1f} {xe:>8.2f} {ye:>10.4f} {yl:>11.4f} {el:>10.1f}")

print(f"\nMean |relative error| of the refined quadratic method, by incidence angle "
      f"(VWC(j) in [0, {VWC_MAX}] kg/m^2, step sizes {[f'{p*100:+.0f}%' for p in PCT_CHANGES]}):")
for theta_deg in ANGLES_DEG:
    theta = np.radians(theta_deg)
    k_theta = B_EFF / np.cos(theta)
    all_err_quad = []
    for pct in PCT_CHANGES:
        for vwc0 in VWC0_GRID:
            x0 = k_theta * vwc0
            vwc1_true = vwc0 * (1 + pct)
            if vwc1_true <= 0:
                continue
            x1_true = k_theta * vwc1_true
            R = (x1_true * (1 - np.exp(-x1_true))) / (x0 * (1 - np.exp(-x0)))
            all_err_quad.append(100 * (x_next_quadratic(x0, R) - x1_true) / x1_true)
    print(f"  {theta_deg:>3}°: {np.mean(np.abs(all_err_quad)):.2f}%")

print("\nFigures saved to /mnt/user-data/outputs/:")
print(" - confronto_curve.png")
print(" - errore_relativo.png")
print(" - parametro_x.png")
print(" - incertezza_metodo_raffinato.png")
