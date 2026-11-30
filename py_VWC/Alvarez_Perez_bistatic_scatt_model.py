"""
SPM recovered by IEM2M: bistatic scattering VV polarization
Single scattering contribution, in the plane of incidence
Reference: Alvarez-Perez, 2001, p.307-329
Version for 2D surfaces
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import factorial

# ============================================================================
# INPUT PARAMETERS
# ============================================================================

# Frequency in GHz
freq_GHz = 4.5  # 5.3

# Light speed (approximately, in GHz·cm)
c_light = 30.0

# Wavelength
lambda_wave = c_light / freq_GHz

# Wave number
k = 2.0 * np.pi / lambda_wave

# Magnetic permeability
mur = 1.0

# Electric permittivity (complex)
reps = 10.5
ieps = -0.8
eps = np.complex128(reps + 1j * ieps)

# Correlation length
lcorr = 1.5  # *lambda_wave

# RMS height
sig = 0.25  # *lambda_wave

# ACF flag: 0 for Gaussian, 1 for exponential
aut_c = 1

# Incidence angle (degrees)
theta_i_deg = np.arange(20, 50)
theta_s_deg = theta_i_deg

# Find backscattering angle
nn_back = np.where(theta_s_deg == theta_i_deg)[0]

# Convert to radians
theta_i = np.deg2rad(theta_i_deg)
theta_s = np.deg2rad(theta_s_deg)

# ============================================================================
# WORKING PARAMETERS
# ============================================================================

kx = k * np.sin(theta_i)
kz = k * np.cos(theta_i)
ksx = -k * np.sin(theta_s)
ksz = k * np.cos(theta_s)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def calc_Invv(theta_i, theta_s, k, eps, mur, sig, n):
    """
    Calculate the scattering amplitude (Invv) for VV polarization.

    Parameters:
    -----------
    theta_i : float
        Incidence angle (radians)
    theta_s : array
        Scattering angles (radians)
    k : float
        Wave number
    eps : complex
        Complex permittivity
    mur : float
        Magnetic permeability
    sig : float
        RMS height
    n : int
        Scattering order

    Returns:
    --------
    invv : array
        Scattering amplitude
    """

    cs = np.cos(theta_i)
    s = np.sin(theta_i)

    css = np.cos(theta_s)
    ss = np.sin(theta_s)

    sf = 0.0
    csf = -1.0

    # Wave vector components
    kx = k * s
    kz = k * cs

    ksx = -k * ss
    ksz = k * css

    # Square root terms
    sq = np.sqrt(mur * eps - s * s)
    sqs = np.sqrt(mur * eps - ss * ss)

    # Fresnel reflection coefficients
    Rprl_theta_i = (eps * cs - sq) / (eps * cs + sq)
    Rprl_theta_s = (eps * css - sqs) / (eps * css + sqs)

    # Scattering amplitude
    invv = k * (
        (eps - 1.0) * (
            (1.0 + Rprl_theta_i) * (1.0 + Rprl_theta_s) * s * ss / eps -
            (1.0 - Rprl_theta_i) * (1.0 - Rprl_theta_s) * csf * cs * css
        ) +
        (mur - 1.0) * ((1.0 + Rprl_theta_i) * (1.0 + Rprl_theta_s) * csf)
    )

    return invv


def exp_pow_spect(lcorr, n, kdx):
    """
    Calculate exponential power spectrum (3D).

    Parameters:
    -----------
    lcorr : float
        Correlation length
    n : int
        Scattering order
    kdx : array
        Wavenumber difference

    Returns:
    --------
    wexp : array
        Power spectrum values
    """

    n_float = float(n)

    wexp = (lcorr / n_float) ** 2 * (1.0 + (kdx * lcorr / n_float) ** 2) ** (-1.5)

    return wexp


def gauss_pow_spect(lcorr, n, kdx):
    """
    Calculate Gaussian power spectrum (3D).

    Parameters:
    -----------
    lcorr : float
        Correlation length
    n : int
        Scattering order
    kdx : array
        Wavenumber difference

    Returns:
    --------
    wexp : array
        Power spectrum values
    """

    n_float = float(n)

    wexp = (lcorr ** 2 / (2.0 * n_float)) * np.exp(
        -(kdx * lcorr) ** 2 / (4.0 * n_float)
    )

    return wexp


# ============================================================================
# SCATTERING COEFFICIENT CALCULATION
# ============================================================================

n_loop = 1
n_init = 1

# Initialize scattering coefficient array
scatt_VV = np.zeros_like(theta_s, dtype=float)

# Main loop over scattering orders
for nn in range(n_init - 1, n_loop):
    n = nn + 1

    # Calculate Invv (scattering amplitude)
    Invv = calc_Invv(theta_i, theta_s, k, eps, mur, sig, n)

    # Select power spectrum based on ACF type
    if aut_c == 0:  # Gaussian
        kdx = ksx - kx
        wexp = gauss_pow_spect(lcorr, n, kdx)
    elif aut_c == 1:  # Exponential
        kdx = ksx - kx
        wexp = exp_pow_spect(lcorr, n, kdx)

    # Accumulate scattering contribution
    scatt_VV = scatt_VV + (sig ** (2.0 * n)) * (np.abs(Invv) ** 2) * wexp / factorial(n)

# ============================================================================
# 3D SCATTERING COEFFICIENT
# ============================================================================

scatt_VV = (k * k / 2.0) * np.exp(-(sig ** 2) * (kz ** 2 + ksz ** 2)) * scatt_VV

# Convert to dB scale
scatt_VV = 10.0 * np.log10(scatt_VV)

# Print backscattering value
if len(nn_back) > 0:
    print(f"Backscatter sigma VV: {scatt_VV[nn_back[0]]:.2f} dB")
    print(f"At angle: {np.rad2deg(theta_s[nn_back[0]]):.1f}°")

# ============================================================================
# PLOTTING
# ============================================================================

fig, ax = plt.subplots(figsize=(12, 6))

max_sigma = np.max(scatt_VV)
min_sigma = np.min(scatt_VV)

# Set axis limits
ax.set_xlim(-90, 90)
ax.set_ylim(min_sigma - 10, max_sigma + 10)

# Plot scattering coefficient
ax.plot(theta_s_deg, scatt_VV, linestyle='--', linewidth=2, color='blue')

ax.set_xlabel('Scattering Angle (degrees)', fontsize=12)
ax.set_ylabel('Scattering Coefficient VV (dB)', fontsize=12)
ax.set_title('SPM Bistatic Scattering - Alvarez-Perez Model', fontsize=14)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
