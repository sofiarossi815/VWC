import numpy as np

import matplotlib.pyplot as plt

# use eps_s_re, eps_s_im, alpha_HH, alpha_VV = mv2alpha_Halli(mv,freq,sa,ca,theta_rad)
def mv2alpha_Halli(mv,freq,sa,ca,theta_rad):
	sa = sa*100
	ca = ca*100
	fr = freq / 1e9

	# Coefficienti tabulati per Hallikainen
	xm = np.array([
		[1.4, 2.862, -0.012, 0.001, 3.803, 0.462, -0.341, 119.006, -0.500, 0.633],
		[4, 2.927, -0.012, -0.001, 5.505, 0.371, 0.062, 114.826, -0.389, -0.547],
		[6, 1.993, 0.002, 0.015, 38.086, -0.176, -0.633, 10.720, 1.256, 1.522],
		[8, 1.997, 0.002, 0.018, 25.579, -0.017, -0.412, 39.793, 0.723, 0.941],
		[10, 2.502, -0.003, -0.003, 10.101, 0.221, -0.004, 77.482, -0.061, -0.135],
		[12, 2.200, -0.001, 0.012, 26.473, 0.013, -0.523, 34.333, 0.284, 1.062],
		[14, 2.301, 0.001, 0.009, 17.918, 0.084, -0.282, 50.149, 0.012, 0.387],
		[16, 2.237, 0.002, 0.009, 15.505, 0.076, -0.217, 48.260, 0.168, 0.289],
		[18, 1.912, 0.007, 0.021, 29.123, -0.190, -0.545, 6.960, 0.822, 1.195]
	])
	xn = np.array([
		[1.4, 0.356, -0.003, -0.008, 5.507, 0.044, -0.002, 17.753, -0.313, 0.206],
		[4, 0.004, 0.001, 0.002, 0.951, 0.005, -0.010, 16.759, 0.192, 0.290],
		[6, -0.123, 0.002, 0.003, 7.502, -0.058, -0.116, 2.942, 0.452, 0.543],
		[8, -0.201, 0.003, 0.003, 11.266, -0.085, -0.155, 0.194, 0.584, 0.581],
		[10, -0.070, 0.000, 0.001, 6.620, 0.015, -0.081, 21.578, 0.293, 0.332],
		[12, -0.142, 0.001, 0.003, 11.868, -0.059, -0.255, 7.817, 0.570, 0.801],
		[14, -0.096, 0.001, 0.002, 8.583, -0.005, -0.153, 28.707, 0.297, 0.357],
		[16, -0.027, -0.001, 0.003, 6.179, 0.074, -0.086, 34.126, 0.143, 0.206],
		[18, -0.071, 0.000, 0.003, 6.938, 0.029, -0.128, 29.945, 0.275, 0.377]
	])

	def interpolate_coeffs(fr, table):
		freqs = table[:, 0]
		coeffs = np.zeros(10)
		for j in range(1, 10):
		    coeffs[j - 1] = np.interp(fr, freqs, table[:, j])
		return coeffs

	y = interpolate_coeffs(fr, xm)
	x = interpolate_coeffs(fr, xn)

	eps_s_re = (y[0] + y[1]*sa + y[2]*ca) + (y[3] + y[4]*sa + y[5]*ca)*mv + (y[6] + y[7]*sa + y[8]*ca)*mv**2
	eps_s_im = (x[0] + x[1]*sa + x[2]*ca) + (x[3] + x[4]*sa + x[5]*ca)*mv + (x[6] + x[7]*sa + x[8]*ca)*mv**2

	# Calcolo alpha_HH e alpha_VV
	
	cs_0_ini = np.cos(theta_rad)
	sn_0_ini = np.sin(theta_rad)
	beta1_HH = np.sqrt(eps_s_re - sn_0_ini**2)
	alpha_HH = np.abs(1.0 - eps_s_re) / np.abs((cs_0_ini + beta1_HH)**2)
	alpha_VV = np.abs((1.0 - eps_s_re)*(sn_0_ini**2 - eps_s_re*(1.0 + sn_0_ini**2))) / np.abs((eps_s_re * cs_0_ini + beta1_HH)**2)
	return eps_s_re, eps_s_im, alpha_HH, alpha_VV
	
# === Funzione di interpolazione dei coefficienti ===
def calc_eps(fr, t):	
	z = np.zeros(10)
	freqs = t[:, 0]
	if fr <= freqs[0]:
		i = 1
	else:
		i = np.searchsorted(freqs, fr)		
		if i >= len(freqs):
		    i = len(freqs) - 1
	t = t.T
	for j in range(1, 10):
		a1 = t[j, i] - t[j, i - 1]		
		a2 = t[0, i] - t[0, i - 1]		
		a = a1 / a2
		b = t[j, i - 1] - a * t[0, i - 1]
		z[j] = a * fr + b	
	
	return z

# === Funzione Ndiele_inv ===
def Ndiele_inv(freq, ca, sa, eps_func):
    xm = np.array([
        [1.4, 2.862, -0.012, 0.001, 3.803, 0.462, -0.341, 119.006, -0.500, 0.633],
        [4, 2.927, -0.012, -0.001, 5.505, 0.371, 0.062, 114.826, -0.389, -0.547],
        [6, 1.993, 0.002, 0.015, 38.086, -0.176, -0.633, 10.720, 1.256, 1.522],
        [8, 1.997, 0.002, 0.018, 25.579, -0.017, -0.412, 39.793, 0.723, 0.941],
        [10, 2.502, -0.003, -0.003, 10.101, 0.221, -0.004, 77.482, -0.061, -0.135],
        [12, 2.200, -0.001, 0.012, 26.473, 0.013, -0.523, 34.333, 0.284, 1.062],
        [14, 2.301, 0.001, 0.009, 17.918, 0.084, -0.282, 50.149, 0.012, 0.387],
        [16, 2.237, 0.002, 0.009, 15.505, 0.076, -0.217, 48.260, 0.168, 0.289],
        [18, 1.912, 0.007, 0.021, 29.123, -0.190, -0.545, 6.960, 0.822, 1.195]
    ]).T

    fr = freq / 1e9
    y = calc_eps(fr, xm.T)

    A = y[7] + y[8] * sa + y[9] * ca
    B = y[4] + y[5] * sa + y[6] * ca
    C = y[1] + y[2] * sa + y[3] * ca - eps_func

    Delta = B**2 - 4 * A * C
    xmv = (-B + np.sqrt(Delta)) / (2 * A)
    return xmv	
    

# use mv = alpha2mv_VV_Halli(alpha_retr,theta,cs_0,sn_0,fr,sa,ca)
def alpha2mv_VV_Halli(alpha_retr,theta,cs_0,sn_0,fr,sa,ca):
	sa = sa*100
	ca = ca*100
	DEN = 1. + sn_0**2 - alpha_retr * cs_0**2
	a1 = -2. * alpha_retr * cs_0 / DEN
	b1 = (-1. + 2. * sn_0**4 - alpha_retr - 2. * alpha_retr * cs_0**2 * sn_0**2) / DEN
	c1 = -(2. * alpha_retr * cs_0 * sn_0**2) / DEN
	d1 = -(cs_0**2) * (sn_0**4) * (1. + alpha_retr) / DEN

	aa, bb, cc, dd = a1, b1, c1, d1

	delta0 = bb**2 - 3.*aa*cc + 12.*dd
	delta1 = 2.*bb**3 - 9.*aa*bb*cc + 27.*aa**2*dd + 27.*cc**2 - 72.*bb*dd
	tmp_tt = np.sqrt(delta1**2 - 4 * delta0**3 + 0j)
	tt = ((delta1 + tmp_tt) / 2.)**(1./3.)

	uu = aa**2 / 4. - (2./3.) * bb
	vv = tt / 3. + delta0 / (3. * tt)
	SS = np.sqrt(uu + vv) / 2.
	ww = (aa**3 - 4.*aa*bb + 8.*cc) / (8.*SS)

	rad13 = np.sqrt(2.*uu - vv - ww + 0j)
	rad24 = np.sqrt(2.*uu - vv + ww + 0j)

	xx3 = -aa/4. + SS + 0.5 * rad13
	eps_func = np.real(xx3)**2 + sn_0**2

	xmv = Ndiele_inv(fr, ca, sa, eps_func)

	return(xmv)
	
	
    
# use mv = alpha2mv_HH_Halli(alpha_retr,theta_rad,cs,sn,fr,sa,ca)
def alpha2mv_HH_Halli(alpha_retr,theta_rad,cs,sn,fr,sa,ca):
	sa = sa*100
	ca = ca*100
	KK = alpha_retr
	fact = (1 + KK) / (1 - KK)
	eps_func = (fact * cs)**2 + (sn)**2
	mv = Ndiele_inv(fr, ca, sa, eps_func)
	return mv    	
	



'''freq = 5.3e9
sa = 0.68
ca = 0.07
theta_rad = np.deg2rad(float(30))
cs = np.cos(theta_rad)
sn = np.sin(theta_rad)
mv = np.arange(0.005,0.7,0.01)
eps_s_re, eps_s_im, alpha_HH, alpha_VV = mv2alpha_Halli(mv,freq,sa,ca,theta_rad)	
plt.figure()
plt.plot(alpha_HH**2,mv,label='HH')
plt.plot(alpha_VV**2,mv,label='VV')
plt.xlabel('alpha^2')
plt.ylabel('mv')
plt.legend()
plt.show()
mv_HH = alpha2mv_HH_Halli(alpha_HH,theta_rad,cs,sn,freq,sa,ca)
print('mv HH',mv_HH)

mv_VV = alpha2mv_VV_Halli(alpha_VV,theta_rad,cs,sn,freq,sa,ca)
print('mv VV',mv_VV)'''


