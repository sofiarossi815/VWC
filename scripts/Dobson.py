import numpy as np
import matplotlib.pyplot as plt

def mv2alpha_Dobs(mv,freq,sa,ca,theta_rad):
	mv = np.array(mv, dtype=np.float64)
	T = 20
	# Soil porosity and density calculations
	por = 0.505 - 0.142 * sa - 0.037 * ca
	fv = 1.0 - por
	epss = 4.7 * ((1.01 + 0.44 * por) ** 2 - 0.062)  # solid soil permittivity
	ross = (np.sqrt(epss + 0.062) - 1.01) / 0.44  # soil solid density
	rob = fv * ross  # bulk density


	# Frequency in Hz
	freq_soil = freq / 1e9

	# Dobson model parameters
	alphaa = 0.65

	# Soil solids and air contributions
	g1 = 1.0 + (rob / ross) * (epss ** alphaa - 1.0)

	# Relaxation time of water
	tw = (1.1109e-10 - 3.824e-12 * T + 6.938e-14 * T ** 2 - 5.096e-16 * T ** 3)
	f0 = freq * tw

	# Beta parameters
	beta_real = 1.2748 - 0.519 * sa - 0.152 * ca
	beta_img = 1.33797 - 0.603 * sa - 0.166 * ca

	# Effective conductivity
	if freq_soil > 1.3:
	    sigma_eff = -1.645 + 1.939 * rob - 2.25622 * sa + 1.594 * ca
	else:
	    sigma_eff = 0.0467 + 0.22049 * rob - 0.4111 * sa + 0.6614 * ca

	# Permittivity of water at zero frequency
	ew0 = 88.045 - 0.4147 * T + 6.2958e-4 * T ** 2 + 1.075e-5 * T ** 3

	# Real and imaginary parts of water contribution
	g2_real = (4.9 + (ew0 - 4.9) / (1.0 + f0 ** 2)) ** alphaa
	g2_img = (((ew0 - 4.9) * f0) / (1.0 + f0 ** 2) +
		  (sigma_eff / (2.0 * np.pi * freq * 8.854e-12)) * ((ross - rob) / (ross * mv))) ** alphaa

	# Compute permittivity for each moisture value

	eps_s_re = (g1 + (mv ** beta_real) * (g2_real - 1.0)) ** (1.0 / alphaa)
	eps_s_im = ((mv ** beta_img) * g2_img) ** (1.0 / alphaa)

	# Correction for low frequency
	if freq_soil <= 1.3:
	    eps_s_re = 1.15 * eps_s_re - 0.68
	cs_0_ini = np.cos(theta_rad)
	sn_0_ini = np.sin(theta_rad)
	beta1_HH = np.sqrt(eps_s_re - sn_0_ini**2)
	alpha_HH = np.abs(1.0 - eps_s_re) / np.abs((cs_0_ini + beta1_HH)**2)
	alpha_VV = np.abs((1.0 - eps_s_re)*(sn_0_ini**2 - eps_s_re*(1.0 + sn_0_ini**2))) / np.abs((eps_s_re * cs_0_ini + beta1_HH)**2)

	return eps_s_re, eps_s_im, alpha_HH, alpha_VV

def alpha2mv_VV_Dobs(alpha_retr,theta_rad,cs,sn,freq,sa,ca):
	alpha_retr = np.array(alpha_retr, dtype=np.float64)
	T = 20
	sa = sa*100
	ca = ca*100
	sn_0 = sn
	cs_0 = cs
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
	eps_s_re = np.real(xx3)**2 + sn_0**2

	sa = sa/100
	ca = ca/100
	# Soil porosity and density calculations
	por = 0.505 - 0.142 * sa - 0.037 * ca
	fv = 1.0 - por
	epss = 4.7 * ((1.01 + 0.44 * por) ** 2 - 0.062)  # solid soil permittivity
	ross = (np.sqrt(epss + 0.062) - 1.01) / 0.44  # soil solid density
	rob = fv * ross  # bulk density
	# Frequency in Hz

	freq_soil = freq / 1e9

	'''if freq_soil <= 1.3:
	    eps_s_re = (eps_s_re + 0.68)/1.15'''

	if freq_soil <= 1.3:
	    eps_s_re = (eps_s_re + 0.68)/1.15

	# Dobson model parameters
	alphaa = 0.65

	# Soil solids and air contributions
	g1 = 1.0 + (rob / ross) * (epss ** alphaa -1.0)

	# Relaxation time of water
	tw = (1.1109e-10 - 3.824e-12 * T + 6.938e-14 * T ** 2 - 5.096e-16 * T ** 3)
	f0 = freq * tw

	# Beta parameters
	beta_real = 1.2748 - 0.519 * sa - 0.152 * ca
	beta_img = 1.33797 - 0.603 * sa - 0.166 * ca

	# Effective conductivity
	if freq_soil > 1.3:
	    sigma_eff = -1.645 + 1.939 * rob - 2.25622 * sa + 1.594 * ca
	else:
	    sigma_eff = 0.0467 + 0.22049 * rob - 0.4111 * sa + 0.6614 * ca

	# Permittivity of water at zero frequency
	ew0 = 88.045 - 0.4147 * T + 6.2958e-4 * T ** 2 + 1.075e-5 * T ** 3

	# Real and imaginary parts of water contribution
	g2_real = (4.9 + (ew0 - 4.9) / (1.0 + f0 ** 2)) ** alphaa

	mv_vals = ((eps_s_re**alphaa - g1)/(g2_real-1))**(1/beta_real)

	return mv_vals

def alpha2mv_HH_Dobs(alpha_retr,theta_rad,cs,sn,freq,sa,ca):

	ca = ca*100
	sa = sa*100
	alpha_retr = np.array(alpha_retr, dtype=np.float64)
	T = 20
	KK = alpha_retr
	fact = (1 + KK) / (1 - KK)
	eps_s_re = (fact * cs)**2 + (sn)**2

	ca = ca/100
	sa = sa/100
	# Soil porosity and density calculations
	por = 0.505 - 0.142 * sa - 0.037 * ca
	fv = 1.0 - por
	epss = 4.7 * ((1.01 + 0.44 * por) ** 2 - 0.062)  # solid soil permittivity
	ross = (np.sqrt(epss + 0.062) - 1.01) / 0.44  # soil solid density
	rob = fv * ross  # bulk density
	# Frequency in Hz

	freq_soil = freq / 1e9
	# Initialize output arrays
	'''if freq_soil <= 1.3:
	    eps_s_re = 1.15 * eps_s_re - 0.68'''
	if freq_soil <= 1.3:
	    eps_s_re = (eps_s_re + 0.68)/1.15
	# Dobson model parameters
	alphaa = 0.65

	# Soil solids and air contributions
	g1 = 1.0 + (rob / ross) * (epss ** alphaa -1.0)

	# Relaxation time of water
	tw = (1.1109e-10 - 3.824e-12 * T + 6.938e-14 * T ** 2 - 5.096e-16 * T ** 3)
	f0 = freq * tw

	# Beta parameters
	beta_real = 1.2748 - 0.519 * sa - 0.152 * ca
	beta_img = 1.33797 - 0.603 * sa - 0.166 * ca

	# Effective conductivity
	if freq_soil > 1.3:
	    sigma_eff = -1.645 + 1.939 * rob - 2.25622 * sa + 1.594 * ca
	else:
	    sigma_eff = 0.0467 + 0.22049 * rob - 0.4111 * sa + 0.6614 * ca

	# Permittivity of water at zero frequency
	ew0 = 88.045 - 0.4147 * T + 6.2958e-4 * T ** 2 + 1.075e-5 * T ** 3

	# Real and imaginary parts of water contribution
	g2_real = (4.9 + (ew0 - 4.9) / (1.0 + f0 ** 2)) ** alphaa

	mv_vals = ((eps_s_re**alphaa - g1)/(g2_real-1))**(1/beta_real)

	return  mv_vals

'''freq = 1.3e9
sa = 0.68
ca = 0.07
theta_rad = np.deg2rad(float())
cs = np.cos(theta_rad)
sn = np.sin(theta_rad)
mv = np.arange(0.005,0.7,0.01)
eps_s_re, eps_s_im, alpha_HH, alpha_VV = mv2alpha_Dobs(mv,freq,sa,ca,theta_rad)
plt.figure()
plt.plot(alpha_HH**2,mv,label='HH')
plt.plot(alpha_VV**2,mv,label='VV')
plt.xlabel('alpha^2')
plt.ylabel('mv')
plt.legend()
plt.show()
mv_HH = alpha2mv_HH_Dobs(alpha_HH,theta_rad,cs,sn,freq,sa,ca)
print('mv HH',mv_HH)

mv_VV = alpha2mv_VV_Dobs(alpha_VV,theta_rad,cs,sn,freq,sa,ca)
print('mv VV',mv_VV)'''


