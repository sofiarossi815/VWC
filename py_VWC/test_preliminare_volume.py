import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt


############################
# ------- FUNZIONI --------
############################

def X(b,VWC,theta_rad):
    return b * VWC * (1/np.cos(theta_rad))

def A(x):
    return np.exp(-x)

def B(A, x):
    return (1- A * (1+x))

def C(R, A, x):
    return - R * x *(1 - A)


############################
# ------- PARAMETRI --------
############################

VWC = np.linspace(0.3, 5, 50)
b = [0.08, 0.1, 0.12, 0.14]
theta = np.linspace(20, 50, 5)
theta_rad = np.deg2rad(theta)
R_i = np.linspace(0.01, 1.2, 20)

# ----------- A ------------
for i in range(len(b)):
    plt.figure()
    for j in range(len(theta_rad)):
        x = X(b[i], VWC, theta_rad[j])
        a = A(x)
        plt.plot(VWC, a, label=f"? = {theta[j]:.0f}°")
    plt.xlabel("VWC")
    plt.ylabel("A")
    plt.title(f"b = {b[i]}")
    plt.legend()

# ----------- B ------------
for i in range(len(b)):
    plt.figure()
    for j in range(len(theta_rad)):
        x = X(b[i], VWC, theta_rad[j])
        a = A(x)
        b = B(a,x)
        plt.plot(VWC, b, label=f"theta = {theta[j]:.0f}°")
    plt.xlabel("VWC")
    plt.ylabel("B")
    plt.title(f"b = {b[i]}")
    plt.legend()

# ----------- C ------------
for i in range(len(b)):
    plt.figure()
    for j in range(len(theta_rad)):
        x = X(b[i], VWC, theta_rad[j])
        a = A(x)
        for k in range(len(R_i)):
            c = C(R_i[k],a,x)
            plt.plot(VWC, c, label=f"theta = {theta[j]:.0f}°")
    plt.xlabel("VWC")
    plt.ylabel("C")
    plt.title(f"b = {b[i]}")
    plt.legend()


plt.show()  # una sola volta, fuori dai cicli

