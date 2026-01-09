#El codigo plotea la funcion Mittag - Leffler para distintos valores de alfa 
#entre 0 y 1, usando el script ml.py. 
#Nos interesa graficar el decaimiento de E_alpha(-\lambda_k*\phi(t)^alpha)
import numpy as np
import matplotlib.pyplot as plt
from ml import ml

# Parameter and variable
lambda_k = 1**2 
times = np.linspace(0.0001, 10, 150)
alpha = np.linspace(0.1, 1.1, 11)

#functions Phi
rho = 0.4
function_rho = (times**rho)/rho
function_log = np.log(times)

plt.figure()
plt.plot(times, function_rho, label=rf"$\rho={rho:.2f}$")
plt.xlabel(r"$t$")
plt.ylabel(r"$\Psi(t)=t^{\rho}/{\rho}$")
plt.legend()
plt.grid(True)
plt.show()

plt.figure()
plt.plot(times, function_log)
plt.xlabel(r"$t$")
plt.ylabel(r"$\Psi(t)=log(t)$")
plt.legend()
plt.grid(True)
plt.show()

plt.figure()

for a in alpha:
    E = ml(-lambda_k*times**a, a)
    plt.plot(times, E, label=rf"$\alpha={a:.2f}$")

plt.xlabel(r"$t$")
plt.ylabel(r"$E_{\alpha}(-t)$")
plt.legend()
plt.grid(True)
plt.show()
