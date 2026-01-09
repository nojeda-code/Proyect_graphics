import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from ml import ml

# -----------------------
# Parámetros
# -----------------------
lambda_k = 1.0
times = np.linspace(0.0001, 10, 300)
alpha_vals = np.linspace(0.1, 1.1, 40)

# -----------------------
# Figura
# -----------------------
fig, ax = plt.subplots(figsize=(7, 5))
line, = ax.plot([], [], lw=2)

ax.set_xlim(times.min(), times.max())
ax.set_ylim(-0.2, 1.1)
ax.set_xlabel(r"$t$")
ax.set_ylabel(r"$E_{\alpha}(-\lambda t^{\alpha})$")
ax.grid(True)

title = ax.set_title("Título")
# TEXTO DENTRO DEL GRÁFICO
alpha_text = ax.text(
    0.05, 0.90, "", transform=ax.transAxes,
    fontsize=12, bbox=dict(facecolor="white", alpha=0.8)
)
# -----------------------
# Inicialización
# -----------------------
def init():
    line.set_data([], [])
    title.set_text("Animación")
    alpha_text.set_text("")
    return line, title, alpha_text

# -----------------------
# Actualización
# -----------------------
def update(frame):
    a = alpha_vals[frame]
    E = ml(-lambda_k * times**a, a)
    line.set_data(times, E)
    alpha_text.set_text(rf"$\alpha = {a:.2f}$")
    return line, alpha_text

# -----------------------
# Animación
# -----------------------
ani = FuncAnimation(
    fig,
    update,
    frames=len(alpha_vals),
    init_func=init,
    interval=120,
    blit=True
)

plt.show()
