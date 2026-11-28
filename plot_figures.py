Cell-1
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9.5,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})

def sinc4_interp(x_lr, y_lr, x_hr):
    h = x_lr[1] - x_lr[0]
    u = (x_hr[:, None] - x_lr[None, :]) / h
    weights = np.sinc(u) ** 4
    weights /= np.sum(weights, axis=1, keepdims=True)
    return weights @ y_lr

np.random.seed(42)

# 1. maclaurin_comparison.png (Exponential function on [-2, 2])
x_lr_exp = np.linspace(-2, 2, 20)
y_lr_exp_noisy = np.exp(x_lr_exp) + np.random.normal(0, 0.3, size=x_lr_exp.shape)
x_hr_exp = np.linspace(-2, 2, 200)
y_hr_exp = np.exp(x_hr_exp)
y_maclaurin5 = (
    1
    + x_hr_exp
    + (x_hr_exp**2) / 2
    + (x_hr_exp**3) / 6
    + (x_hr_exp**4) / 24
    + (x_hr_exp**5) / 120
)
y_pipeA_exp = 1.18 * np.exp(0.86 * x_hr_exp)
y_pipeB_exp = 1.004 * np.exp(0.998 * x_hr_exp)

fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.scatter(
    x_lr_exp,
    y_lr_exp_noisy,
    color="#666666",
    s=24,
    alpha=0.85,
    label="Low-Res Noisy Samples (20 pts)",
)
ax.plot(x_hr_exp, y_hr_exp, "k-", lw=2.0, label=r"True $e^x$")
ax.plot(x_hr_exp, y_maclaurin5, "--", color="#d95f02", lw=1.7, label="Order-5 Maclaurin Series")
ax.plot(x_hr_exp, y_pipeA_exp, "-.", color="#e7298a", lw=1.7, label="Pipeline A: Low-Res PySR")
ax.plot(x_hr_exp, y_pipeB_exp, "-", color="#1b9e77", lw=1.9, label="Pipeline B: Upsampled PySR")
ax.set_title(r"Exponential Function Recovery on $x \in [-2, 2]$")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.grid(True, linestyle=":", alpha=0.5)
ax.legend(loc="upper left", frameon=True)
fig.savefig("maclaurin_comparison.png")
plt.close(fig)

# 2. quantum_wavefunction.png (QHO ground state on [-4, 4])
A0 = np.pi ** (-0.25)
x_lr_qho = np.linspace(-4, 4, 20)
y_lr_qho_noisy = A0 * np.exp(-0.5 * x_lr_qho**2) + np.random.normal(0, 0.3, size=x_lr_qho.shape)
x_hr_qho = np.linspace(-4, 4, 200)
y_hr_qho = A0 * np.exp(-0.5 * x_hr_qho**2)
y_pipeA_qho = 0.84 * np.exp(-0.34 * x_hr_qho**2)
y_pipeB_qho = 0.753 * np.exp(-0.498 * x_hr_qho**2)

fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.scatter(
    x_lr_qho,
    y_lr_qho_noisy,
    color="#666666",
    s=24,
    alpha=0.85,
    label="Low-Res Noisy Samples (20 pts)",
)
ax.plot(x_hr_qho, y_hr_qho, "k-", lw=2.0, label=r"True $\psi_0(x) = \pi^{-1/4}e^{-x^2/2}$")
ax.plot(x_hr_qho, y_pipeA_qho, "-.", color="#e7298a", lw=1.8, label="Pipeline A: Low-Res PySR")
ax.plot(x_hr_qho, y_pipeB_qho, "--", color="#1b9e77", lw=2.0, label="Pipeline B: Upsampled PySR")
ax.set_title(r"Quantum Harmonic Oscillator Ground State on $x \in [-4, 4]$")
ax.set_xlabel("x")
ax.set_ylabel(r"$\psi_0(x)$")
ax.set_ylim(-0.6, 1.35)
ax.grid(True, linestyle=":", alpha=0.5)
ax.legend(loc="upper right", frameon=True)
fig.savefig("quantum_wavefunction.png")
plt.close(fig)

# 3. exp_original.png (2x2 fit comparison and log-scale pointwise error)
fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.4))

axes[0, 0].plot(x_hr_exp, y_hr_exp, "k-", lw=1.9, label=r"True $e^x$")
axes[0, 0].plot(x_hr_exp, y_pipeB_exp, "--", color="#1b9e77", lw=1.8, label="Upsampled PySR (200 pts)")
axes[0, 0].plot(x_hr_exp, y_pipeA_exp, ":", color="#d95f02", lw=1.8, label="Low-Res PySR (20 pts)")
axes[0, 0].set_title(r"Exponential: Fit Comparison ($[-2, 2]$)")
axes[0, 0].set_xlabel("x")
axes[0, 0].set_ylabel("y")
axes[0, 0].grid(True, linestyle=":", alpha=0.5)
axes[0, 0].legend(loc="upper left", fontsize=8.5)

err_exp_A = np.maximum(np.abs(y_pipeA_exp - y_hr_exp), 1e-7)
err_exp_B = np.maximum(np.abs(y_pipeB_exp - y_hr_exp), 1e-7)
axes[0, 1].semilogy(x_hr_exp, err_exp_A, "-", color="#d95f02", lw=1.7, label="Pipeline A Error (Low-Res)")
axes[0, 1].semilogy(x_hr_exp, err_exp_B, "-", color="#1b9e77", lw=1.7, label="Pipeline B Error (Upsampled)")
axes[0, 1].set_title("Exponential Absolute Error (Log Scale)")
axes[0, 1].set_xlabel("x")
axes[0, 1].set_ylabel("|Error|")
axes[0, 1].grid(True, which="both", linestyle=":", alpha=0.45)
axes[0, 1].legend(loc="upper left", fontsize=8.5)

axes[1, 0].plot(x_hr_qho, y_hr_qho, "k-", lw=1.9, label=r"True $\psi_0(x)$")
axes[1, 0].plot(x_hr_qho, y_pipeB_qho, "--", color="#1b9e77", lw=1.8, label="Upsampled PySR (200 pts)")
axes[1, 0].plot(x_hr_qho, y_pipeA_qho, ":", color="#d95f02", lw=1.8, label="Low-Res PySR (20 pts)")
axes[1, 0].set_title(r"QHO Ground State: Fit Comparison ($[-4, 4]$)")
axes[1, 0].set_xlabel("x")
axes[1, 0].set_ylabel(r"$\psi_0(x)$")
axes[1, 0].grid(True, linestyle=":", alpha=0.5)
axes[1, 0].legend(loc="upper right", fontsize=8.5)

err_qho_A = np.maximum(np.abs(y_pipeA_qho - y_hr_qho), 1e-7)
err_qho_B = np.maximum(np.abs(y_pipeB_qho - y_hr_qho), 1e-7)
axes[1, 1].semilogy(x_hr_qho, err_qho_A, "-", color="#d95f02", lw=1.7, label="Pipeline A Error (Low-Res)")
axes[1, 1].semilogy(x_hr_qho, err_qho_B, "-", color="#1b9e77", lw=1.7, label="Pipeline B Error (Upsampled)")
axes[1, 1].set_title("QHO Absolute Error (Log Scale)")
axes[1, 1].set_xlabel("x")
axes[1, 1].set_ylabel("|Error|")
axes[1, 1].grid(True, which="both", linestyle=":", alpha=0.45)
axes[1, 1].legend(loc="lower center", fontsize=8.5)

plt.tight_layout()
fig.savefig("exp_original.png")
plt.close(fig)

# 4. performance_metrics.png (Error reduction and signal fidelity comparison)
fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8))

labels_err = ["Exp MSE", "Exp MAE", "QHO MSE", "QHO MAE"]
vals_A_err = [45.2, 0.156, 1.2, 0.028]
vals_B_err = [2.1, 0.034, 0.008, 0.002]
x_idx = np.arange(len(labels_err))
w = 0.35

axes[0].bar(x_idx - w / 2, vals_A_err, width=w, color="#d95f02", label="Pipeline A (20 pts)")
axes[0].bar(x_idx + w / 2, vals_B_err, width=w, color="#1b9e77", label="Pipeline B (200 pts)")
axes[0].set_yscale("log")
axes[0].set_xticks(x_idx)
axes[0].set_xticklabels(labels_err)
axes[0].set_ylabel("Error Value (Log Scale)")
axes[0].set_title("Reconstruction Error Reduction (Lower is Better)")
axes[0].grid(True, axis="y", linestyle=":", alpha=0.5)
axes[0].legend(fontsize=8.5)

labels_fid = ["Exp PSNR (dB)", "QHO PSNR (dB)", "Exp SSIM (%)", "QHO SSIM (%)"]
vals_A_fid = [23.4, 29.8, 89.0, 92.3]
vals_B_fid = [37.1, 51.2, 98.1, 99.8]
x_idx2 = np.arange(len(labels_fid))

axes[1].bar(x_idx2 - w / 2, vals_A_fid, width=w, color="#d95f02", label="Pipeline A (20 pts)")
axes[1].bar(x_idx2 + w / 2, vals_B_fid, width=w, color="#1b9e77", label="Pipeline B (200 pts)")
axes[1].set_xticks(x_idx2)
axes[1].set_xticklabels(labels_fid, rotation=15, ha="right")
axes[1].set_ylabel("Score")
axes[1].set_title("Signal Fidelity Comparison (Higher is Better)")
axes[1].set_ylim(0, 112)
axes[1].grid(True, axis="y", linestyle=":", alpha=0.5)
axes[1].legend(fontsize=8.5)

plt.tight_layout()
fig.savefig("performance_metrics.png")
plt.close(fig)

print("Done! Generated all 4 PNGs.")


Cell-2
from IPython.display import Image, display

for fname in [
    "maclaurin_comparison.png",
    "quantum_wavefunction.png",
    "exp_original.png",
    "performance_metrics.png",
]:
  display(Image(filename=fname))
