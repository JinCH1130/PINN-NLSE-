import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import warnings
warnings.filterwarnings("ignore")
import time
import json
import psutil
import numpy as np
import tensorflow as tf
import matplotlib as mpl
import matplotlib.pyplot as plt

tf.keras.backend.set_floatx("float32")
np.random.seed(42)
tf.random.set_seed(42)

mpl.rcParams["figure.dpi"] = 300
mpl.rcParams["savefig.dpi"] = 300
mpl.rcParams["figure.facecolor"] = "white"
mpl.rcParams["axes.facecolor"] = "white"
mpl.rcParams["savefig.facecolor"] = "white"
mpl.rcParams["savefig.transparent"] = False
mpl.rcParams["font.family"] = "Times New Roman"
mpl.rcParams["font.size"] = 18
mpl.rcParams["axes.titlesize"] = 18
mpl.rcParams["axes.labelsize"] = 18
mpl.rcParams["xtick.labelsize"] = 18
mpl.rcParams["ytick.labelsize"] = 18
mpl.rcParams["legend.fontsize"] = 18
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["axes.linewidth"] = 0.8
mpl.rcParams["lines.linewidth"] = 1.6
mpl.rcParams["xtick.major.size"] = 4
mpl.rcParams["ytick.major.size"] = 4
mpl.rcParams["xtick.minor.size"] = 2
mpl.rcParams["ytick.minor.size"] = 2
mpl.rcParams["axes.unicode_minus"] = False
mpl.rcParams["text.usetex"] = True
mpl.rcParams["text.latex.preamble"] = r"\usepackage{newtxtext}\usepackage{newtxmath}"

NATURE_COLORS = {
    "blue": "#3B75AF",
    "orange": "#E07A5F",
    "green": "#2A9D8F",
    "red": "#D62828",
    "purple": "#6F4C9B",
    "gray": "#4D4D4D",
    "black": "#000000",
}

def natur_figsize(width="single", aspect=0.75):
    if width == "single":
        w = 3.5
    elif width == "oneandhalf":
        w = 5.2
    else:
        w = 7.2
    return (w, w * aspect)

def savefig_both(fig, png_name, pdf_name):
    fig.savefig(png_name, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_name, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def save_csv(filename, data_dict):
    keys = list(data_dict.keys())
    n = len(data_dict[keys[0]])
    with open(filename, "w") as f:
        f.write(",".join(keys) + "\n")
        for i in range(n):
            f.write(",".join(str(data_dict[k][i]) for k in keys) + "\n")

def measure_rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)

def simpson(y, x):
    n = y.shape[-1]
    if n < 3 or n % 2 == 0:
        return np.trapezoid(y, x, axis=-1)
    h = (x[-1] - x[0]) / (n - 1)
    s = y[..., 0] + y[..., -1] + 4.0 * np.sum(y[..., 1:-1:2], axis=-1) + 2.0 * np.sum(y[..., 2:-2:2], axis=-1)
    return s * h / 3.0

def amplitude(a, b):
    return np.sqrt(a * a + b * b)

def analytic_field(x_grid, t_grid):
    X, T = np.meshgrid(x_grid, t_grid)
    amp = 1.0 / np.cosh(X)
    phase = 0.5 * T
    u_real = amp * np.cos(phase)
    u_imag = amp * np.sin(phase)
    return u_real.astype(np.float32), u_imag.astype(np.float32)

def l2_relative_error(pred, true):
    num = np.sqrt(np.sum((pred - true) ** 2))
    den = np.sqrt(np.sum(true ** 2))
    return float(num / max(den, 1e-14))

@tf.function(reduce_retracing=True)
def sech_tf(x):
    return 1.0 / tf.cosh(x)

class PINN(tf.keras.Model):
    def __init__(self, layers, activation="tanh"):
        super().__init__()
        self.hidden = []
        init = tf.keras.initializers.GlorotUniform(seed=42)
        for i in range(len(layers) - 2):
            self.hidden.append(tf.keras.layers.Dense(layers[i + 1], activation=activation, kernel_initializer=init, bias_initializer="zeros"))
        self.out = tf.keras.layers.Dense(layers[-1], kernel_initializer=init, bias_initializer="zeros")

    @tf.function
    def call(self, x, training=False):
        z = x
        for layer in self.hidden:
            z = layer(z)
        return self.out(z)

@tf.function(reduce_retracing=True)
def eval_u(model, X, training=False):
    y = model(X, training=training)
    s = y[:, 0:1]
    phi = y[:, 1:2]
    x = X[:, 0:1]
    A = sech_tf(x) * tf.sigmoid(s)
    a = A * tf.cos(phi)
    b = A * tf.sin(phi)
    return a, b, A, phi

class PhysicsInformedNN:
    def __init__(self, model, x_domain, t_domain):
        self.model = model
        self.x_domain = x_domain
        self.t_domain = t_domain
        self.N_ic = 4097
        self.N_bc = 2049
        self.N_pde = 60000
        self.pde_batch = 4096
        self.grad_clip = 1.0
        self.stage0_epochs = 4000
        self.stage1_epochs = 3000
        self.w1 = {"ic": 2000.0, "pde": 0.0}
        self.w2 = {"ic": 300.0, "pde": 1.0}
        self._build_data()
        _ = self.model(tf.constant([[0.0, 0.0]], dtype=tf.float32), training=False)

    def _build_data(self):
        x_ic = np.linspace(self.x_domain[0], self.x_domain[1], self.N_ic, dtype=np.float32)
        t_ic = np.zeros_like(x_ic)
        a_ic = (1.0 / np.cosh(x_ic)).astype(np.float32)
        b_ic = np.zeros_like(x_ic, dtype=np.float32)
        self.X_ic = tf.constant(np.stack([x_ic, t_ic], axis=1), dtype=tf.float32)
        self.U_ic = tf.constant(np.stack([a_ic, b_ic], axis=1), dtype=tf.float32)
        self.resample_pde()

    def resample_pde(self):
        n_center = int(self.N_pde * 0.85)
        n_wide = self.N_pde - n_center
        x_c = np.random.uniform(-6.0, 6.0, n_center).astype(np.float32)
        t_c = np.random.uniform(self.t_domain[0], self.t_domain[1], n_center).astype(np.float32)
        x_w = np.random.uniform(self.x_domain[0], self.x_domain[1], n_wide).astype(np.float32)
        t_w = np.random.uniform(self.t_domain[0], self.t_domain[1], n_wide).astype(np.float32)
        x = np.concatenate([x_c, x_w]).astype(np.float32)
        t = np.concatenate([t_c, t_w]).astype(np.float32)
        X = np.stack([x, t], axis=1).astype(np.float32)
        self.X_pde = tf.constant(X, dtype=tf.float32)

    @tf.function(reduce_retracing=True)
    def _pde_residual(self, X):
        x = X[:, 0:1]
        t = X[:, 1:2]
        with tf.GradientTape(persistent=True) as tape2:
            tape2.watch([x, t])
            with tf.GradientTape(persistent=True) as tape1:
                tape1.watch([x, t])
                a, b, _, _ = eval_u(self.model, tf.concat([x, t], axis=1), training=True)
            a_x = tape1.gradient(a, x)
            b_x = tape1.gradient(b, x)
            a_t = tape1.gradient(a, t)
            b_t = tape1.gradient(b, t)
        a_xx = tape2.gradient(a_x, x)
        b_xx = tape2.gradient(b_x, x)
        del tape1
        del tape2
        mag2 = a * a + b * b
        f_real = -b_t + 0.5 * a_xx + mag2 * a
        f_imag =  a_t + 0.5 * b_xx + mag2 * b
        return f_real, f_imag

    @tf.function(reduce_retracing=True)
    def _loss_ic(self):
        u_ic = self.model(self.X_ic, training=True)
        a, b, _, _ = eval_u(self.model, self.X_ic, training=True)
        u_ic_ab = tf.concat([a, b], axis=1)
        return tf.reduce_mean(tf.square(u_ic_ab - self.U_ic))

    @tf.function(reduce_retracing=True)
    def _loss_pinn(self, Xp, w_ic, w_pde):
        l_ic = self._loss_ic()
        if w_pde > 0.0:
            f_r, f_i = self._pde_residual(Xp)
            l_pde = tf.reduce_mean(tf.square(f_r) + tf.square(f_i))
        else:
            l_pde = tf.constant(0.0, dtype=tf.float32)
        total = w_ic * l_ic + w_pde * l_pde
        return total, l_ic, l_pde

    @tf.function(reduce_retracing=True)
    def train_step_ic(self, optimizer):
        with tf.GradientTape() as tape:
            loss = self._loss_ic()
        grads = tape.gradient(loss, self.model.trainable_variables)
        pairs = [(g, v) for g, v in zip(grads, self.model.trainable_variables) if g is not None]
        if len(pairs) == 0:
            return loss
        gs, vs = zip(*pairs)
        if self.grad_clip is not None:
            gs, _ = tf.clip_by_global_norm(gs, self.grad_clip)
        optimizer.apply_gradients(zip(gs, vs))
        return loss

    @tf.function(reduce_retracing=True)
    def train_step_pinn(self, optimizer, Xp, w_ic, w_pde):
        with tf.GradientTape() as tape:
            total, l_ic, l_pde = self._loss_pinn(Xp, w_ic, w_pde)
        grads = tape.gradient(total, self.model.trainable_variables)
        pairs = [(g, v) for g, v in zip(grads, self.model.trainable_variables) if g is not None]
        if len(pairs) == 0:
            return total, l_ic, l_pde
        gs, vs = zip(*pairs)
        if self.grad_clip is not None:
            gs, _ = tf.clip_by_global_norm(gs, self.grad_clip)
        optimizer.apply_gradients(zip(gs, vs))
        return total, l_ic, l_pde

    def train(self, epochs_total, optimizer):
        hist = {"total": [], "ic": [], "pde": [], "time": 0.0, "peak_rss_mb": 0.0}
        t0 = time.perf_counter()
        peak = measure_rss_mb()
        n = int(self.X_pde.shape[0])

        for ep in range(self.stage0_epochs):
            l_ic = self.train_step_ic(optimizer)
            hist["total"].append(float(l_ic.numpy()))
            hist["ic"].append(float(l_ic.numpy()))
            hist["pde"].append(0.0)
            if ep % 10 == 0:
                peak = max(peak, measure_rss_mb())

        for ep in range(self.stage1_epochs):
            if ep % 200 == 0:
                self.resample_pde()
                n = int(self.X_pde.shape[0])
            idx = tf.random.uniform([self.pde_batch], minval=0, maxval=n, dtype=tf.int32)
            Xp = tf.gather(self.X_pde, idx)
            w_ic = tf.constant(self.w1["ic"], tf.float32)
            w_pde = tf.constant(self.w1["pde"], tf.float32)
            total, l_ic, l_pde = self.train_step_pinn(optimizer, Xp, w_ic, w_pde)
            hist["total"].append(float(total.numpy()))
            hist["ic"].append(float(l_ic.numpy()))
            hist["pde"].append(float(l_pde.numpy()))
            if ep % 10 == 0:
                peak = max(peak, measure_rss_mb())

        epochs2 = max(0, epochs_total - self.stage0_epochs - self.stage1_epochs)
        for ep in range(epochs2):
            if ep % 200 == 0:
                self.resample_pde()
                n = int(self.X_pde.shape[0])
            idx = tf.random.uniform([self.pde_batch], minval=0, maxval=n, dtype=tf.int32)
            Xp = tf.gather(self.X_pde, idx)
            w_ic = tf.constant(self.w2["ic"], tf.float32)
            w_pde = tf.constant(self.w2["pde"], tf.float32)
            total, l_ic, l_pde = self.train_step_pinn(optimizer, Xp, w_ic, w_pde)
            hist["total"].append(float(total.numpy()))
            hist["ic"].append(float(l_ic.numpy()))
            hist["pde"].append(float(l_pde.numpy()))
            if ep % 10 == 0:
                peak = max(peak, measure_rss_mb())

        t1 = time.perf_counter()
        hist["time"] = t1 - t0
        hist["peak_rss_mb"] = peak
        return hist

def pinn_field_on_grid(model, x_grid, t_grid, batch=50000):
    X, T = np.meshgrid(x_grid, t_grid)
    inp = np.stack([X.ravel(), T.ravel()], axis=1).astype(np.float32)
    a_all = []
    b_all = []
    for i in range(0, inp.shape[0], batch):
        Xb = tf.constant(inp[i:i + batch], dtype=tf.float32)
        a, b, _, _ = eval_u(model, Xb, training=False)
        a_all.append(a.numpy())
        b_all.append(b.numpy())
    a = np.vstack(a_all).astype(np.float32).reshape(len(t_grid), len(x_grid))
    b = np.vstack(b_all).astype(np.float32).reshape(len(t_grid), len(x_grid))
    return X, T, a, b

def compute_pinn_derivatives(model, x_grid, t_value):
    x = tf.constant(x_grid.reshape(-1, 1), dtype=tf.float32)
    t = tf.constant(np.full_like(x_grid, t_value, dtype=np.float32).reshape(-1, 1))
    X = tf.concat([x, t], axis=1)
    with tf.GradientTape(persistent=True) as tape:
        tape.watch(x)
        a, b, _, _ = eval_u(model, X, training=False)
    a_x = tape.gradient(a, x)
    b_x = tape.gradient(b, x)
    del tape
    if a_x is None:
        a_x = tf.zeros_like(x)
    if b_x is None:
        b_x = tf.zeros_like(x)
    return a.numpy().ravel(), b.numpy().ravel(), a_x.numpy().ravel(), b_x.numpy().ravel()

def compute_pinn_conservation(model, x_grid, t_grid):
    N_list = []
    P_list = []
    E_list = []
    for tval in t_grid:
        a, b, a_x, b_x = compute_pinn_derivatives(model, x_grid, tval)
        intensity = a * a + b * b
        N = simpson(intensity, x_grid)
        P = simpson(a * b_x - b * a_x, x_grid)
        E = simpson(0.5 * (a_x * a_x + b_x * b_x) - 0.5 * (a * a + b * b) ** 2, x_grid)
        N_list.append(float(N))
        P_list.append(float(P))
        E_list.append(float(E))
    return np.array(N_list), np.array(P_list), np.array(E_list)

def time_and_memory_pinn_inference(model, x_test, t_test):
    t0 = time.perf_counter()
    pinn_field_on_grid(model, x_test, t_test)
    t1 = time.perf_counter()
    rss = measure_rss_mb()
    return t1 - t0, rss

def ssfm_solve_nls(x_grid, t_grid, dealias=False):
    Nx = len(x_grid)
    dx = float(x_grid[1] - x_grid[0])
    dt = float(t_grid[1] - t_grid[0])
    k = 2.0 * np.pi * np.fft.fftfreq(Nx, d=dx).astype(np.float64)
    phase_half = np.exp(1j * (k * k) * (dt / 4.0)).astype(np.complex128)
    if dealias:
        kmax = np.max(np.abs(k))
        mask = (np.abs(k) <= (2.0 / 3.0) * kmax).astype(np.float64)
    else:
        mask = np.ones_like(k, dtype=np.float64)
    u0 = (1.0 / np.cosh(x_grid)).astype(np.float64) + 0.0j
    u = u0.astype(np.complex128)
    U = np.zeros((len(t_grid), Nx), dtype=np.complex128)
    U[0, :] = u
    for n in range(len(t_grid) - 1):
        u_hat = np.fft.fft(u)
        u_hat *= phase_half
        u_hat *= mask
        u = np.fft.ifft(u_hat)
        u = u * np.exp(-1j * dt * (np.abs(u) ** 2))
        u_hat = np.fft.fft(u)
        u_hat *= phase_half
        u_hat *= mask
        u = np.fft.ifft(u_hat)
        U[n + 1, :] = u
    return U

def ssfm_conservation(U, x_grid):
    dx = float(x_grid[1] - x_grid[0])
    Nx = len(x_grid)
    k = 2.0 * np.pi * np.fft.fftfreq(Nx, d=dx).astype(np.float64)
    N_list = []
    P_list = []
    E_list = []
    for n in range(U.shape[0]):
        u = U[n, :]
        u_hat = np.fft.fft(u)
        ux = np.fft.ifft(1j * k * u_hat)
        intensity = (np.abs(u) ** 2).astype(np.float64)
        N = simpson(intensity, x_grid)
        P = simpson(np.imag(np.conj(u) * ux), x_grid)
        E = simpson(0.5 * (np.abs(ux) ** 2) - 0.5 * (np.abs(u) ** 4), x_grid)
        N_list.append(float(np.real(N)))
        P_list.append(float(np.real(P)))
        E_list.append(float(np.real(E)))
    return np.array(N_list), np.array(P_list), np.array(E_list)

def time_and_memory_ssfm(x_grid, t_grid, dealias=False):
    t0 = time.perf_counter()
    U = ssfm_solve_nls(x_grid, t_grid, dealias=dealias)
    t1 = time.perf_counter()
    rss = measure_rss_mb()
    return U, (t1 - t0), rss

x_domain = [-10.0, 10.0]
t_domain = [0.0, 5.0]
layers = [2, 128, 128, 128, 128, 2]
model = PINN(layers)

lr = tf.keras.optimizers.schedules.CosineDecayRestarts(initial_learning_rate=2e-3, first_decay_steps=3500, t_mul=1.2, m_mul=0.9, alpha=5e-3)
optimizer = tf.keras.optimizers.Adam(learning_rate=lr, beta_1=0.9, beta_2=0.999, epsilon=1e-7)

pinn = PhysicsInformedNN(model, x_domain, t_domain)
pinn_train_info = pinn.train(epochs_total=22000, optimizer=optimizer)

fig = plt.figure(figsize=natur_figsize("single", 0.8))
plt.plot(np.arange(len(pinn_train_info["total"])), pinn_train_info["total"], color=NATURE_COLORS["black"])
plt.yscale("log")
plt.xlabel(r"Epoch")
plt.ylabel(r"Total loss")
savefig_both(fig, "Figure1_TrainingLoss.png", "Figure1_TrainingLoss.pdf")
save_csv("Figure1_TrainingLoss.csv", {
    "epoch": list(range(len(pinn_train_info["total"]))),
    "total_loss": pinn_train_info["total"],
    "loss_ic": pinn_train_info["ic"],
    "loss_pde": pinn_train_info["pde"],
})

Nx_test = 401
Nt_test = 101
x_test = np.linspace(x_domain[0], x_domain[1], Nx_test, dtype=np.float32)
t_test = np.linspace(t_domain[0], t_domain[1], Nt_test, dtype=np.float32)

X, T, u_real_pred, u_imag_pred = pinn_field_on_grid(model, x_test, t_test)
amp_pred = amplitude(u_real_pred, u_imag_pred)
u_real_anal, u_imag_anal = analytic_field(x_test, t_test)
amp_anal = amplitude(u_real_anal, u_imag_anal)
err_amp = np.abs(amp_pred - amp_anal)

fig = plt.figure(figsize=natur_figsize("double", 0.4))
im = plt.pcolormesh(X, T, amp_pred, shading="auto", cmap="viridis", vmin=0, vmax=1)
plt.xlabel(r"$x$")
plt.ylabel(r"$t$")
cbar = plt.colorbar(im)
cbar.ax.set_ylabel(r"$|u|$")
savefig_both(fig, "Figure2_PINN_Predicted_Amplitude.png", "Figure2_PINN_Predicted_Amplitude.pdf")
save_csv("Figure2_PINN_Predicted_Amplitude.csv", {"x": X.flatten(), "t": T.flatten(), "amplitude_pred": amp_pred.flatten()})

fig = plt.figure(figsize=natur_figsize("double", 0.4))
im = plt.pcolormesh(X, T, amp_anal, shading="auto", cmap="viridis", vmin=0, vmax=1)
plt.xlabel(r"$x$")
plt.ylabel(r"$t$")
cbar = plt.colorbar(im)
cbar.ax.set_ylabel(r"$|u|$")
savefig_both(fig, "Figure3_Analytical_Amplitude.png", "Figure3_Analytical_Amplitude.pdf")
save_csv("Figure3_Analytical_Amplitude.csv", {"x": X.flatten(), "t": T.flatten(), "amplitude_anal": amp_anal.flatten()})

fig = plt.figure(figsize=natur_figsize("double", 0.4))
im = plt.pcolormesh(X, T, err_amp, shading="auto", cmap="inferno")
plt.xlabel(r"$x$")
plt.ylabel(r"$t$")
cbar = plt.colorbar(im)
cbar.ax.set_ylabel(r"Absolute error")
savefig_both(fig, "Figure4_Amplitude_Error.png", "Figure4_Amplitude_Error.pdf")
save_csv("Figure4_Amplitude_Error.csv", {"x": X.flatten(), "t": T.flatten(), "amplitude_error": err_amp.flatten()})

idx0 = 0
idxm = Nt_test // 2
idx1 = Nt_test - 1

fig = plt.figure(figsize=natur_figsize("single", 0.8))
plt.plot(x_test, amp_pred[idx0], "-", color=NATURE_COLORS["red"], label=r"PINN")
plt.plot(x_test, amp_anal[idx0], "--", color=NATURE_COLORS["blue"], label=r"Analytical")
plt.xlabel(r"$x$")
plt.ylabel(r"$|u|$")
plt.legend(frameon=False)
savefig_both(fig, "Figure5_Amplitude_t0.png", "Figure5_Amplitude_t0.pdf")
save_csv("Figure5_Amplitude_t0.csv", {"x": x_test, "amplitude_pinn": amp_pred[idx0], "amplitude_anal": amp_anal[idx0]})

fig = plt.figure(figsize=natur_figsize("single", 0.8))
plt.plot(x_test, amp_pred[idxm], "-", color=NATURE_COLORS["red"], label=r"PINN")
plt.plot(x_test, amp_anal[idxm], "--", color=NATURE_COLORS["blue"], label=r"Analytical")
plt.xlabel(r"$x$")
plt.ylabel(r"$|u|$")
plt.legend(frameon=False)
savefig_both(fig, "Figure6_Amplitude_tmid.png", "Figure6_Amplitude_tmid.pdf")
save_csv("Figure6_Amplitude_tmid.csv", {"x": x_test, "amplitude_pinn": amp_pred[idxm], "amplitude_anal": amp_anal[idxm]})

fig = plt.figure(figsize=natur_figsize("single", 0.8))
plt.plot(x_test, amp_pred[idx1], "-", color=NATURE_COLORS["red"], label=r"PINN")
plt.plot(x_test, amp_anal[idx1], "--", color=NATURE_COLORS["blue"], label=r"Analytical")
plt.xlabel(r"$x$")
plt.ylabel(r"$|u|$")
plt.legend(frameon=False)
savefig_both(fig, "Figure7_Amplitude_tend.png", "Figure7_Amplitude_tend.pdf")
save_csv("Figure7_Amplitude_tend.csv", {"x": x_test, "amplitude_pinn": amp_pred[idx1], "amplitude_anal": amp_anal[idx1]})

fig = plt.figure(figsize=natur_figsize("single", 0.8))
plt.plot(x_test, u_real_pred[idx1], "-", color=NATURE_COLORS["orange"], label=r"PINN")
plt.plot(x_test, u_real_anal[idx1], "--", color=NATURE_COLORS["blue"], label=r"Analytical")
plt.xlabel(r"$x$")
plt.ylabel(r"$\Re(u)$")
plt.legend(frameon=False)
savefig_both(fig, "Figure8_RealPart_tend.png", "Figure8_RealPart_tend.pdf")
save_csv("Figure8_RealPart_tend.csv", {"x": x_test, "real_pinn": u_real_pred[idx1], "real_anal": u_real_anal[idx1]})

fig = plt.figure(figsize=natur_figsize("single", 0.8))
plt.plot(x_test, u_imag_pred[idx1], "-", color=NATURE_COLORS["green"], label=r"PINN")
plt.plot(x_test, u_imag_anal[idx1], "--", color=NATURE_COLORS["blue"], label=r"Analytical")
plt.xlabel(r"$x$")
plt.ylabel(r"$\Im(u)$")
plt.legend(frameon=False)
savefig_both(fig, "Figure9_ImagPart_tend.png", "Figure9_ImagPart_tend.pdf")
save_csv("Figure9_ImagPart_tend.csv", {"x": x_test, "imag_pinn": u_imag_pred[idx1], "imag_anal": u_imag_anal[idx1]})

u_pred_complex = u_real_pred + 1j * u_imag_pred
phase_pred = np.angle(u_pred_complex + 1e-14)
phase_anal_grid = 0.5 * np.tile(t_test.reshape(-1, 1), (1, len(x_test)))
mask = amp_anal > 1e-3
phase_rms_t = np.zeros(len(t_test), dtype=np.float64)
for i in range(len(t_test)):
    ph_p = np.unwrap(phase_pred[i, :])
    ph_a = phase_anal_grid[i, :]
    m = mask[i, :]
    if np.sum(m) > 0:
        d = ph_p[m] - ph_a[m]
        phase_rms_t[i] = np.sqrt(np.mean(d ** 2))
    else:
        phase_rms_t[i] = 0.0

fig = plt.figure(figsize=natur_figsize("single", 0.8))
plt.plot(t_test, phase_rms_t * 180.0 / np.pi, "-", color=NATURE_COLORS["black"])
plt.xlabel(r"$t$")
plt.ylabel(r"Phase RMS (deg)")
savefig_both(fig, "Figure15_Phase_RMS_vs_Time.png", "Figure15_Phase_RMS_vs_Time.pdf")
save_csv("Figure15_Phase_RMS_vs_Time.csv", {"t": t_test, "phase_rms_rad": phase_rms_t, "phase_rms_deg": phase_rms_t * 180.0 / np.pi})

N_pinn, P_pinn, E_pinn = compute_pinn_conservation(model, x_test, t_test)
save_csv("PINN_Conservation.csv", {"t": t_test, "N_pinn": N_pinn, "P_pinn": P_pinn, "E_pinn": E_pinn})

pinn_infer_time, pinn_infer_mem = time_and_memory_pinn_inference(model, x_test, t_test)
pinn_train_time = pinn_train_info["time"]
pinn_peak_rss = max(pinn_train_info["peak_rss_mb"], pinn_infer_mem)

save_csv("Metrics.csv", {
    "metric": [
        "Amplitude_L2_Relative_Error_Global",
        "PINN_Training_Time_s",
        "PINN_Inference_Time_s",
        "PINN_Peak_RSS_MB",
    ],
    "value": [
        l2_relative_error(amp_pred, amp_anal),
        float(pinn_train_time),
        float(pinn_infer_time),
        float(pinn_peak_rss),
    ],
})

U_ssfm_nodealias, ssfm_time_nodealias, ssfm_mem_nodealias = time_and_memory_ssfm(x_test.astype(np.float64), t_test.astype(np.float64), dealias=False)
U_ssfm_dealias, ssfm_time_dealias, ssfm_mem_dealias = time_and_memory_ssfm(x_test.astype(np.float64), t_test.astype(np.float64), dealias=True)

u_real_ssfm = np.real(U_ssfm_dealias).astype(np.float32)
u_imag_ssfm = np.imag(U_ssfm_dealias).astype(np.float32)
amp_ssfm = amplitude(u_real_ssfm, u_imag_ssfm)
err_amp_ssfm = np.abs(amp_ssfm - amp_anal)

N_ssfm, P_ssfm, E_ssfm = ssfm_conservation(U_ssfm_dealias, x_test.astype(np.float64))
save_csv("SSFM_Conservation.csv", {"t": t_test, "N_ssfm": N_ssfm, "P_ssfm": P_ssfm, "E_ssfm": E_ssfm})

N_ssfm_nd, P_ssfm_nd, E_ssfm_nd = ssfm_conservation(U_ssfm_nodealias, x_test.astype(np.float64))
save_csv("SSFM_Conservation_NoDealias.csv", {"t": t_test, "N_ssfm": N_ssfm_nd, "P_ssfm": P_ssfm_nd, "E_ssfm": E_ssfm_nd})

fig = plt.figure(figsize=natur_figsize("single", 0.8))
plt.plot(t_test, N_pinn, "-", color=NATURE_COLORS["red"], label=r"PINN")
plt.plot(t_test, N_ssfm, "-", color=NATURE_COLORS["blue"], label=r"SSFM")
plt.plot(t_test, np.full_like(t_test, 2.0), "--", color=NATURE_COLORS["black"], label=r"Theoretical")
plt.xlabel(r"$t$")
plt.ylabel(r"$N(t)$")
plt.legend(frameon=False)
savefig_both(fig, "Figure4_1a_N_vs_t.png", "Figure4_1a_N_vs_t.pdf")
save_csv("Figure4_1a_N_vs_t.csv", {"t": t_test, "N_pinn": N_pinn, "N_ssfm": N_ssfm, "N_theory": np.full_like(t_test, 2.0)})

fig = plt.figure(figsize=natur_figsize("single", 0.8))
plt.plot(t_test, P_pinn, "-", color=NATURE_COLORS["red"], label=r"PINN")
plt.plot(t_test, P_ssfm, "-", color=NATURE_COLORS["blue"], label=r"SSFM")
plt.plot(t_test, np.full_like(t_test, 0.0), "--", color=NATURE_COLORS["black"], label=r"Theoretical")
plt.xlabel(r"$t$")
plt.ylabel(r"$P(t)$")
plt.legend(frameon=False)
savefig_both(fig, "Figure4_1b_P_vs_t.png", "Figure4_1b_P_vs_t.pdf")
save_csv("Figure4_1b_P_vs_t.csv", {"t": t_test, "P_pinn": P_pinn, "P_ssfm": P_ssfm, "P_theory": np.full_like(t_test, 0.0)})

fig = plt.figure(figsize=natur_figsize("single", 0.8))
plt.plot(t_test, E_pinn, "-", color=NATURE_COLORS["red"], label=r"PINN")
plt.plot(t_test, E_ssfm, "-", color=NATURE_COLORS["blue"], label=r"SSFM")
plt.plot(t_test, np.full_like(t_test, -1.0 / 3.0), "--", color=NATURE_COLORS["black"], label=r"Theoretical")
plt.xlabel(r"$t$")
plt.ylabel(r"$E(t)$")
plt.legend(frameon=False)
savefig_both(fig, "Figure4_1c_E_vs_t.png", "Figure4_1c_E_vs_t.pdf")
save_csv("Figure4_1c_E_vs_t.csv", {"t": t_test, "E_pinn": E_pinn, "E_ssfm": E_ssfm, "E_theory": np.full_like(t_test, -1.0 / 3.0)})

err_l2_pinn_vs_t = []
err_l2_ssfm_vs_t = []
for i in range(len(t_test)):
    err_l2_pinn_vs_t.append(l2_relative_error(amp_pred[i, :], amp_anal[i, :]))
    err_l2_ssfm_vs_t.append(l2_relative_error(amp_ssfm[i, :], amp_anal[i, :]))
err_l2_pinn_vs_t = np.array(err_l2_pinn_vs_t, dtype=np.float64)
err_l2_ssfm_vs_t = np.array(err_l2_ssfm_vs_t, dtype=np.float64)

fig = plt.figure(figsize=natur_figsize("single", 0.8))
plt.plot(t_test, err_l2_pinn_vs_t, "-", color=NATURE_COLORS["red"], label=r"PINN")
plt.plot(t_test, err_l2_ssfm_vs_t, "-", color=NATURE_COLORS["blue"], label=r"SSFM")
plt.yscale("log")
plt.xlabel(r"$t$")
plt.ylabel(r"Global relative $L^2$ error")
plt.legend(frameon=False)
savefig_both(fig, "Figure4_3_GlobalRelL2Error_vs_t.png", "Figure4_3_GlobalRelL2Error_vs_t.pdf")
save_csv("Figure4_3_GlobalRelL2Error_vs_t.csv", {"t": t_test, "err_pinn": err_l2_pinn_vs_t, "err_ssfm": err_l2_ssfm_vs_t})

fig = plt.figure(figsize=natur_figsize("single", 0.8))
plt.plot(x_test, np.abs(amp_pred[idx1, :] - amp_anal[idx1, :]), "-", color=NATURE_COLORS["red"], label=r"PINN")
plt.plot(x_test, np.abs(amp_ssfm[idx1, :] - amp_anal[idx1, :]), "--", color=NATURE_COLORS["blue"], label=r"SSFM")
plt.xlabel(r"$x$")
plt.ylabel(r"$\left||u_{\mathrm{pred}}|-|u_{\mathrm{anal}}|\right|$")
plt.legend(frameon=False)
savefig_both(fig, "Figure4_4_FinalTime_AbsAmpError_x.png", "Figure4_4_FinalTime_AbsAmpError_x.pdf")
save_csv("Figure4_4_FinalTime_AbsAmpError_x.csv", {"x": x_test, "abs_err_pinn": np.abs(amp_pred[idx1, :] - amp_anal[idx1, :]), "abs_err_ssfm": np.abs(amp_ssfm[idx1, :] - amp_anal[idx1, :])})

fig = plt.figure(figsize=natur_figsize("single", 0.8))
plt.plot(t_test, E_ssfm_nd, "--", color=NATURE_COLORS["blue"], label=r"SSFM no dealias")
plt.plot(t_test, E_ssfm, "-", color=NATURE_COLORS["red"], label=r"SSFM dealias")
plt.xlabel(r"$t$")
plt.ylabel(r"$E(t)$")
plt.legend(frameon=False)
savefig_both(fig, "Figure_SSFM_Dealias_E.png", "Figure_SSFM_Dealias_E.pdf")
save_csv("Figure_SSFM_Dealias_E.csv", {"t": t_test, "E_nodealias": E_ssfm_nd, "E_dealias": E_ssfm})

ssfm_peak_rss = max(ssfm_mem_nodealias, ssfm_mem_dealias)
save_csv("SSFM_Metrics.csv", {
    "metric": [
        "SSFM_Run_Time_s_NoDealias",
        "SSFM_Run_Time_s_Dealias",
        "SSFM_Peak_RSS_MB",
        "SSFM_Amplitude_L2_Relative_Error_Global",
    ],
    "value": [
        float(ssfm_time_nodealias),
        float(ssfm_time_dealias),
        float(ssfm_peak_rss),
        l2_relative_error(amp_ssfm, amp_anal),
    ],
})

print(json.dumps({
    "files": [
        "Figure1_TrainingLoss.png","Figure2_PINN_Predicted_Amplitude.png","Figure3_Analytical_Amplitude.png",
        "Figure4_Amplitude_Error.png","Figure5_Amplitude_t0.png","Figure6_Amplitude_tmid.png","Figure7_Amplitude_tend.png",
        "Figure8_RealPart_tend.png","Figure9_ImagPart_tend.png","Figure15_Phase_RMS_vs_Time.png",
        "Figure4_1a_N_vs_t.png","Figure4_1b_P_vs_t.png","Figure4_1c_E_vs_t.png",
        "Figure4_3_GlobalRelL2Error_vs_t.png","Figure4_4_FinalTime_AbsAmpError_x.png","Figure_SSFM_Dealias_E.png",
        "Figure1_TrainingLoss.pdf","Figure2_PINN_Predicted_Amplitude.pdf","Figure3_Analytical_Amplitude.pdf",
        "Figure4_Amplitude_Error.pdf","Figure5_Amplitude_t0.pdf","Figure6_Amplitude_tmid.pdf","Figure7_Amplitude_tend.pdf",
        "Figure8_RealPart_tend.pdf","Figure9_ImagPart_tend.pdf","Figure15_Phase_RMS_vs_Time.pdf",
        "Figure4_1a_N_vs_t.pdf","Figure4_1b_P_vs_t.pdf","Figure4_1c_E_vs_t.pdf",
        "Figure4_3_GlobalRelL2Error_vs_t.pdf","Figure4_4_FinalTime_AbsAmpError_x.pdf","Figure_SSFM_Dealias_E.pdf",
        "Figure1_TrainingLoss.csv","Figure2_PINN_Predicted_Amplitude.csv","Figure3_Analytical_Amplitude.csv",
        "Figure4_Amplitude_Error.csv","Figure5_Amplitude_t0.csv","Figure6_Amplitude_tmid.csv","Figure7_Amplitude_tend.csv",
        "Figure8_RealPart_tend.csv","Figure9_ImagPart_tend.csv","Figure15_Phase_RMS_vs_Time.csv",
        "PINN_Conservation.csv","Metrics.csv",
        "SSFM_Conservation.csv","SSFM_Conservation_NoDealias.csv",
        "Figure4_1a_N_vs_t.csv","Figure4_1b_P_vs_t.csv","Figure4_1c_E_vs_t.csv",
        "Figure4_3_GlobalRelL2Error_vs_t.csv","Figure4_4_FinalTime_AbsAmpError_x.csv","Figure_SSFM_Dealias_E.csv",
        "SSFM_Metrics.csv"
    ]
}))