
import os
import csv
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from scipy import signal as dsp
import pywt


# #############################################################################
# #############################################################################
# ##                                                                         ##
# ##                          PART A  -  DSP CODE                            ##
# ##                                                                         ##



# ============================================================================
#  [DSP-CONST] Project constants
# ============================================================================
FS              = 8000          # Sampling frequency in Hz
DURATION        = 0.5           # Duration of each generated signal (seconds)
N_SAMPLES       = int(FS * DURATION)
t               = np.linspace(0, DURATION, N_SAMPLES, endpoint=False)
SIGNALS_DIR     = "signals"

# Hardware parameters from Task 1 (used in SPL calculation)
MIC_SENSITIVITY = 7.94e-3       # 7.94 mV/Pa (electret mic, -42 dBV/Pa)
GAIN            = 101           # Op-amp gain = 1 + Rf/R1 = 1 + 100k/1k
P_REF           = 20e-6         # 20 microPa = human hearing threshold


# ============================================================================
#  [DSP-SIGGEN] Generate the 10 audio test signals
# ============================================================================
def generate_and_save_signals():
    os.makedirs(SIGNALS_DIR, exist_ok=True)
    np.random.seed(42)

    signal_defs = [
        ("01_pure_1kHz_tone",
         0.80 * np.sin(2 * np.pi * 1000 * t)),
        ("02_pure_500Hz_tone",
         0.60 * np.sin(2 * np.pi * 500 * t)),
        ("03_white_noise_ambient",
         0.30 * np.random.randn(N_SAMPLES)),
        ("04_mixed_200Hz_2kHz_noise",
         0.50 * np.sin(2 * np.pi * 200 * t) +
         0.30 * np.sin(2 * np.pi * 2000 * t) +
         0.10 * np.random.randn(N_SAMPLES)),
        ("05_speech_like_harmonics",
         _normalize(sum((0.5 / k) * np.sin(2 * np.pi * 250 * k * t)
                        for k in range(1, 8))) * 0.70),
        ("06_low_freq_hum_100Hz",
         0.70 * np.sin(2 * np.pi * 100 * t)),
        ("07_high_freq_3kHz_noise",
         0.60 * np.sin(2 * np.pi * 3000 * t) +
         0.20 * np.random.randn(N_SAMPLES)),
        ("08_chirp_100Hz_to_4kHz",
         0.80 * dsp.chirp(t, f0=100, f1=4000, t1=DURATION, method="linear")),
        ("09_click_pulse_train", _pulse_train()),
        ("10_quiet_room_with_burst", _burst_signal()),
    ]

    for name, data in signal_defs:
        path = os.path.join(SIGNALS_DIR, f"{name}.csv")
        if not os.path.exists(path):
            with open(path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["time_s", "amplitude"])
                for ti, ai in zip(t, data):
                    writer.writerow([f"{ti:.6f}", f"{ai:.6f}"])


def _normalize(x):
    m = np.max(np.abs(x))
    return x / m if m > 0 else x


def _pulse_train():
    sig = np.zeros(N_SAMPLES)
    for i in range(0, N_SAMPLES, FS // 10):
        sig[i: i + 20] = 0.90
    return sig


def _burst_signal():
    sig = 0.05 * np.random.randn(N_SAMPLES)
    start = N_SAMPLES // 3
    burst_len = N_SAMPLES // 10
    sig[start: start + burst_len] += (
        0.90 * np.sin(2 * np.pi * 800 * t[:burst_len])
    )
    return sig


# ============================================================================
#  [DSP-LOAD] Read all CSV files from disk
# ============================================================================
def load_signals_from_disk() -> dict:
    signals = {}
    if not os.path.isdir(SIGNALS_DIR):
        return signals

    for fname in sorted(os.listdir(SIGNALS_DIR)):
        if not fname.lower().endswith(".csv"):
            continue
        path = os.path.join(SIGNALS_DIR, fname)
        rows = []
        try:
            with open(path, newline="") as f:
                reader = csv.reader(f)
                for row in reader:
                    try:
                        rows.append(float(row[-1]))
                    except (ValueError, IndexError):
                        continue
            if len(rows) >= 10:
                name = os.path.splitext(fname)[0]
                signals[name] = np.array(rows, dtype=float)
        except Exception:
            continue
    return signals


# ============================================================================
#  [DSP-FIR] FIR low-pass filter design (Hamming window method)
# ============================================================================
def design_fir(order: int, cutoff_hz: float) -> np.ndarray:
    """
    Returns FIR coefficients b for a low-pass filter.
    wn = cutoff / (Fs/2), then scipy.signal.firwin builds the filter.
    """
    order = max(2, int(order))
    wn    = np.clip(cutoff_hz / (FS / 2.0), 0.001, 0.999)
    return dsp.firwin(order + 1, wn, window="hamming")


# ============================================================================
#  [DSP-SPL] Convert filtered signal to SPL in dB
# ============================================================================
def compute_spl(filtered_sig: np.ndarray) -> float:
    """
    V_rms  = RMS(signal) * 5V   (Arduino ADC range)
    p_rms  = V_rms / (Sm * Gain)   (undo the hardware chain)
    SPL    = 20 * log10(p_rms / 20e-6)
    """
    v_rms = np.sqrt(np.mean(filtered_sig ** 2)) * 5.0
    p_rms = v_rms / (MIC_SENSITIVITY * GAIN)
    if p_rms <= 0:
        return 0.0
    return 20.0 * np.log10(p_rms / P_REF)


# ============================================================================
#  [DSP-RENDER] Core DSP function - filters the signal and draws all 5 charts
#  Called every time a signal is selected, a slider moves, or coefficients
#  are applied manually.
# ============================================================================
def dsp_render(app):
    """
    Steps:
      1. [DSP-FILTER] Apply FIR filter via convolution
      2. [DSP-SPL]    Compute SPL in dB
      3. Draw Chart 1 - input
      4. Draw Chart 2 - pole-zero plot
      5. Draw Chart 3 - filtered output
      6. Draw Chart 4 - STFT spectrogram
      7. Draw Chart 5 - Wavelet transform (BONUS)
    """

    # Update read-only coefficient info box (UI side-effect only)
    n_taps    = len(app.b_coeffs)
    preview   = app.b_coeffs[:8]
    coeff_str = (f"N taps = {n_taps}\n"
                 "b = [" +
                 ", ".join(f"{v:.5f}" for v in preview) +
                 (f",\n     ... ({n_taps} total)]" if n_taps > 8 else "]"))
    app.coeff_box.config(state="normal")
    app.coeff_box.delete("1.0", tk.END)
    app.coeff_box.insert(tk.END, coeff_str)
    app.coeff_box.config(state="disabled")

    # ========================================================================
    # [DSP-FILTER] Apply the FIR filter (convolution)
    # y[n] = b[0]*x[n] + b[1]*x[n-1] + ... + b[N]*x[n-N]
    # ========================================================================
    app.filtered_sig = dsp.lfilter(app.b_coeffs, [1.0], app.current_sig)

    # ========================================================================
    # [DSP-SPL] Compute SPL in dB and update display
    # ========================================================================
    spl = compute_spl(app.filtered_sig)
    app.spl_lbl.config(text=f"{spl:.1f} dB")
    app.spl_bar["value"] = max(0, min(140, spl))

    show = min(2000, len(app.current_sig))
    t_ax = np.arange(show) / FS

    # ========================================================================
    # [DSP-CHART1] Chart 1 - Input signal (time domain)
    # ========================================================================
    app._style_ax(app.ax1, "Chart 1 - Input Signal (Time Domain)",
                  "Time (s)", "Amplitude")
    app.ax1.plot(t_ax, app.current_sig[:show],
                 color=C["blue"], linewidth=0.9, label="Input")
    app.ax1.set_xlim(0, t_ax[-1])
    app.ax1.legend(fontsize=7, facecolor=C["surface"],
                   labelcolor=C["text"], framealpha=0.8, loc="upper right")

    # ========================================================================
    # [DSP-CHART2] Chart 2 - Pole-Zero plot on the Z-plane
    # FIR filter: H(z) = (b0*z^N + ... + bN) / z^N
    # Zeros = roots of B(z), Poles = N poles all at z = 0
    # ========================================================================
    app._style_ax(app.ax2, "Chart 2 - Pole-Zero Plot (Z-Plane)",
                  "Real Part", "Imaginary Part")
    zeros, poles, _ = dsp.tf2zpk(app.b_coeffs, [1.0])

    theta = np.linspace(0, 2 * np.pi, 400)
    app.ax2.plot(np.cos(theta), np.sin(theta),
                 color=C["muted"], linewidth=1, linestyle="--", alpha=0.6)
    app.ax2.axhline(0, color=C["overlay"], linewidth=0.6)
    app.ax2.axvline(0, color=C["overlay"], linewidth=0.6)
    app.ax2.scatter(zeros.real, zeros.imag,
                    marker="o", s=60, color=C["green"],
                    edgecolors=C["bg"], linewidths=0.8, zorder=5,
                    label=f"Zeros x{len(zeros)}")
    app.ax2.scatter(poles.real, poles.imag,
                    marker="x", s=80, color=C["red"],
                    linewidths=2, zorder=5,
                    label=f"Poles x{len(poles)}")
    app.ax2.set_xlim(-1.6, 1.6)
    app.ax2.set_ylim(-1.6, 1.6)
    app.ax2.set_aspect("equal")
    app.ax2.legend(fontsize=7, facecolor=C["surface"],
                   labelcolor=C["text"], framealpha=0.8, loc="upper right")

    # ========================================================================
    # [DSP-CHART3] Chart 3 - Filtered output (time domain)
    # ========================================================================
    app._style_ax(app.ax3,
                  "Chart 3 - Filtered Output (Time Domain, after Convolution)",
                  "Time (s)", "Amplitude")
    app.ax3.plot(t_ax, app.filtered_sig[:show],
                 color=C["green"], linewidth=0.9, label="Filtered")
    app.ax3.set_xlim(0, t_ax[-1])
    app.ax3.legend(fontsize=7, facecolor=C["surface"],
                   labelcolor=C["text"], framealpha=0.8, loc="upper right")

    # ========================================================================
    # [DSP-CHART4] Chart 4 - STFT Spectrogram (time-frequency)
    # nperseg = 256, noverlap = 128 (50% overlap)
    # Frequency resolution = Fs/nperseg = 31.25 Hz
    # ========================================================================
    app._style_ax(app.ax4,
                  "Chart 4 - Time-Frequency Analysis (STFT Spectrogram)",
                  "Time (s)", "Frequency (Hz)")
    f_stft, t_stft, Zxx = dsp.stft(app.filtered_sig, fs=FS,
                                     nperseg=256, noverlap=128)
    magnitude_db = 20 * np.log10(np.abs(Zxx) + 1e-10)
    app.ax4.pcolormesh(t_stft, f_stft, magnitude_db,
                       shading="gouraud", cmap="inferno",
                       vmin=magnitude_db.max() - 60,
                       vmax=magnitude_db.max())
    app.ax4.set_ylim(0, FS / 2)
    app.ax4.set_xlim(t_stft[0], t_stft[-1])

    # ========================================================================
    # [DSP-CHART5] Chart 5 - Continuous Wavelet Transform (BONUS)
    # Uses Morlet wavelet ('cmor1.5-1.0') for audio analysis.
    # CWT gives better time resolution at high frequencies and better
    # frequency resolution at low frequencies compared to STFT.
    # ========================================================================
    app._style_ax(app.ax5,
                  "Chart 5 - Wavelet Transform (CWT, Morlet) [BONUS]",
                  "Time (s)", "Frequency (Hz)")

    # Down-sample to keep CWT computation fast
    step   = max(1, len(app.filtered_sig) // 1000)
    sig_ds = app.filtered_sig[::step]
    fs_ds  = FS / step

    # Frequencies of interest: 50 Hz up to Nyquist of the down-sampled rate
    freqs  = np.linspace(50, fs_ds / 2, 64)
    scales = pywt.central_frequency('cmor1.5-1.0') * fs_ds / freqs

    coeffs, _    = pywt.cwt(sig_ds, scales, 'cmor1.5-1.0',
                             sampling_period=1 / fs_ds)
    magnitude    = np.abs(coeffs)
    magnitude_db = 20 * np.log10(magnitude + 1e-10)

    t_cwt = np.arange(len(sig_ds)) / fs_ds
    app.ax5.pcolormesh(t_cwt, freqs, magnitude_db,
                       shading='gouraud', cmap='viridis',
                       vmin=magnitude_db.max() - 50,
                       vmax=magnitude_db.max())
    app.ax5.set_ylim(50, fs_ds / 2)

    app.canvas.draw()


# #############################################################################
# #############################################################################
# ##                                                                         ##
# ##                          PART B  -  UI CODE                             ##
# ##                                                                         ##
# ##  Window, buttons, sliders, layout, event handlers.                      ##


# [UI] Color palette (Catppuccin Mocha)
C = dict(
    bg="#1e1e2e", surface="#313244", overlay="#45475a",
    muted="#6c7086", text="#cdd6f4",
    blue="#89b4fa", green="#a6e3a1", red="#f38ba8",
    yellow="#f9e2af", mauve="#cba6f7",
)


# ============================================================================
#  [UI] Main application class - all GUI layout and event handling
# ============================================================================
class SoundLevelMeterApp:

    def __init__(self, root, preloaded_signals):
        self.root = root
        self.root.title("DSP Project - Sound Level Meter | Fs = 8 kHz")
        self.root.configure(bg=C["bg"])

        self.all_signals  = preloaded_signals
        self.signal_names = list(preloaded_signals.keys())
        self.current_sig  = preloaded_signals[self.signal_names[0]]
        self.filtered_sig = None
        self.b_coeffs     = None

        self._build_ui()
        self.update_all()

    # [UI] Build the entire window layout
    def _build_ui(self):
        ctrl = tk.Frame(self.root, bg=C["bg"], width=290)
        ctrl.pack(side=tk.LEFT, fill=tk.Y, padx=(10, 0), pady=10)
        ctrl.pack_propagate(False)

        tk.Label(ctrl, text="Sound Level Meter",
                 bg=C["bg"], fg=C["text"],
                 font=("Helvetica", 13, "bold")).pack(pady=(10, 2))
        tk.Label(ctrl, text="DSP Project | Fs = 8 kHz",
                 bg=C["bg"], fg=C["muted"],
                 font=("Helvetica", 8)).pack(pady=(0, 8))
        ttk.Separator(ctrl).pack(fill=tk.X, padx=10)

        self._section(ctrl, "INPUT SIGNAL")
        self.signal_var = tk.StringVar(value=self.signal_names[0])
        self.signal_cb  = ttk.Combobox(ctrl, textvariable=self.signal_var,
                                       values=self.signal_names,
                                       state="readonly", width=32)
        self.signal_cb.pack(padx=12, pady=(2, 2), fill=tk.X)
        self.signal_cb.bind("<<ComboboxSelected>>", self.on_signal_change)
        tk.Button(ctrl, text="Load CSV File...",
                  bg=C["surface"], fg=C["text"], relief="flat",
                  activebackground=C["overlay"], cursor="hand2",
                  command=self.load_csv).pack(padx=12, pady=2, fill=tk.X)
        ttk.Separator(ctrl).pack(fill=tk.X, padx=10, pady=6)

        self._section(ctrl, "FIR FILTER (Hamming Window)")
        tk.Label(ctrl, text="Type: FIR Low-Pass | a = [1.0]",
                 bg=C["bg"], fg=C["green"],
                 font=("Helvetica", 8)).pack(anchor="w", padx=12)
        self.order_var, self.order_lbl = self._slider(
            ctrl, "Filter Order (N)", 2, 128, 32, lambda v: str(int(v)))
        self.cutoff_var, self.cutoff_lbl = self._slider(
            ctrl, "Cutoff Frequency (Hz)", 200, 4000, 3386,
            lambda v: f"{int(v)} Hz")
        ttk.Separator(ctrl).pack(fill=tk.X, padx=10, pady=6)

        self._section(ctrl, "Coefficients b[n] (first 8 shown)")
        self.coeff_box = tk.Text(ctrl, height=3, bg=C["surface"], fg=C["green"],
                                 font=("Courier", 8), relief="flat",
                                 state="disabled", wrap="word")
        self.coeff_box.pack(padx=12, pady=2, fill=tk.X)

        ttk.Separator(ctrl).pack(fill=tk.X, padx=10, pady=4)
        self._section(ctrl, "Edit b[n] Manually")
        tk.Label(ctrl, text="Comma-separated | Enter or Apply",
                 bg=C["bg"], fg=C["muted"],
                 font=("Helvetica", 7)).pack(anchor="w", padx=12)
        self.coeff_edit = tk.Text(ctrl, height=3, bg=C["surface"], fg=C["yellow"],
                                  font=("Courier", 8), relief="flat",
                                  insertbackground=C["text"], wrap="word")
        self.coeff_edit.pack(padx=12, pady=(2, 2), fill=tk.X)
        self.coeff_edit.bind("<Return>", self._on_coeff_enter)
        tk.Button(ctrl, text="Apply Coefficients",
                  bg=C["mauve"], fg=C["bg"], relief="flat",
                  font=("Helvetica", 9, "bold"), cursor="hand2",
                  activebackground=C["blue"],
                  command=self.apply_manual_coeffs).pack(padx=12, pady=(2, 4),
                                                         fill=tk.X)
        ttk.Separator(ctrl).pack(fill=tk.X, padx=10, pady=4)

        self._section(ctrl, "MEASURED SPL")
        self.spl_lbl = tk.Label(ctrl, text="-- dB",
                                bg=C["bg"], fg=C["yellow"],
                                font=("Helvetica", 22, "bold"))
        self.spl_lbl.pack(pady=2)
        self.spl_bar = ttk.Progressbar(ctrl, orient="horizontal",
                                       length=240, mode="determinate",
                                       maximum=140)
        self.spl_bar.pack(padx=12, pady=(0, 4))

        tk.Button(ctrl, text="Apply Filter & Refresh",
                  bg=C["blue"], fg=C["bg"], relief="flat",
                  font=("Helvetica", 10, "bold"), cursor="hand2",
                  activebackground=C["mauve"],
                  command=self.update_all).pack(padx=12, pady=6, fill=tk.X)

        # 5 stacked subplots
        chart_frame = tk.Frame(self.root, bg=C["bg"])
        chart_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True,
                         padx=10, pady=10)
        self.fig = Figure(figsize=(10, 13), facecolor=C["bg"])
        self.fig.subplots_adjust(hspace=0.75, left=0.08, right=0.97,
                                 top=0.96, bottom=0.04)
        self.ax1 = self.fig.add_subplot(5, 1, 1)
        self.ax2 = self.fig.add_subplot(5, 1, 2)
        self.ax3 = self.fig.add_subplot(5, 1, 3)
        self.ax4 = self.fig.add_subplot(5, 1, 4)
        self.ax5 = self.fig.add_subplot(5, 1, 5)
        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # [UI] Section header helper
    def _section(self, parent, text):
        tk.Label(parent, text=text, bg=C["bg"], fg=C["blue"],
                 font=("Helvetica", 9, "bold")).pack(anchor="w", padx=12,
                                                      pady=(4, 2))

    # [UI] Labelled slider helper
    def _slider(self, parent, label, from_, to, init, fmt):
        tk.Label(parent, text=label, bg=C["bg"], fg=C["text"],
                 font=("Helvetica", 8)).pack(anchor="w", padx=12)
        row = tk.Frame(parent, bg=C["bg"])
        row.pack(fill=tk.X, padx=12, pady=(2, 0))
        var = tk.DoubleVar(value=init)
        lbl = tk.Label(row, text=fmt(init), bg=C["bg"], fg=C["red"],
                       font=("Helvetica", 9, "bold"), width=8)
        ttk.Scale(row, from_=from_, to=to, variable=var,
                  orient=tk.HORIZONTAL,
                  command=lambda v, l=lbl, f=fmt: (
                      l.config(text=f(float(v))), self.update_all()
                  )).pack(side=tk.LEFT, fill=tk.X, expand=True)
        lbl.pack(side=tk.RIGHT)
        return var, lbl

    # [UI] Style each chart axis
    def _style_ax(self, ax, title, xlabel="", ylabel=""):
        ax.cla()
        ax.set_facecolor("#181825")
        ax.set_title(title, color=C["text"], fontsize=9,
                     fontweight="bold", pad=5)
        ax.set_xlabel(xlabel, color=C["muted"], fontsize=7.5)
        ax.set_ylabel(ylabel, color=C["muted"], fontsize=7.5)
        ax.tick_params(colors=C["muted"], labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor(C["surface"])
        ax.grid(True, color=C["overlay"], linewidth=0.4, alpha=0.5)

    # [UI] Sync coefficient editor with current b values
    def _sync_coeff_editor(self):
        coeff_str = ", ".join(f"{v:.6f}" for v in self.b_coeffs)
        self.coeff_edit.delete("1.0", tk.END)
        self.coeff_edit.insert(tk.END, coeff_str)

    # [UI] Slider event - designs new filter then renders
    def update_all(self, *_):
        order  = max(2, int(self.order_var.get()))
        cutoff = float(self.cutoff_var.get())
        self.b_coeffs = design_fir(order, cutoff)
        self._sync_coeff_editor()
        dsp_render(self)

    def _on_coeff_enter(self, _event):
        self.apply_manual_coeffs()
        return "break"

    # [UI] Apply user-typed b coefficients
    def apply_manual_coeffs(self, *_):
        raw = self.coeff_edit.get("1.0", tk.END).strip()
        try:
            vals = [float(v.strip())
                    for v in raw.replace("\n", ",").split(",")
                    if v.strip()]
        except ValueError as exc:
            messagebox.showerror("Invalid Coefficients", str(exc))
            return
        if len(vals) < 3:
            messagebox.showerror("Invalid Coefficients",
                                 "Need at least 3 coefficients.")
            return
        self.b_coeffs = np.array(vals, dtype=float)
        dsp_render(self)

    # [UI] Dropdown changed
    def on_signal_change(self, _event=None):
        name = self.signal_var.get()
        if name in self.all_signals:
            self.current_sig = self.all_signals[name]
            dsp_render(self)

    # [UI] Load custom CSV from disk
    def load_csv(self):
        path = filedialog.askopenfilename(
            title="Select a CSV signal file",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            rows = []
            with open(path, newline="") as f:
                reader = csv.reader(f)
                for row in reader:
                    try:
                        rows.append(float(row[-1]))
                    except (ValueError, IndexError):
                        continue
            if len(rows) < 10:
                messagebox.showerror("Load Error",
                                     "File contains too few numeric rows.")
                return
            self.current_sig = np.array(rows, dtype=float)
            fname = os.path.basename(path)
            if fname not in self.all_signals:
                self.all_signals[fname] = self.current_sig
                self.signal_names.append(fname)
                self.signal_cb["values"] = self.signal_names
            self.signal_var.set(fname)
            dsp_render(self)
        except Exception as exc:
            messagebox.showerror("Load Error", f"Could not read file:\n{exc}")


# ============================================================================
#  [UI] Entry point
# ============================================================================
if __name__ == "__main__":
    print("Generating signal files ...")
    generate_and_save_signals()
    print(f"  10 CSV files ready in ./{SIGNALS_DIR}/")

    print("Loading signals from disk ...")
    sigs = load_signals_from_disk()
    if not sigs:
        print("  ERROR: No signal files found.")
        raise SystemExit(1)
    print(f"  {len(sigs)} signals loaded from disk")

    root = tk.Tk()
    root.geometry("1400x900")
    root.resizable(True, True)
    SoundLevelMeterApp(root, sigs)
    root.mainloop()
