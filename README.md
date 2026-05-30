# Sound Level Meter — DSP Application

> A Python desktop app that measures Sound Pressure Level (SPL) in decibels and visualizes signals through FIR filtering, pole-zero analysis, STFT spectrograms, and wavelet transforms.

## Overview

This project implements **Project #4 — Sound Level Meter** for a Digital Signal Processing course. It is a Tkinter desktop application that takes audio test signals (sampled at **Fs = 8 kHz**), passes them through a user-configurable **FIR low-pass filter**, and reports the resulting **Sound Pressure Level (SPL) in dB**.

The SPL calculation mirrors the project's hardware acquisition chain (electret microphone → op-amp preamp → Arduino ADC). The app reverses the hardware gain and microphone sensitivity to recover RMS acoustic pressure, then applies the standard formula:

```
SPL (dB) = 20 · log10( p_rms / 20µPa )
```

On launch, the app procedurally generates **10 test signals** (pure tones, white noise, mixed tones, speech-like harmonics, low-frequency hum, a linear chirp, a click pulse train, and a quiet room with a burst), saves them as CSV files in a local `signals/` folder, then loads and displays them. The user can also load any custom CSV signal from disk.

Every time a signal is selected, a slider is moved, or filter coefficients are edited, the app re-filters the signal and redraws five synchronized charts in real time.

## Features

- **Real-time SPL metering** — large dB readout plus a 0–140 dB progress bar, recomputed live from the filtered signal's RMS.
- **Configurable FIR low-pass filter** — adjust filter order (2–128) and cutoff frequency (200–4000 Hz) via sliders; coefficients are designed with the Hamming-window method (`scipy.signal.firwin`).
- **Manual coefficient editing** — type comma-separated `b[n]` taps directly to override the designed filter.
- **10 built-in test signals** — auto-generated and saved as CSV, plus a "Load CSV File..." dialog for custom signals.
- **Five visualization charts**, all restyled live:
  1. **Input signal** (time domain)
  2. **Pole-Zero plot** on the Z-plane (zeros = roots of `B(z)`, poles at origin)
  3. **Filtered output** (time domain, after convolution)
  4. **STFT spectrogram** (time-frequency, `nperseg=256`, 50% overlap)
  5. **Continuous Wavelet Transform** (Morlet `cmor1.5-1.0`) — bonus chart
- **Dark themed UI** using a Catppuccin Mocha color palette.

## Tools & Technologies

- **Python 3**
- **NumPy** — signal generation and array math
- **SciPy** (`scipy.signal`) — FIR design (`firwin`), filtering (`lfilter`), chirp generation, pole-zero conversion (`tf2zpk`), and STFT
- **PyWavelets (`pywt`)** — continuous wavelet transform (Morlet wavelet)
- **Matplotlib** (with the `TkAgg` backend) — all five embedded charts
- **Tkinter / ttk** — the desktop GUI
- Python standard library: `os`, `csv`

## Repository Structure

```
DSP_Sound_Python/
├── sound_level_meter_app.py   # The complete application (DSP core + Tkinter UI)
├── DSP_FINAL.docx             # Final project report (~21 MB, includes hardware
│                              #   design, figures, schematics, and screenshots)
├── README.md
└── .gitignore
```

> **Note:** `DSP_FINAL.docx` is the bulk of the repository size (~21 MB) because it contains the full written report with embedded images and circuit diagrams. The `signals/` folder of generated CSV test signals is created automatically at runtime and is intentionally excluded from version control.

## How to Run

**Requirements:** Python 3.8+ with Tkinter (bundled with most standard Python installs).

1. Install the dependencies:

   ```bash
   pip install numpy scipy matplotlib PyWavelets
   ```

2. Run the application:

   ```bash
   python sound_level_meter_app.py
   ```

On first run it prints progress while it generates the 10 CSV signals into a `./signals/` directory, then opens the GUI window. Use the dropdown to switch signals, the sliders to tune the FIR filter, and the editor box to enter custom coefficients.

## Course

**Digital Signal Processing** — Qatar University, Academic Year 2025/2026.

Project #4: Sound Level Meter (Tasks 1, 2, 3, and the Bonus Wavelet chart).

## Author

**Mohammad Maasfeh**
GitHub: [@Mohammad-Maasfeh](https://github.com/Mohammad-Maasfeh)

*Report co-authored with team members Jasem Madi and Jalal Ban Amr.*
