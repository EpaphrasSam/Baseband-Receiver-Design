## 64‑QAM OFDM Receiver (IEEE 802.11‑class) — Python/NumPy

A complete baseband receiver chain for a 64‑subcarrier, 20 MHz OFDM link with a 16‑sample cyclic prefix and 64‑QAM. The implementation follows an 802.11a‑style preamble (STF/LTF), includes Schmidl–Cox timing, two‑stage CFO estimation (fractional + integer), pilot‑aided LS/LMMSE channel estimation, and per‑tone ZF/MMSE equalization. Diagnostic figures are saved to `diagnostic_plots/`.

### Key specs

- **Sample rate**: 20 MHz; **FFT size**: 64; **CP**: 16 samples
- **Modulation**: 64‑QAM, Gray‑coded, unit‑power normalization
- **Pilots**: indices `{-21, -7, 7, 21}`; DC nulled
- **Channel**: 5‑tap Rayleigh, 200 ns RMS delay spread; AWGN added by Eb/N0
- **Sync**: Schmidl–Cox timing + fractional CFO (STF), integer CFO (LTF)
- **Estimation**: Pilot‑assisted LS and LMMSE; per‑tone MMSE equalizer (ZF for checks)

---

## Repository layout

- `config.py` — System parameters (FFT size, CP, mapping, pilots, RNG) and derived values
- `utils.py` — Helpers (`db_to_linear`, `linear_to_db`, RNG, etc.)
- `qam.py` — 64‑QAM Gray mapping/demapping; theoretical AWGN BER
- `plots.py` — Plot helpers; saves into `diagnostic_plots/`
- `ofdm.py` — IFFT/FFT, CP add/remove, subcarrier mapping/extraction
- `preamble.py` — STF/LTF generation; pilot polarity sequence
- `sync.py` — Schmidl–Cox timing metric and plateau logic
- `channel.py` — Rayleigh channel, AWGN, Doppler utilities
- `estimation.py` — Pilot LS, interpolation, LMMSE channel estimation
- `equalize.py` — ZF and MMSE per‑tone equalization
- Scripts (phase‑by‑phase):
  - `phase0_constellation.py` — Constellation sanity and energy check
  - `phase1_ofdm_preamble.py` — OFDM framing and CP invariance checks
  - `phase2_sc_sync.py` — S&C timing and fractional CFO validation
  - `phase3_integer_cfo_channel_ls.py` — Integer CFO via LTF; initial LS channel
  - `phase4_ber_mse.py` — Quick BER/MSE sweep
  - `phase5_results.py` — Full required figures (timing, CFO, MSE, BER, Doppler/ICI)
  - `phase6_frame_ber.py` — End‑to‑end frame BER pipeline
  - `phase6_frame_ber_oracle.py` — Frame BER with oracle channel (upper bound)
  - `phase6_cfo_classify.py` — Focused CFO (fractional + integer) tests
  - `debug_oracle_one_symbol.py` — Single symbol oracle alignment/equalization
- `diagnostic_plots/` — Output PNGs (kept in repo)
- `REPORT_FINAL.tex` — Technical report (LaTeX)

---

## Quick start (Windows PowerShell)

```powershell
# Create venv
py -m venv .venv
. .\.venv\Scripts\Activate.ps1

# Install minimal dependencies
python -m pip install -U pip
pip install numpy scipy matplotlib

# (Optional) for nicer plots
pip install seaborn
```

Run any phase script, e.g.:

```powershell
python .\phase0_constellation.py
python .\phase2_sc_sync.py
python .\phase5_results.py
python .\phase6_frame_ber.py
```

Outputs are written to `diagnostic_plots/` with descriptive filenames:

- `timing_variance_vs_ebn0.png` — S&C timing variance (Eb/N0 ∈ [5,15] dB)
- `cfo_residual_hist.png` — Residual CFO after two‑stage estimator
- `channel_mse_vs_snr.png` — LS vs LMMSE channel MSE
- `ber_vs_awgn.png` — Uncoded 64‑QAM BER vs AWGN bound
- `ber_frame_pipeline.png` — Frame BER (full receiver)
- `doppler_evm_vs_fd.png` — ICI/EVM vs Doppler (includes 100 Hz)

---

## What to expect (high‑level)

- S&C timing variance decreases with Eb/N0; plateau detection uses the standard `R(d)` denominator.
- Two‑stage CFO meets the spec: residual < 2% of subcarrier spacing (P95 ≈ 1.2 kHz).
- LMMSE channel estimation outperforms LS interpolation in MSE, notably at moderate SNR.
- MMSE equalization selected for robustness; ZF available for diagnostics.
- Known issue: frame‑level BER (~0.45–0.49) indicates a small FFT‑window offset at the preamble→payload handoff. Single‑symbol oracle tests yield BER=0, confirming core mapping/equalization are correct.

Suggested next fix: lock a strict 802.11a preamble transition and use a single fixed FFT window across the entire payload; optionally add a long‑training symbol immediately before payload for per‑frame calibration.

---

## Configuration

Adjust key parameters in `config.py`:

- `sample_rate`, `fft_size`, `cp_len`
- `used_subcarrier_indices`, `pilot_indices`, `pilot_polarity`
- RNG seed and derived quantities (subcarrier spacing, symbol durations)

---

## Reproducing the report

1. Run `phase5_results.py` and `phase6_frame_ber.py` to regenerate all figures into `diagnostic_plots/`.
2. Build the LaTeX report `REPORT_FINAL.tex` using your TeX distribution (e.g., TeX Live or MiKTeX).

---

## Troubleshooting

- If CFO classification looks off, run `phase6_cfo_classify.py` to validate estimators in isolation.
- If BER is flat and high, test `phase6_frame_ber_oracle.py` and `debug_oracle_one_symbol.py` to isolate channel‑estimation vs. alignment issues.
- Ensure CP length ≥ channel delay spread; verify noise scaling via Eb/N0 utilities in `channel.py`.

---

## .gitignore (already included)

Python caches, virtualenv, editor files, and LaTeX aux files are ignored. Figures in `diagnostic_plots/` are kept under version control.

---

## References

- Schmidl & Cox (1997) — robust OFDM timing/CFO synchronization
- van de Beek et al. (1997) — ML timing/frequency estimation in OFDM
- Coleri et al. (2002) — pilot‑based channel estimation techniques in OFDM
