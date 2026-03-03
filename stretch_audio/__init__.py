"""
Adobe Audition 2020 Time-Stretch Algorithm (Python Reverse-Engineered Implementation)

Based on reverse engineering of:
  dvaaudiodsp.framework (dsp::stretch::omega namespace)

Architecture found in binary:
  - OmegaEngineImpl::ScheduleGranules       → granule placement at synthesis hop positions
  - OmegaEngineImpl::DispatchOLA            → overlap-add with windowed granules
  - OmegaEngineImpl::PasteCurrentGranule    → cross-fade granule into output buffer
  - TransientsInfo::DetectTransients         → spectral-flux transient detection
  - TransientsInfo::DetectTransientsOfPowerSpectrum → power-spectrum-based flux
  - TransientsInfo::EstimateTransience       → magnitude-weighted transience estimate
  - TransientsInfo::ScaleMagnitudes          → per-bin magnitude scaling for detection
  - TransientsInfo::DiscardWeakerBlocks      → NMS on transient candidates
  - PrecomputeWindows                        → precomputed Hanning analysis+synthesis windows
  - Pitch::AnalyzePitch                     → pitch tracking / spectral peak analysis
  - OmegaEngineImpl::ResampleOutput         → polyphase fractional resampling
  - ResampleInt / dsp::Resample              → high-quality sinc resampler
  - Paster::ComputeWindowGain               → per-granule OLA gain computation
  - Paster::Render                          → render granule with cross-fade blending

Algorithm: Transient-Aware Phase Vocoder with Spectral Peak Locking (TAPV-PL)

  THREE kinds of phase handling per frame:
    1. Transient frames   → Identity OLA: reset accumulator to raw phase (no modification)
    2. Tonal frames       → Phase-Locked PV: advance by instantaneous frequency of the
                            nearest spectral PEAK (Laroche & Dolson 1999)
                            This is the key fix over a plain PV — without locking, bins in the
                            same partial drift independently, causing the "metallic choir" sound.
    3. Silent bins        → Phase frozen (magnitude too small to derive meaningful phase)
"""

import numpy as np
from scipy.signal import resample_poly
from math import gcd


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def time_stretch(
    audio: np.ndarray,
    rate: float,
    sample_rate: int = 44100,
    n_fft: int = 2048,
    hop_length: int | None = None,
    transient_sensitivity: float = 1.0,
) -> np.ndarray:
    """
    Time-stretch audio without changing pitch, matching Adobe Audition 2020's
    Omega engine algorithm (Transient-Aware Phase Vocoder with Peak Locking + Granular OLA).

    Parameters
    ----------
    audio : np.ndarray
        Input audio samples, 1-D float array (mono).
        For multi-channel audio, use time_stretch_multichannel().
    rate : float
        Time-stretch ratio.
          > 1.0  →  slower  (e.g. 2.0 = half speed)
          < 1.0  →  faster  (e.g. 0.5 = double speed)
          = 1.0  →  no change
    sample_rate : int
        Sample rate of the audio in Hz (default 44100).
    n_fft : int
        FFT (and analysis window) size in samples. Must be a power of two.
        Default 2048 (~46 ms at 44100 Hz). Larger → better frequency
        resolution and quality, more latency.
    hop_length : int or None
        Analysis hop size (samples between consecutive frames).
        Defaults to n_fft // 4 (75% overlap).
    transient_sensitivity : float
        Controls transient detection threshold.
          0   → disabled (pure phase vocoder)
          1.0 → default
          2.0 → very aggressive transient locking

    Returns
    -------
    np.ndarray
        Time-stretched audio, float32, length == round(len(audio) * rate).
    """
    if rate <= 0:
        raise ValueError(f"rate must be positive, got {rate}")
    if audio.ndim != 1:
        raise ValueError("audio must be 1-D (mono). Use time_stretch_multichannel() for stereo.")
    if not _is_power_of_two(n_fft):
        raise ValueError(f"n_fft must be a power of two, got {n_fft}")

    audio = audio.astype(np.float64)

    if hop_length is None:
        hop_length = n_fft // 4          # 75% overlap — standard phase-vocoder default

    syn_hop = max(1, int(round(hop_length * rate)))

    # Pre-compute Hanning analysis window (PrecomputeWindows)
    win_a = _hanning_window(n_fft)

    # Pad so every frame is fully covered
    pad = n_fft
    audio_padded = np.concatenate([np.zeros(pad), audio, np.zeros(pad + n_fft)])

    # ------------------------------------------------------------------
    # STEP 1 – Analysis STFT
    # ------------------------------------------------------------------
    frames = _analysis_frames(audio_padded, n_fft, hop_length, win_a)

    # ------------------------------------------------------------------
    # STEP 2 – Transient detection
    # TransientsInfo::DetectTransientsOfPowerSpectrum + EstimateTransience
    # + DiscardWeakerBlocks (NMS)
    # ------------------------------------------------------------------
    is_transient = _detect_transients(frames, transient_sensitivity)

    # ------------------------------------------------------------------
    # STEP 3 – Phase-Locked Phase Vocoder
    # Pitch::AnalyzePitch finds peaks; bins locked to nearest peak's
    # instantaneous frequency (Laroche & Dolson 1999)
    # ------------------------------------------------------------------
    stretched_frames = _phase_vocoder_locked(frames, is_transient, hop_length, syn_hop, n_fft)

    # ------------------------------------------------------------------
    # STEP 4 – Synthesis OLA (DispatchOLA / PasteCurrentGranule)
    # WOLA: apply analysis window to each grain, divide by accumulated window²
    # sum at synthesis positions — correct regardless of hop_s / hop_a ratio.
    # ------------------------------------------------------------------
    expected_len = int(np.ceil(len(audio) * rate)) + n_fft
    output = _synthesis_ola(stretched_frames, n_fft, syn_hop, win_a, expected_len)

    output = output[pad:]
    target_len = int(round(len(audio) * rate))
    output = output[:target_len]

    # ------------------------------------------------------------------
    # STEP 5 – Exact-length polyphase resampling (ResampleOutput)
    # ------------------------------------------------------------------
    if len(output) != target_len and len(output) > 0:
        output = _resample_to_length(output, target_len)

    return output.astype(np.float32)


def time_stretch_multichannel(
    audio: np.ndarray,
    rate: float,
    sample_rate: int = 44100,
    n_fft: int = 2048,
    hop_length: int | None = None,
    transient_sensitivity: float = 1.0,
) -> np.ndarray:
    """
    Time-stretch a multi-channel audio array.

    Parameters
    ----------
    audio : np.ndarray
        Shape (samples,) for mono, or (channels, samples) for multi-channel.

    Returns
    -------
    np.ndarray
        Same shape convention as input, time-stretched.
    """
    if audio.ndim == 1:
        return time_stretch(audio, rate, sample_rate, n_fft, hop_length, transient_sensitivity)

    return np.stack(
        [
            time_stretch(audio[c], rate, sample_rate, n_fft, hop_length, transient_sensitivity)
            for c in range(audio.shape[0])
        ],
        axis=0,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _hanning_window(n: int) -> np.ndarray:
    """
    Periodic (DFT-even) Hanning window.
    Matches PrecomputeWindows (sin-based window in binary).
    """
    return np.hanning(n + 1)[:-1].astype(np.float64)


def _analysis_frames(
    audio: np.ndarray, n_fft: int, hop: int, window: np.ndarray
) -> list[np.ndarray]:
    """Windowed STFT → list of complex spectra (rfft, positive frequencies only)."""
    frames = []
    pos = 0
    n = len(audio)
    while pos + n_fft <= n:
        frames.append(np.fft.rfft(audio[pos : pos + n_fft] * window))
        pos += hop
    return frames


def _detect_transients(frames: list[np.ndarray], sensitivity: float) -> np.ndarray:
    """
    Transient detection: magnitude-weighted spectral flux + NMS.

    Matches TransientsInfo::EstimateTransience / ScaleMagnitudes /
    DetectTransientsOfPowerSpectrum / DiscardWeakerBlocks.

    Steps:
      1. Compute per-frame magnitude spectrum (ScaleMagnitudes)
      2. Positive spectral flux (DetectTransientsOfPowerSpectrum):
           flux[i] = sum_k( max(|X_i[k]| - |X_{i-1}[k]|, 0) )
         Magnitude-weighted version (EstimateTransience):
           weighted_flux[i] = sum_k( max(|X_i[k]|^2 - |X_{i-1}[k]|^2, 0)
                                     * log(1 + |X_i[k]|) )
      3. Adaptive threshold: median-based (more robust than mean)
      4. NMS: keep only local maxima above threshold (DiscardWeakerBlocks)
    """
    n = len(frames)
    is_transient = np.zeros(n, dtype=bool)

    if sensitivity <= 0 or n < 2:
        return is_transient

    mag = np.array([np.abs(f) for f in frames])    # (n_frames, n_bins)

    # Magnitude-weighted positive spectral flux (EstimateTransience + ScaleMagnitudes)
    flux = np.zeros(n)
    for i in range(1, n):
        delta = mag[i] ** 2 - mag[i - 1] ** 2
        weight = np.log1p(mag[i])
        flux[i] = np.sum(np.maximum(delta, 0.0) * weight)

    # Adaptive threshold from local median (more robust than mean for music)
    w = max(7, n // 15)
    threshold = np.zeros(n)
    for i in range(n):
        lo, hi = max(0, i - w), min(n, i + w + 1)
        threshold[i] = np.median(flux[lo:hi]) * (2.0 / sensitivity)

    # NMS: local maximum above threshold (DiscardWeakerBlocks)
    for i in range(1, n - 1):
        if flux[i] > threshold[i] and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]:
            is_transient[i] = True

    return is_transient


def _find_spectral_peaks(mag: np.ndarray, min_mag: float = 1e-6) -> np.ndarray:
    """
    Find local maxima in the magnitude spectrum (spectral peaks / partials).
    Matches Pitch::AnalyzePitch peak-finding step.

    Returns indices of peak bins.
    """
    n = len(mag)
    # Strict local maximum (use > on both sides to avoid plateaus)
    is_peak = (
        (mag[1:-1] > mag[:-2]) &
        (mag[1:-1] > mag[2:]) &
        (mag[1:-1] > min_mag)
    )
    return np.where(is_peak)[0] + 1   # +1 because we sliced from index 1


def _bin_to_peak_map(peaks: np.ndarray, n_bins: int) -> np.ndarray:
    """
    For each FFT bin, find the index of the nearest spectral peak.
    Bins between two peaks are split at the midpoint (Voronoi partition).
    Returns array of length n_bins with peak indices.
    """
    if len(peaks) == 0:
        return np.arange(n_bins)        # treat each bin as its own peak

    # Build region boundaries: midpoints between adjacent peaks
    boundaries = np.concatenate([[0], (peaks[:-1] + peaks[1:]) // 2 + 1, [n_bins]])
    assignment = np.empty(n_bins, dtype=int)
    for i, p in enumerate(peaks):
        assignment[boundaries[i] : boundaries[i + 1]] = p
    return assignment


def _phase_vocoder_locked(
    frames: list[np.ndarray],
    is_transient: np.ndarray,
    hop_a: int,
    hop_s: int,
    n_fft: int,
) -> list[np.ndarray]:
    """
    Phase Vocoder with Spectral Peak Locking (Laroche & Dolson 1999).

    For TONAL frames — two-step update per frame:
      Step 1 — Peak bins: standard PV accumulation
        phase_acc[p] += true_freq[p] * hop_s
      Step 2 — Non-peak bins: re-anchor to nearest peak's NEW accumulated phase
        phase_acc[k] = phase_acc[peak(k)] + (phase_analysis[k] - phase_analysis[peak(k)])

      Step 2 is the fix over the previous version. The old code advanced non-peak bins
      by the peak's instantaneous frequency, which still allowed relative inter-bin
      phases to drift over many frames. This formulation re-anchors every bin to its
      peak's current synthesis phase each frame, maintaining intra-partial coherence
      exactly — eliminating the "choir/metallic" smear on polyphonic content.

    For TRANSIENT frames:
      Reset accumulator to raw analysis phase → identity OLA, attack preserved.

    For SILENT bins (mag < threshold):
      Accumulator frozen — phase is undefined at near-zero magnitude.
    """
    n_bins = n_fft // 2 + 1
    omega = 2.0 * np.pi * np.arange(n_bins) / n_fft
    TWO_PI = 2.0 * np.pi
    SILENCE = 1e-7

    if not frames:
        return []

    prev_phase = np.angle(frames[0])
    phase_acc = prev_phase.copy()
    out_frames = []

    for i, spec in enumerate(frames):
        mag = np.abs(spec)
        phase = np.angle(spec)

        if is_transient[i]:
            phase_acc = phase.copy()

        else:
            # True instantaneous frequency for all bins
            dphi = phase - prev_phase - omega * hop_a
            dphi -= TWO_PI * np.round(dphi / TWO_PI)
            freq_true = omega + dphi / hop_a

            active = mag > SILENCE
            peaks = _find_spectral_peaks(mag)

            if len(peaks) > 0:
                assignment = _bin_to_peak_map(peaks, n_bins)

                # Step 1: advance peak bins via standard PV
                phase_acc_new = phase_acc.copy()
                phase_acc_new[peaks] += freq_true[peaks] * hop_s

                # Step 2: re-anchor non-peak bins to their peak's new phase
                non_peak = np.ones(n_bins, dtype=bool)
                non_peak[peaks] = False

                peak_new_phase   = phase_acc_new[assignment]  # peak's updated accumulator
                peak_anal_phase  = phase[assignment]           # peak's analysis phase

                phase_acc_new[non_peak] = (
                    peak_new_phase[non_peak] + (phase[non_peak] - peak_anal_phase[non_peak])
                )

                phase_acc[active] = phase_acc_new[active]
            else:
                # No peaks (silence / broadband noise): standard PV fallback
                phase_acc[active] += freq_true[active] * hop_s

        out_frames.append(mag * np.exp(1j * phase_acc))
        prev_phase = phase

    return out_frames


def _synthesis_ola(
    frames: list[np.ndarray],
    n_fft: int,
    hop_s: int,
    win_a: np.ndarray,
    min_len: int,
) -> np.ndarray:
    """
    Weighted Overlap-Add synthesis (WOLA) — DispatchOLA / PasteCurrentGranule.

    Each grain is windowed by win_a and accumulated; a parallel envelope buffer
    tracks win_a² at the same synthesis positions. The output is divided by the
    envelope, giving correct amplitude at ANY ratio of hop_s to hop_a.

    This replaces the pre-normalised synthesis window from the previous version,
    which was computed for the analysis hop and gave wrong amplitude when rate ≠ 1.
    """
    total = max(min_len, len(frames) * hop_s + n_fft)
    output   = np.zeros(total)
    envelope = np.zeros(total)
    win_sq   = win_a ** 2

    for i, spec in enumerate(frames):
        grain = np.fft.irfft(spec, n=n_fft) * win_a
        start = i * hop_s
        output  [start : start + n_fft] += grain
        envelope[start : start + n_fft] += win_sq

    return output / np.maximum(envelope, 1e-8)


def _resample_to_length(audio: np.ndarray, target_len: int) -> np.ndarray:
    """
    Polyphase sinc resampling to exact target length.
    Mirrors ResampleInt (anti-aliased) used by OmegaEngineImpl::ResampleOutput.
    """
    src_len = len(audio)
    if src_len == target_len:
        return audio

    common = gcd(target_len, src_len)
    p, q = target_len // common, src_len // common

    if p > 1000 or q > 1000:
        return np.interp(
            np.linspace(0, 1, target_len),
            np.linspace(0, 1, src_len),
            audio,
        )

    return resample_poly(audio, p, q)
