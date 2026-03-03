"""Tests for the time_stretch implementation."""

import numpy as np
import pytest
from stretch_audio import time_stretch, time_stretch_multichannel


SR = 44100
DURATION = 1.0
N = int(SR * DURATION)


def make_sine(freq=440.0, n=N, sr=SR) -> np.ndarray:
    t = np.linspace(0, n / sr, n, endpoint=False)
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def make_sine_with_transient(freq=440.0, n=N, sr=SR) -> np.ndarray:
    audio = make_sine(freq, n, sr)
    click = int(0.3 * sr)
    audio[click : click + 80] += np.linspace(0.8, 0, 80, dtype=np.float32)
    return audio


# ---------------------------------------------------------------------------
# Output length
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rate", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
def test_output_length(rate):
    audio = make_sine()
    out = time_stretch(audio, rate=rate, sample_rate=SR)
    expected = int(round(N * rate))
    assert len(out) == expected, f"rate={rate}: got {len(out)}, expected {expected}"


# ---------------------------------------------------------------------------
# Output dtype
# ---------------------------------------------------------------------------

def test_output_dtype():
    out = time_stretch(make_sine(), rate=1.5)
    assert out.dtype == np.float32


# ---------------------------------------------------------------------------
# Identity stretch (rate=1.0) preserves signal closely
# ---------------------------------------------------------------------------

def test_identity_stretch():
    audio = make_sine()
    out = time_stretch(audio, rate=1.0, sample_rate=SR)
    assert len(out) == len(audio)
    # Allow some phase-vocoder rounding at edges; check interior
    interior = slice(512, N - 512)
    corr = np.corrcoef(audio[interior].astype(np.float64), out[interior].astype(np.float64))[0, 1]
    assert corr > 0.99, f"Identity stretch correlation too low: {corr:.4f}"


# ---------------------------------------------------------------------------
# Silence in → silence out
# ---------------------------------------------------------------------------

def test_silence():
    silence = np.zeros(N, dtype=np.float32)
    out = time_stretch(silence, rate=1.5)
    assert np.max(np.abs(out)) < 1e-6


# ---------------------------------------------------------------------------
# No spectral blowup
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rate", [0.5, 2.0])
def test_amplitude_bounded(rate):
    audio = make_sine_with_transient()
    out = time_stretch(audio, rate=rate, sample_rate=SR)
    assert np.max(np.abs(out)) < 2.0, "Output amplitude unexpectedly large"


# ---------------------------------------------------------------------------
# Multichannel shape preservation
# ---------------------------------------------------------------------------

def test_multichannel_shape():
    stereo = np.stack([make_sine(440), make_sine(880)], axis=0)  # (2, N)
    out = time_stretch_multichannel(stereo, rate=1.5, sample_rate=SR)
    expected_len = int(round(N * 1.5))
    assert out.shape == (2, expected_len)


def test_multichannel_mono_passthrough():
    mono = make_sine()
    out = time_stretch_multichannel(mono, rate=1.0, sample_rate=SR)
    assert out.ndim == 1


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_invalid_rate():
    with pytest.raises(ValueError, match="rate"):
        time_stretch(make_sine(), rate=-1.0)


def test_invalid_n_fft():
    with pytest.raises(ValueError, match="power of two"):
        time_stretch(make_sine(), rate=1.0, n_fft=1000)


def test_2d_input_rejected():
    with pytest.raises(ValueError, match="1-D"):
        time_stretch(np.zeros((2, N)), rate=1.0)


# ---------------------------------------------------------------------------
# Transient sensitivity edge cases
# ---------------------------------------------------------------------------

def test_transient_sensitivity_zero():
    """With sensitivity=0 the algorithm still runs (pure phase vocoder)."""
    audio = make_sine_with_transient()
    out = time_stretch(audio, rate=1.5, transient_sensitivity=0.0)
    assert len(out) == int(round(N * 1.5))


def test_transient_sensitivity_high():
    """High sensitivity should still produce correct-length output."""
    audio = make_sine_with_transient()
    out = time_stretch(audio, rate=1.5, transient_sensitivity=3.0)
    assert len(out) == int(round(N * 1.5))
