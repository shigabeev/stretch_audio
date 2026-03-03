# stretch-audio

High-quality time-stretching of audio files — make them faster or slower without changing pitch and without artifacts.

Reverse-engineered from Adobe Audition 2020's **Izotope Omega engine** (`dvaaudiodsp.framework`, `dsp::stretch::omega` namespace) and implemented as a pure Python/NumPy library.

## Install

```bash
pip install stretch-audio
```

## Usage

```python
import numpy as np
from stretch_audio import time_stretch, time_stretch_multichannel

# Mono — slow down by 1.5×
output = time_stretch(audio, rate=1.5, sample_rate=44100)

# Mono — speed up by 2×
output = time_stretch(audio, rate=0.5, sample_rate=44100)

# Stereo — shape (2, N)
output = time_stretch_multichannel(stereo, rate=1.25, sample_rate=44100)
```

`audio` is a 1-D `float32` or `float64` NumPy array. The output is `float32` with length `round(len(audio) * rate)`.

### Parameters

| Parameter | Default | Description |
|---|---|---|
| `rate` | — | Stretch ratio. `>1` = slower, `<1` = faster |
| `sample_rate` | `44100` | Audio sample rate in Hz |
| `n_fft` | `2048` | FFT window size (power of two). Larger → better quality, more CPU |
| `hop_length` | `n_fft // 4` | Analysis hop (75% overlap) |
| `transient_sensitivity` | `1.0` | `0` = pure phase vocoder, higher = more transient locking |

## Algorithm

The implementation matches the **Transient-Aware Phase Vocoder with Spectral Peak Locking** used in Audition's Omega engine:

1. **STFT analysis** — Hanning window, 75% overlap
2. **Transient detection** — magnitude-weighted spectral flux with adaptive median threshold and NMS (`TransientsInfo::DetectTransientsOfPowerSpectrum` + `DiscardWeakerBlocks`)
3. **Phase-locked phase vocoder** — for tonal frames, spectral peaks are found and each bin's phase is re-anchored to its nearest peak every frame (Laroche & Dolson 1999), eliminating inter-partial phase drift. For transient frames the accumulator is reset to raw analysis phase, preserving attack shape exactly. (`OmegaEngineImpl::ScheduleGranules`, `Pitch::AnalyzePitch`)
4. **WOLA synthesis** — IFFT + weighted overlap-add with post-hoc envelope normalisation, giving correct amplitude at any stretch ratio (`DispatchOLA`, `PasteCurrentGranule`, `Paster::ComputeWindowGain`)
5. **Polyphase resampling** — exact output length via sinc resampling (`OmegaEngineImpl::ResampleOutput`)

## Development

```bash
git clone https://github.com/your-username/stretch-audio
cd stretch-audio
uv sync --dev
uv run pytest
```
