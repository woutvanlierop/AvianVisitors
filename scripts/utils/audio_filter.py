"""Noise clean-up for the audio clips that are saved with each detection.

This is deliberately not applied to the audio BirdNET analyses. Measured on
real station recordings, pre-filtering never improved detection: a comb of
fixed notches cost up to 13 dB between 1 and 2 kHz and raised false positives,
and a high-pass alone halved the recall of the V2.4 model, which normalises
every chunk to its own peak.
"""
import librosa
import numpy as np
from scipy.ndimage import median_filter, percentile_filter
from scipy.signal import butter, sosfiltfilt


def highpass(
    audio: np.ndarray,
    sample_rate: int,
    cutoff_hz: float = 180.0,
    order: int = 4,
) -> np.ndarray:
    """Apply a zero-phase Butterworth high-pass filter."""
    if audio.ndim != 1:
        raise ValueError("Expected mono audio")

    nyquist = sample_rate / 2.0
    if not 0.0 < cutoff_hz < nyquist:
        raise ValueError(f"Invalid cutoff: {cutoff_hz}")

    sos = butter(
        order,
        cutoff_hz / nyquist,
        btype="highpass",
        output="sos",
    )
    return sosfiltfilt(sos, audio).astype(np.float32)


def steady_tone_profile(
    magnitude: np.ndarray,
    sample_rate: int,
    neighbourhood_hz: float = 120.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compare the typical level of every frequency bin with the noise around it.

    magnitude is an STFT magnitude of shape (bins, frames). Returns, per bin,
    how many dB its median level over time stands above the surrounding noise,
    and that noise level in dB. A large excess marks a narrow tone that is
    present for at least half of the recording, which electrical interference
    is and birdsong is not.
    """
    n_fft = 2 * (magnitude.shape[0] - 1)
    level_db = 20.0 * np.log10(np.maximum(np.median(magnitude, axis=1), 1e-10))

    # A low percentile rather than the median, so that several tones inside
    # one neighbourhood do not lift the noise estimate.
    size = max(5, int(round(neighbourhood_hz * n_fft / sample_rate)) | 1)
    floor_db = percentile_filter(level_db, 30, size=size, mode="nearest")

    return level_db - floor_db, floor_db


def tone_fft_size(sample_rate: int, resolution_hz: float = 6.0) -> int:
    """FFT size that resolves individual interference tones."""
    return 2 ** int(round(np.log2(sample_rate / resolution_hz)))


def remove_steady_tones(
    audio: np.ndarray,
    sample_rate: int,
    *,
    threshold_db: float = 4.5,
    max_attenuation_db: float = 30.0,
    track_seconds: float = 2.0,
) -> np.ndarray:
    """
    Remove steady narrow-band interference: mains-harmonic buzz, USB whine.

    The tones are located in each recording, so they are still found when
    they drift, and their strength is tracked over track_seconds because it
    changes in steps. Only the tone itself is subtracted: a call that is
    louder than the tone it crosses passes unchanged, which avoids the
    ringing a fixed notch leaves around short calls.
    """
    if audio.ndim != 1:
        raise ValueError("Expected mono audio")

    n_fft = tone_fft_size(sample_rate)
    hop_length = n_fft // 4

    # Too short to tell a steady tone from a sustained note.
    if len(audio) < 16 * n_fft:
        return audio.astype(np.float32, copy=True)

    spectrum = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length, window="hann")
    magnitude = np.abs(spectrum)

    excess_db, floor_db = steady_tone_profile(magnitude, sample_rate)
    tones = excess_db > threshold_db
    if not tones.any():
        return audio.astype(np.float32, copy=True)

    frames = max(3, int(round(track_seconds * sample_rate / hop_length)) | 1)
    tone_level = median_filter(magnitude[tones], size=(1, frames), mode="nearest")
    noise_level = 10.0 ** (floor_db[tones, np.newaxis] / 20.0)
    surplus = np.maximum(tone_level - noise_level, 0.0)

    gain = 1.0 - surplus / np.maximum(magnitude[tones], 1e-10)
    spectrum[tones] *= np.maximum(gain, 10.0 ** (-max_attenuation_db / 20.0))

    cleaned = librosa.istft(
        spectrum,
        hop_length=hop_length,
        window="hann",
        length=len(audio),
    )
    return cleaned.astype(np.float32)


def clean_recording(
    audio: np.ndarray,
    sample_rate: int,
    highpass_hz: float = 180.0,
) -> np.ndarray:
    """
    Clean a recording for listening and for its spectrogram.

    Removes steady electrical tones and the rumble below highpass_hz. Accepts
    mono audio or (frames, channels) audio as returned by soundfile.
    """
    if audio.ndim == 1:
        # Tones first: the high-pass slope would distort the noise estimate.
        return highpass(remove_steady_tones(audio, sample_rate), sample_rate, highpass_hz)

    channels = [clean_recording(audio[:, 0], sample_rate, highpass_hz)]
    for index in range(1, audio.shape[1]):
        # A mono microphone recorded as stereo carries the same signal twice.
        if np.array_equal(audio[:, index], audio[:, 0]):
            channels.append(channels[0])
        else:
            channels.append(clean_recording(audio[:, index], sample_rate, highpass_hz))

    return np.stack(channels, axis=1)
