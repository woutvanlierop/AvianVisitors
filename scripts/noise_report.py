#!/usr/bin/env python3
"""Report the electrical noise in raw recordings, to check whether a hardware or wiring change helped.

Example: ~/BirdNET-Pi/birdnet/bin/python3 noise_report.py ~/BirdSongs/StreamData/*.wav
"""
import argparse
import os

import librosa
import numpy as np
import soundfile
from scipy.ndimage import percentile_filter

LOWEST_HZ = 180.0


def band_level_db(audio, sample_rate, lowest_hz=0.0):
    """Level in dBFS of everything from lowest_hz upwards."""
    power = np.abs(np.fft.rfft(audio)) ** 2
    frequencies = np.fft.rfftfreq(len(audio), 1.0 / sample_rate)
    mean_square = 2.0 * power[frequencies >= lowest_hz].sum() / len(audio) ** 2
    return 10.0 * np.log10(max(mean_square, 1e-20))


def find_tones(audio, sample_rate, threshold_db=4.5, resolution_hz=6.0, neighbourhood_hz=120.0):
    """Return (frequency in Hz, dB above the surrounding noise) of every steady tone, strongest first."""
    n_fft = 2 ** int(round(np.log2(sample_rate / resolution_hz)))
    if len(audio) < 16 * n_fft:
        return []
    magnitude = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=n_fft // 4))
    # The median over time is high only for a tone present in at least half of the recording,
    # which electrical interference is and birdsong is not.
    level_db = 20.0 * np.log10(np.maximum(np.median(magnitude, axis=1), 1e-10))
    # A low percentile, so that several tones inside one neighbourhood do not lift the noise estimate.
    size = max(5, int(round(neighbourhood_hz * n_fft / sample_rate)) | 1)
    excess_db = level_db - percentile_filter(level_db, 30, size=size, mode='nearest')
    frequencies = np.arange(len(excess_db)) * sample_rate / n_fft
    candidates = np.flatnonzero((excess_db > threshold_db) & (frequencies >= LOWEST_HZ))
    # One tone spreads over a few bins: keep the strongest bin of each.
    peaks = [i for i in candidates if excess_db[i] == excess_db[max(i - 2, 0):i + 3].max()]
    return sorted(((frequencies[i], excess_db[i]) for i in peaks), key=lambda tone: -tone[1])


def mains_harmonics(tones, tolerance_hz=3.0):
    """Return (mains frequency, number of tones on its harmonics) for the best fitting 50 or 60 Hz grid."""
    frequencies = np.array([frequency for frequency, _ in tones])
    best = (0.0, 0)
    for nominal in (50.0, 60.0):
        for mains in np.arange(nominal - 0.3, nominal + 0.3, 0.005):
            hits = int(np.sum(np.abs(frequencies - mains * np.round(frequencies / mains)) < tolerance_hz))
            if hits > best[1]:
                best = (mains, hits)
    return best


def report(path):
    audio, sample_rate = soundfile.read(path, dtype='float32', always_2d=True)
    mono = audio.mean(axis=1)
    total = band_level_db(mono, sample_rate)
    above = band_level_db(mono, sample_rate, LOWEST_HZ)
    low_share = 100.0 * (1.0 - 10.0 ** ((above - total) / 10.0))
    tones = find_tones(mono, sample_rate)

    print(f'{os.path.basename(path)}  {len(mono) / sample_rate:.1f} s  '
          f'peak {20.0 * np.log10(max(np.abs(mono).max(), 1e-10)):.1f} dBFS  level {total:.1f} dBFS')
    print(f'  below {LOWEST_HZ:.0f} Hz (rumble, mains hum): {low_share:.0f}% of the energy')
    if tones:
        mains, hits = mains_harmonics(tones)
        print(f'  steady tones above {LOWEST_HZ:.0f} Hz: {len(tones)}, of which {hits} on harmonics of {mains:.2f} Hz mains')
        print('  strongest: ' + ', '.join(f'{frequency:.0f} Hz (+{excess:.0f} dB)' for frequency, excess in tones[:8]))
    else:
        print(f'  steady tones above {LOWEST_HZ:.0f} Hz: none')
    print(f'  noise above {LOWEST_HZ:.0f} Hz: {above:.1f} dBFS')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('recordings', nargs='+', help='raw recordings, e.g. ~/BirdSongs/StreamData/*.wav')
    for recording in parser.parse_args().recordings:
        report(recording)
