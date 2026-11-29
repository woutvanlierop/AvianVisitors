import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile

from scripts.utils.audio_filter import clean_recording, remove_steady_tones
from scripts.utils.reporting import clip_source
from tests.helpers import Settings

RATE = 48000


def band_db(audio, low_hz, high_hz):
    spectrum = np.abs(np.fft.rfft(audio)) ** 2
    frequencies = np.fft.rfftfreq(len(audio), 1.0 / RATE)
    return 10.0 * np.log10(spectrum[(frequencies >= low_hz) & (frequencies < high_hz)].sum())


def noise(seconds=10.0, seed=0):
    return (0.001 * np.random.default_rng(seed).standard_normal(int(seconds * RATE))).astype(np.float32)


def tone(frequency_hz, amplitude, seconds=10.0):
    time = np.arange(int(seconds * RATE)) / RATE
    return (amplitude * np.sin(2.0 * np.pi * frequency_hz * time)).astype(np.float32)


def burst(frequency_hz, amplitude, start_s, length_s, seconds=10.0):
    """A short windowed note, like a call."""
    out = np.zeros(int(seconds * RATE), dtype=np.float32)
    samples = int(length_s * RATE)
    start = int(start_s * RATE)
    out[start:start + samples] = tone(frequency_hz, amplitude, length_s) * np.hanning(samples)
    return out


class TestRemoveSteadyTones(unittest.TestCase):

    def test_removes_drifted_mains_harmonics_and_keeps_the_rest(self):
        # Harmonics of a 49.96 Hz mains: off the nominal 50 Hz grid a fixed notch would use.
        hum = tone(19 * 49.96, 0.0003) + tone(55 * 49.96, 0.0003)
        audio = noise() + hum
        cleaned = remove_steady_tones(audio, RATE)

        for harmonic in (19, 55):
            centre = harmonic * 49.96
            self.assertLess(band_db(cleaned, centre - 5, centre + 5), band_db(audio, centre - 5, centre + 5) - 15)
        self.assertAlmostEqual(band_db(cleaned, 1100, 2600), band_db(audio, 1100, 2600), delta=0.5)
        self.assertAlmostEqual(band_db(cleaned, 4000, 8000), band_db(audio, 4000, 8000), delta=0.5)

    def test_call_on_top_of_a_tone_passes_unchanged(self):
        call = burst(2750.0, 0.05, start_s=5.0, length_s=0.3)
        audio = noise() + tone(2750.0, 0.0003) + call
        cleaned = remove_steady_tones(audio, RATE)

        during = slice(int(5.0 * RATE), int(5.3 * RATE))
        self.assertLess(np.std(cleaned[during] - call[during]), 0.1 * np.std(call[during]))

    def test_repeated_whistle_is_not_treated_as_a_tone(self):
        whistle = sum(burst(3000.0, 0.02, start_s=start, length_s=0.3) for start in np.arange(0.5, 9.5, 1.0))
        audio = noise() + whistle
        cleaned = remove_steady_tones(audio, RATE)

        self.assertLess(np.std(cleaned - audio), 0.02 * np.std(whistle))


class TestCleanRecording(unittest.TestCase):

    def test_stereo_recording_loses_rumble_and_keeps_its_shape(self):
        left = noise() + tone(50.0, 0.05) + tone(950.0, 0.0003)
        audio = np.stack([left, noise(seed=1) + tone(50.0, 0.05)], axis=1)
        cleaned = clean_recording(audio, RATE)

        self.assertEqual(cleaned.shape, audio.shape)
        for channel in range(2):
            self.assertLess(band_db(cleaned[:, channel], 40, 60), band_db(audio[:, channel], 40, 60) - 60)
            self.assertAlmostEqual(band_db(cleaned[:, channel], 4000, 8000), band_db(audio[:, channel], 4000, 8000),
                                   delta=0.5)
        self.assertLess(band_db(cleaned[:, 0], 945, 955), band_db(audio[:, 0], 945, 955) - 15)


class TestClipSource(unittest.TestCase):

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.recording = os.path.join(self.directory.name, 'recording.wav')
        audio = noise() + tone(50.0, 0.05)
        soundfile.write(self.recording, np.stack([audio, audio], axis=1), RATE, subtype='PCM_16')

    def settings(self, **extra):
        settings = Settings.with_defaults()
        settings.update(extra)
        return patch('scripts.utils.helpers._load_settings', return_value=settings)

    def test_clips_are_cut_from_a_cleaned_copy_by_default(self):
        with self.settings(), clip_source(self.recording) as source:
            self.assertNotEqual(source, self.recording)
            cleaned, rate = soundfile.read(source)
            original, _ = soundfile.read(self.recording)
            self.assertEqual((cleaned.shape, rate), (original.shape, RATE))
            self.assertLess(band_db(cleaned[:, 0], 40, 60), band_db(original[:, 0], 40, 60) - 40)
        self.assertFalse(os.path.exists(source))
        self.assertTrue(os.path.exists(self.recording))

    def test_filter_can_be_switched_off(self):
        with self.settings(EXTRACTION_NOISE_FILTER='0'), clip_source(self.recording) as source:
            self.assertEqual(source, self.recording)

    def test_unreadable_recording_falls_back_to_the_original(self):
        broken = os.path.join(self.directory.name, 'broken.wav')
        with open(broken, 'wb') as handle:
            handle.write(b'not audio')
        with self.settings(), self.assertLogs('scripts.utils.reporting', level='WARNING'), \
                clip_source(broken) as source:
            self.assertEqual(source, broken)


if __name__ == '__main__':
    unittest.main()
