"""Check streaming novelty against known signals and an independent NumPy calculation."""

import unittest

import numpy as np

from src.feature.novelty import NoveltyExtractor
from src.feature.rms import RMSExtractor

SAMPLE_RATE = 48000


def sine(frequency: float, n_samples: int, amplitude: float = 0.5) -> np.ndarray:
    times = np.arange(n_samples) / SAMPLE_RATE
    return (amplitude * np.sin(2 * np.pi * frequency * times)).astype(np.float32)


def numpy_novelty(samples: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    """The same definition with NumPy only: Hann window, FFT magnitude, sum of the increases."""
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(frame_length) / frame_length)
    frames = np.lib.stride_tricks.sliding_window_view(samples.astype(np.float64), frame_length)[::hop_length]
    spectra = np.abs(np.fft.rfft(frames * window, axis=1))
    increases = np.maximum(spectra[1:] - spectra[:-1], 0).sum(axis=1)
    return np.concatenate(([0.0], increases))  # The first frame has nothing before it.


class NoveltyExtractorTests(unittest.TestCase):
    def test_matches_an_independent_calculation(self):
        samples = np.random.default_rng(7).uniform(-1, 1, 20000).astype(np.float32)
        values = NoveltyExtractor(SAMPLE_RATE).process(samples)
        np.testing.assert_allclose(values, numpy_novelty(samples, 2048, 512), rtol=1e-4, atol=1e-4)

    def test_silence_then_a_tone_gives_a_peak_at_the_onset(self):
        onset, frame_length, hop_length = 10000, 2048, 512
        samples = np.concatenate((np.zeros(onset, dtype=np.float32), sine(1000, 20000)))
        values = NoveltyExtractor(SAMPLE_RATE, frame_length, hop_length).process(samples)

        first_touching = (onset - frame_length) // hop_length + 1  # First frame holding part of the tone.
        first_inside = -(-onset // hop_length)  # First frame made of the tone only.
        np.testing.assert_array_equal(values[:first_touching], 0)  # Silence: nothing changes.
        self.assertTrue(first_touching <= values.argmax() <= first_inside)
        # Once the tone is steady, novelty falls back to almost nothing.
        self.assertLess(values[first_inside + 3:].max(), 0.01 * values.max())

    def test_twice_as_loud_gives_twice_the_novelty(self):
        samples = np.random.default_rng(3).normal(0, 0.1, 8192).astype(np.float32)
        quiet = NoveltyExtractor(SAMPLE_RATE).process(samples)
        loud = NoveltyExtractor(SAMPLE_RATE).process(2 * samples)
        np.testing.assert_allclose(loud, 2 * quiet, rtol=1e-5)

    def test_result_is_independent_of_input_chunk_size(self):
        samples = np.random.default_rng(42).uniform(-1, 1, 3271).astype(np.float32)
        frame_length, hop_length = 256, 73
        expected = numpy_novelty(samples, frame_length, hop_length)
        for chunk_size in (1, 73, 128, 512, 1000, len(samples)):
            with self.subTest(chunk_size=chunk_size):
                extractor = NoveltyExtractor(SAMPLE_RATE, frame_length, hop_length)
                actual = np.concatenate([
                    extractor.process(samples[start:start + chunk_size])
                    for start in range(0, len(samples), chunk_size)
                ])
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)

    def test_returns_one_value_for_each_rms_value(self):
        samples = np.random.default_rng(1).uniform(-1, 1, 10000).astype(np.float32)
        novelty_values = NoveltyExtractor(SAMPLE_RATE).process(samples)
        self.assertEqual(novelty_values.size, RMSExtractor().process(samples).size)

    def test_waits_for_a_complete_frame_without_padding(self):
        extractor = NoveltyExtractor(SAMPLE_RATE, frame_length=64, hop_length=32)
        self.assertEqual(extractor.process(np.ones(63)).size, 0)
        np.testing.assert_array_equal(extractor.process(np.ones(1)), [0.0])  # First frame: nothing to compare with.
        self.assertEqual(extractor.process(np.ones(31)).size, 0)
        self.assertEqual(extractor.process(np.ones(1)).size, 1)
        self.assertEqual(extractor.process(np.empty(0)).size, 0)

    def test_reset_forgets_the_previous_frame(self):
        first, second = sine(440, 8192), sine(3000, 8192)

        # Without reset, the change from one tone to the other is a clear event.
        continuous = NoveltyExtractor(SAMPLE_RATE)
        continuous.process(first)
        self.assertGreater(continuous.process(second).max(), 100)

        # After reset, the extractor behaves exactly like a new one.
        after_gap = NoveltyExtractor(SAMPLE_RATE)
        after_gap.process(first)
        after_gap.reset()
        values = after_gap.process(second)
        self.assertEqual(values[0], 0)
        np.testing.assert_array_equal(values, NoveltyExtractor(SAMPLE_RATE).process(second))

    def test_invalid_arguments(self):
        # Each message names the argument at fault, so the error is ours and not audioFlux's.
        for frame_length in (0, 1, 2, 1000, -2048):
            with self.subTest(frame_length=frame_length):
                with self.assertRaisesRegex(ValueError, "frame_length must be a power of two"):
                    NoveltyExtractor(SAMPLE_RATE, frame_length, 1)
        for hop_length in (0, -1, 4096):
            with self.subTest(hop_length=hop_length):
                with self.assertRaisesRegex(ValueError, "hop_length"):
                    NoveltyExtractor(SAMPLE_RATE, 2048, hop_length)
        with self.assertRaisesRegex(ValueError, "sample_rate"):
            NoveltyExtractor(0)
        with self.assertRaises(ValueError):
            NoveltyExtractor(SAMPLE_RATE).process(np.zeros((4, 2)))


if __name__ == "__main__":
    unittest.main()
