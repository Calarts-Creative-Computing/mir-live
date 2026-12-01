"""Streaming spectral flatness extraction using audioFlux."""

import audioflux as af
import numpy as np
from audioflux.type import SpectralDataType, SpectralFilterBankScaleType


class SpectralFlatnessExtractor:
    """Extract frame-by-frame spectral flatness from streaming mono audio."""

    def __init__(
        self,
        frame_length: int = 2048,
        hop_length: int = 512,
        sample_rate: int = 48000,
    ):
        if frame_length <= 0 or (frame_length & (frame_length - 1)) != 0:
            raise ValueError("frame_length must be a positive power of 2 (e.g. 1024, 2048)")
        if not 0 < hop_length <= frame_length:
            raise ValueError("require 0 < hop_length <= frame_length")

        self.frame_length = frame_length
        self.hop_length = hop_length
        self.radix2_exp = frame_length.bit_length() - 1
        self.num_bins = frame_length // 2 + 1

        self._sample_rate: int | None = None
        self._bft: af.BFT | None = None
        self._spectral: af.Spectral | None = None

        self._init_audioflux(sample_rate)
        self.reset()

    def _init_audioflux(self, sample_rate: int) -> None:
        self._sample_rate = int(sample_rate)
        self._bft = af.BFT(
            num=self.num_bins,
            samplate=self._sample_rate,
            radix2_exp=self.radix2_exp,
            slide_length=self.hop_length,
            data_type=SpectralDataType.MAG,
            scale_type=SpectralFilterBankScaleType.LINEAR,
        )
        self._spectral = af.Spectral(
            num=self._bft.num,
            fre_band_arr=self._bft.get_fre_band_arr(),
        )

    def reset(self) -> None:
        """Discard buffered samples after a discontinuity or before a new stream."""
        self._pending = np.empty(0, dtype=np.float32)

    def process(
        self,
        samples: np.ndarray,
        sample_rate: int | None = None,
    ) -> np.ndarray:
        """Return a 1D float32 array of spectral flatness values for each complete frame."""
        if sample_rate is not None and sample_rate != self._sample_rate:
            self._init_audioflux(sample_rate)

        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError("samples must be a one-dimensional mono array")

        self._pending = np.concatenate((self._pending, samples))
        if len(self._pending) < self.frame_length:
            return np.empty(0, dtype=np.float32)

        spec_arr = self._bft.bft(np.ascontiguousarray(self._pending, dtype=np.float32))
        spec_mag = np.ascontiguousarray(np.abs(spec_arr), dtype=np.float32)
        n_frames = spec_mag.shape[-1]

        self._spectral.set_time_length(n_frames)
        flatness_arr = np.asarray(self._spectral.flatness(spec_mag), dtype=np.float32)

        consumed = n_frames * self.hop_length
        self._pending = self._pending[consumed:].copy()
        return flatness_arr