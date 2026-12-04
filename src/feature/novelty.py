"""Streaming spectral novelty extraction using audioFlux.

Novelty measures how much new energy appeared in the spectrum since the
previous analysis frame:

    novelty(t) = sum over k of max(s_k(t) - s_k(t - 1), 0)

s_k(t) is the magnitude of frequency bin k in frame t. Only increases count,
so a new sound (a hit, a glitch, a note starting) gives a peak and a sound that
stops does not. A steady tone stays near 0, however loud it is. Steady noise
does not, because its spectrum keeps changing from frame to frame. The value is
not normalized: the same audio twice as loud gives twice the novelty.

audioFlux reference:
https://audioflux.top/feature/spectral.html#audioflux.Spectral.novelty
"""

import audioflux as af
import numpy as np
from audioflux.type import SpectralDataType, SpectralFilterBankScaleType, WindowType


class NoveltyExtractor:
    """Extract spectral novelty from complete frames across incoming mono blocks.

    Use it like RMSExtractor: create it once, call process() with each block,
    and call reset() after a discontinuity. It also remembers the spectrum of
    the last frame, because each frame is compared with the one before it.
    The first frame of a stream, or after reset(), is reported as 0.
    """

    def __init__(self, sample_rate: int, frame_length: int = 2048, hop_length: int = 512):
        # audioFlux's BFT takes its frame size as a power of two (2 ** radix2_exp).
        # Sizes below 4 are rejected: BFT returns no frames for 2 and crashes for 1.
        if frame_length < 4 or frame_length & (frame_length - 1):
            raise ValueError("frame_length must be a power of two, at least 4 (e.g. 1024 or 2048)")
        # Same hop rule as RMSExtractor: a hop that leaves no gaps between frames.
        if not 0 < hop_length <= frame_length:
            raise ValueError("require 0 < hop_length <= frame_length")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self.sample_rate = sample_rate
        self.frame_length = frame_length
        self.hop_length = hop_length

        # A linear filter bank with frame_length // 2 + 1 bands keeps every FFT
        # bin as it is, from 0 Hz up to half the sample rate. audioFlux calls
        # the hop "slide_length" and the sample rate "samplate". A Hann window
        # tapers frame edges, the usual choice before an FFT.
        # The sample rate only names the bins in Hz. Novelty adds up all bins,
        # so the values themselves do not depend on it.
        self._bft = af.BFT(
            num=frame_length // 2 + 1,
            radix2_exp=frame_length.bit_length() - 1,
            samplate=sample_rate,
            slide_length=hop_length,
            window_type=WindowType.HANN,
            data_type=SpectralDataType.MAG,
            scale_type=SpectralFilterBankScaleType.LINEAR,
        )

        # Create the audioFlux objects once and reuse them. The number of time
        # frames changes from call to call, so it is set inside process().
        self._spectral = af.Spectral(
            num=self._bft.num,
            fre_band_arr=self._bft.get_fre_band_arr(),
        )
        self.reset()

    def reset(self) -> None:
        """Discard buffered samples and the remembered spectrum after a gap or before a new stream."""
        # Dropped audio leaves a gap. Clearing the saved samples prevents a frame
        # from joining audio from before and after it. Forgetting the previous
        # spectrum prevents the first frame after the gap from being compared
        # with audio from before it; that frame is reported as 0 instead.
        # Call before a new stream or when block.discontinuity is True in main.py.
        self._pending = np.empty(0, dtype=np.float32)
        self._previous: np.ndarray | None = None

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Return one novelty value per new complete frame, or an empty array.

        Retain overlap, any incomplete frame, and the last spectrum for the next
        call. Call reset() when input is discontinuous so frames are never
        compared across missing audio.
        """
        # 1. Represent incoming audio as a one-dimensional array of 32-bit
        # floats for audioFlux. Stereo must be mixed to mono before this step.
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError("samples must be a one-dimensional mono array")

        # 2. Append new samples to the history retained from the previous call.
        # Wait for a full frame instead of adding zeros that would alter its spectrum.
        self._pending = np.concatenate((self._pending, samples))
        if len(self._pending) < self.frame_length:
            return np.empty(0, dtype=np.float32)

        # 3. Take the magnitude spectrum of every complete frame in the buffer.
        # bft() returns complex numbers; np.abs keeps their size and drops the
        # phase. Shape: (frequency bins, new frames), with frames in time order.
        spectrum = np.abs(self._bft.bft(self._pending))
        n_frames = spectrum.shape[1]

        # 4. Put the last frame of the previous call in front, so the first new
        # frame has something to be compared with. Spectral.novelty always
        # returns 0 for the first column it is given. Without a previous frame
        # (start of a stream, or after reset) that 0 is the result for the first
        # new frame. With one, it belongs to the frame we added and is dropped.
        if self._previous is None:
            history = spectrum
        else:
            history = np.concatenate((self._previous, spectrum), axis=1)

        # 5. Tell audioFlux how many frames this call holds, then compare each
        # frame with the one before: subtract bin by bin, keep the increases,
        # and add them up. audioFlux's defaults select this method (SUB, VALUE).
        self._spectral.set_time_length(history.shape[1])
        novelty_values = self._spectral.novelty(np.ascontiguousarray(history, dtype=np.float32))
        if self._previous is not None:
            novelty_values = novelty_values[1:]

        # 6. Remember the newest spectrum for the next call, then advance to the
        # next frame start exactly as RMSExtractor does: drop only the samples
        # consumed by the frames just analysed, keeping overlap and any tail.
        # copy() keeps just what is needed without holding the full old arrays.
        self._previous = spectrum[:, -1:].copy()
        self._pending = self._pending[n_frames * self.hop_length:].copy()
        return np.asarray(novelty_values, dtype=np.float32)
