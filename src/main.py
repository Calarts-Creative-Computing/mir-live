#Stream audio and extract features
#Defaults to the system's input device.
#Current features implemented:
#RMS
#Mel Spectrogram
#Chroma CQT
#Spectral Centroid
#Onsets
#Spectral Flatness
#Novelty
#OSC send for all features
#01Dec2026

import argparse
from contextlib import ExitStack
import math
import sys

import sounddevice as sd
from .audio_input import FileInput, MicrophoneInput
from .feature.rms import RMSExtractor
from .feature.spectral_centroid import SpectralCentroidExtractor
from .feature.mel_spectrogram import MelExtractor
from .feature.chroma_cqt import ChromaExtractor
from .feature.Onset import OnsetDetector
from .feature.spectral_flatness import SpectralFlatnessExtractor
from .feature.novelty import NoveltyExtractor
from .osc_send import OSC_Sender

_printing_enabled = True


def set_terminal_printing(enabled: bool) -> None:
    """Enable or disable calls to terminal_print (enabled by default)."""
    global _printing_enabled
    _printing_enabled = enabled


def terminal_print(*args, **kwargs) -> None:
    """Print when enabled, accepting the same arguments as built-in print."""
    if _printing_enabled:
        print(*args, **kwargs)

def print_features(rms_values, mel_values, chroma_values, onset_strength, onsets_in_window,
                   centroid_values, flatness_values, mel_extractor, chroma_extractor,
                   novelty_values) -> None:
    #print newest value per feature
    terminal_print(f"RMS={rms_values[-1]:.5f}", flush=True)
    terminal_print(f"Mel peak={mel_extractor.band_frequencies[mel_values[-1].argmax()]:.0f} Hz", flush=True)
    #chroma needs longer window so it has no frames for the first sec or so
    if chroma_values.size:
        terminal_print(f"Chroma peak={chroma_extractor.PITCH_CLASSES[chroma_values[-1].argmax()]}", flush=True)
    if onset_strength.size:
        terminal_print(f"Onset strength={onset_strength[-1]:.5f} (onsets={onsets_in_window})", flush=True)
    terminal_print(f"Centroid={centroid_values[-1]:.1f} Hz", flush=True)
    if flatness_values.size:
        terminal_print(f"Flatness={flatness_values[-1]:.5f}", flush=True)
    if novelty_values.size:
        terminal_print(f"Novelty={novelty_values[-1]:.2f}", flush=True)

def send_features(osc_send, rms_values, mel_values, chroma_values, onset_strength,
                  centroid_values, flatness_values, mel_extractor, novelty_values) -> None:
    #send evert feature over OSC
    #called every block so size check for all
    if rms_values.size:
        osc_send.send_message("/rms", float(rms_values[-1]))
    if mel_values.size:
        osc_send.send_message("/mel", float(mel_extractor.band_frequencies[mel_values[-1].argmax()]))
    if chroma_values.size:
        osc_send.send_message("/chroma", float(chroma_values[-1].argmax()))
    if onset_strength.size:
        osc_send.send_message("/onset", float(onset_strength[-1]))
    if centroid_values.size:
        osc_send.send_message("/centroid", float(centroid_values[-1]))
    if flatness_values.size:
        osc_send.send_message("/flatness", float(flatness_values[-1]))
    if novelty_values.size:
        osc_send.send_message("/novelty", float(novelty_values[-1]))

def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def positive_seconds(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return number


def device_id(value: str) -> int | str:
    return int(value) if value.isdecimal() else value


def main() -> int:
    # Read command-line options: choose a file or microphone as the audio source.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", help="File name under sample_audio (otherwise use microphone)")
    parser.add_argument("--list-devices", action="store_true", help="List audio devices and exit")
    parser.add_argument("--device", type=device_id, help="Microphone device ID or name")
    parser.add_argument("--address", default="127.0.0.1", help="OSC send address, default is localhost")
    parser.add_argument("--port", type=positive_int, default=9001, help="OSC receiver port, default is 9001")
    parser.add_argument("--osc", action=argparse.BooleanOptionalAction, default=True, help="OSC send mode, default is True")

    # Optional file playback and live RMS display.
    parser.add_argument("--output-device", type=device_id, help="File playback output device ID or name (default: system output)")
    parser.add_argument("--no-playback", action="store_true", help="Analyze a file silently instead of playing it")
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=False,
                        help="Show a live PyQtGraph window of all features (default: off; --no-plot disables it)")

    # Input settings control how audio arrives; frame and hop sizes control analysis.
    parser.add_argument("--sample-rate", type=positive_int, help="Microphone rate in Hz (default: device native rate)")
    parser.add_argument("--channels", type=positive_int, default=1, help="Microphone channels to average to mono (default: 1)")
    parser.add_argument("--block-size", type=positive_int, default=512, help="Samples per input block (default: 512)")

    parser.add_argument("--frame-length", type=positive_int, default=2048, help="Samples per RMS analysis frame (default: 2048)")
    parser.add_argument("--hop-length", type=positive_int, default=512, help="Samples between RMS frames (default: 512)")

    # Run length and terminal output settings.
    parser.add_argument("--duration", type=positive_seconds, help="Stop after this many source seconds, at a block boundary")
    parser.add_argument("--quiet", action="store_true", help="Hide routine monitoring output (warnings and errors remain visible)")
    args = parser.parse_args()

    # Check for incompatible settings before opening audio devices.
    if args.hop_length > args.frame_length:
        parser.error("--hop-length must not exceed --frame-length")
    #check for frame length
    if args.frame_length & (args.frame_length - 1):
        parser.error("--frame-length must be power of 2 for melspec")
    if args.quiet:
        set_terminal_printing(False)
    if args.file and (args.device is not None or args.sample_rate is not None or args.channels != 1):
        parser.error("--device, --sample-rate and --channels are microphone options; files use their native rate and downmix to mono")
    if not args.file and (args.no_playback or args.output_device is not None):
        parser.error("--no-playback and --output-device are file options; use --file")
    if args.no_playback and args.output_device is not None:
        parser.error("--output-device cannot be combined with --no-playback")

    #create OSC sender, unless flag is False
    osc_send = OSC_Sender(args.address, args.port) if args.osc else None

    # Printed summary when streaming stops
    source = None
    received = 0
    discontinuities = 0
    playback_underflows = 0

    try:
        # Device listing is a separate command; no audio stream is started.
        if args.list_devices:
            devices = sd.query_devices()
            if not devices:
                print("No audio devices found. Check audio permissions and connected devices.", file=sys.stderr)
                return 1
            print(devices)
            return 0

        # Select the source. Playback supplies the file's clock when enabled.
        play_file = bool(args.file) and not args.no_playback
        source = FileInput(args.file, args.block_size, realtime=not play_file) if args.file else MicrophoneInput(
            device=args.device, sample_rate=args.sample_rate,
            block_size=args.block_size, channels=args.channels,
        )

        # Close the audio streams and plot automatically on exit or error.
        with ExitStack() as resources:
            # Open the optional plot before audio starts.
            feature_plot = None
            if args.plot:
                from .feature_plot import FeaturePlot

                #show mel in db
                #label chroma rows with pitch classes
                feature_plot = FeaturePlot(options={
                    "Mel spectrogram": {"db": True},
                    "Chroma": {"labels": ChromaExtractor.PITCH_CLASSES},
                })
                resources.callback(feature_plot.close)

            label = str(source.path) if isinstance(source, FileInput) else "microphone"
            terminal_print(f"Input: {label}. Press Ctrl+C to stop.", flush=True)

            #create all extractors in same pattern so things are neater
            rms_extractor = None
            centroid_extractor = None
            mel_extractor = None
            chroma_extractor = None
            onset_detector = None
            flatness_extractor = None
            novelty_extractor = None

            onsets_in_window = 0
            next_report_seconds = 0.0
            playback = None

            # Read successive blocks from the selected audio source.
            blocks = source.blocks()
            resources.callback(blocks.close)

            for block in blocks:
                #create all extractors in one place
                if rms_extractor is None:
                    rms_extractor = RMSExtractor(args.frame_length, args.hop_length)
                    centroid_extractor = SpectralCentroidExtractor(block.sample_rate, args.frame_length, args.hop_length)
                    mel_extractor = MelExtractor(block.sample_rate, args.frame_length, args.hop_length)
                    chroma_extractor = ChromaExtractor(block.sample_rate, args.hop_length)
                    onset_detector = OnsetDetector(args.frame_length, args.hop_length, block.sample_rate)
                    flatness_extractor = SpectralFlatnessExtractor(frame_length=args.frame_length, hop_length=args.hop_length,sample_rate=block.sample_rate)
                    novelty_extractor = NoveltyExtractor(block.sample_rate, args.frame_length, args.hop_length)

                # File playback only: write the same mono samples that RMS analyzes.
                # Blocking output writes supply the clock, so FileInput does not sleep.
                # Microphone input is never routed to the speakers.
                if play_file:
                    if playback is None:
                        playback = resources.enter_context(sd.OutputStream(
                            samplerate=block.sample_rate, channels=1, dtype="float32",
                            device=args.output_device, blocksize=args.block_size, latency="high",
                        ))
                    if playback.write(block.samples):
                        playback_underflows += 1
                        if playback_underflows == 1:
                            print("Warning: playback underflow; audio output may have a gap.", file=sys.stderr)

                # Count received samples and reset analysis history if audio was lost.
                received += len(block.samples)
                discontinuities += int(block.discontinuity)
                if block.discontinuity:
                    rms_extractor.reset()
                    mel_extractor.reset()
                    chroma_extractor.reset()
                    onset_detector.reset()
                    flatness_extractor.reset()
                    novelty_extractor.reset()

                    centroid_extractor.reset()
                    #break every plot panel where audio was lost
                    if feature_plot is not None:
                        feature_plot.mark_gap(block.time_seconds)
                    print("Warning: input discontinuity; RMS analysis history reset.", file=sys.stderr)

                # Extract RMS for every new complete frame, keeping any overlap.
                rms_values = rms_extractor.process(block.samples)
                #extract mel values
                mel_values = mel_extractor.process(block.samples)
                #extract chroma values
                chroma_values = chroma_extractor.process(block.samples)
                # extract onset strength and flags
                onset_strength, onset_flags = onset_detector.process(block.samples, block.sample_rate)
                flatness_values = flatness_extractor.process(block.samples, block.sample_rate)
                onsets_in_window += int(onset_flags.sum())
                centroid_values = centroid_extractor.process(block.samples)
                #extract novelty: new spectral energy since the previous frame
                novelty_values = novelty_extractor.process(block.samples)

                #ADD NEW FEATURES TO PLOT HERE!!!
                if feature_plot is not None:
                    feature_plot.update(block.end_seconds, args.hop_length / block.sample_rate, {
                        "RMS": rms_values,
                        "Spectral centroid (Hz)": centroid_values,
                        "Spectral flatness": flatness_values,
                        "Onset strength": onset_strength,
                        "Novelty": novelty_values,
                        "Mel spectrogram": mel_values,
                        "Chroma": chroma_values,
                    })
                    if not feature_plot.is_open:
                        break

                #send OSC every block
                if osc_send is not None:
                    send_features(osc_send, rms_values, mel_values, chroma_values, onset_strength, centroid_values, flatness_values, mel_extractor, novelty_values)

                #limit terminal updates to about twice per second as before
                if rms_values.size and block.end_seconds >= next_report_seconds:
                    print_features(rms_values, mel_values, chroma_values, onset_strength, onsets_in_window, centroid_values, flatness_values, mel_extractor, chroma_extractor, novelty_values)
                    #only restart the onset count once it's been printed
                    if onset_strength.size:
                        onsets_in_window = 0
                    next_report_seconds = block.end_seconds + 0.5

                #stop at a block boundary when the requested duration is reached
                if args.duration is not None and block.end_seconds >= args.duration:
                    break

    except KeyboardInterrupt:
        terminal_print("\nStopped.")
    except (OSError, ValueError, RuntimeError, sd.PortAudioError) as error:
        print(f"Audio/visual stream error: {error}", file=sys.stderr)
        if not args.file:
            print("Try --list-devices and --device ID; on macOS allow microphone access for your terminal or IDE.", file=sys.stderr)
        elif not args.no_playback:
            print("Check the output device and its supported sample rates, or use --no-playback for silent analysis.", file=sys.stderr)
        return 1

    # Report sample totals and any capture or playback problems.
    if received:
        terminal_print(f"Received {received} mono samples; discontinuities={discontinuities}.")
    if isinstance(source, MicrophoneInput):
        terminal_print(f"Queue drops={source.dropped_blocks}; hardware input overflows={source.input_overflows}.")
    if args.file and not args.no_playback:
        terminal_print(f"Playback underflows={playback_underflows}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
