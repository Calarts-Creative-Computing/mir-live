"""Optional PyQtGraph display of any features, running separately from audio and analysis.

main.py sends one dict per block, {name: values}. each name gets its own panel the
first time it appears, in dict order, all sharing one scrolling time axis:
    1d values (one number per frame, e.g. rms) -> line
    2d values (frames x bins, e.g. mel, chroma) -> heatmap
"""

from collections import deque
import importlib.util
import multiprocessing as mp
from queue import Empty, Full
import signal

import numpy as np

#line colours
_COLOURS = ("#2878b5", "#d9534f", "#5cb85c", "#f0ad4e", "#8e6bbf", "#17a2b8")


class FeaturePlot:
    """Send timestamped feature results to a separate GUI process without waiting.

    options maps a feature name to display settings:
        {"db": True}         show a heatmap in decibels (for power, e.g. mel)
        {"labels": (...)}    name each heatmap row (e.g. chroma pitch classes)
    """

    def __init__(self, options: dict | None = None, history_seconds: float = 10.0):
        if any(importlib.util.find_spec(name) is None for name in ("pyqtgraph", "PySide6")):
            raise RuntimeError("--plot needs PyQtGraph and PySide6; run python -m pip install -r requirements.txt")
        #spawn gives qt its own main thread, including on macOS
        context = mp.get_context("spawn")
        self._updates = context.Queue(maxsize=32)
        self._status = context.Queue(maxsize=1)
        self._stop = context.Event()
        self._closed = False
        self.dropped_updates = 0
        self._process = context.Process(
            target=_run_plot,
            args=(self._updates, self._status, self._stop, options or {}, history_seconds),
            daemon=True,
        )
        try:
            self._process.start()
            state, message = self._status.get(timeout=15)
            if state != "ready":
                raise RuntimeError(f"Could not open feature plot: {message}")
        except Empty:
            self.close()
            raise RuntimeError("Could not start the Qt plot window; check that a graphical desktop is available") from None
        except BaseException:
            self.close()
            raise

    @property
    def is_open(self) -> bool:
        return not self._closed and self._process.is_alive()

    def update(self, current_time: float, hop_seconds: float, features: dict) -> None:
        """Queue the new frames of each feature; the newest frame ends at current_time."""
        #float32 arrays keep the batch small to send; empty arrays still create their panel
        features = {name: np.asarray(values, dtype=np.float32) for name, values in features.items()}
        self._send(("frames", current_time, hop_seconds, features))

    def mark_gap(self, time: float) -> None:
        """Break every panel at time, so lines and heatmaps never join across lost audio."""
        self._send(("gap", time))

    def _send(self, message) -> None:
        if not self.is_open:
            return
        try:
            self._updates.put_nowait(message)
        except Full:
            #keep audio moving don't wait for giu
            self.dropped_updates += 1
            try:
                self._updates.get_nowait()
                self._updates.put_nowait(message)
            except (Empty, Full):
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        if self._process.pid is not None:
            self._process.join(timeout=2)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=2)
        #don't wait for unread queue data after gui exit
        for queue in (self._updates, self._status):
            queue.cancel_join_thread()
            queue.close()


class _LinePanel:
    """One value per frame, drawn as a line that rescales to the visible history."""

    def __init__(self, pg, plot, colour):
        self.plot = plot
        self._times = deque()
        self._values = deque()
        self._y_range = None
        self._dirty = False
        plot.getAxis("left").enableAutoSIPrefix(False)
        #leave break if value NaN
        self.curve = plot.plot(pen=pg.mkPen(colour, width=1), connect="finite")

    def append(self, times, values) -> None:
        self._times.extend(times)
        self._values.extend(values)
        self._dirty = True

    def mark_gap(self, time) -> None:
        self.append([time], [np.nan])

    def refresh(self, left: float) -> None:
        while self._times and self._times[0] < left:
            self._times.popleft()
            self._values.popleft()
            self._dirty = True
        if not self._dirty:
            return
        self._dirty = False
        values = np.asarray(self._values, dtype=np.float32)
        self.curve.setData(np.asarray(self._times), values)
        #fit vis history w 10% headroom starting at 0 unless values go neg
        finite = values[np.isfinite(values)]
        low = min(float(finite.min()), 0.0) if finite.size else 0.0
        high = float(finite.max()) if finite.size else 0.0
        y_range = (low * 1.1, max(high * 1.1, low * 1.1 + 1e-6))
        if y_range != self._y_range:
            self._y_range = y_range
            self.plot.setYRange(*y_range, padding=0)


class _HeatmapPanel:
    """One row of bins per frame, drawn as a scrolling image (time across, bins up)."""

    def __init__(self, pg, plot, bins: int, db: bool = False, labels=None):
        self.plot = plot
        self._bins = bins
        self._db = db
        self._times = deque()
        self._rows = deque()
        self._hop_seconds = 0.0
        self._dirty = False
        self.image = pg.ImageItem()
        self.image.setColorMap(pg.colormap.get("viridis"))
        plot.addItem(self.image)
        plot.setYRange(0, bins, padding=0)
        if labels:
            #label in middle of row
            plot.getAxis("left").setTicks([[(i + 0.5, label) for i, label in enumerate(labels)]])

    def append(self, times, rows, hop_seconds) -> None:
        if self._db:
            #power too big range so log10 db values instead
            rows = 10 * np.log10(np.maximum(rows, 1e-10))
        self._times.extend(times)
        self._rows.extend(rows)
        self._hop_seconds = hop_seconds
        self._dirty = True

    def mark_gap(self, time) -> None:
        #NaN row is blank column
        self.append([time], np.full((1, self._bins), np.nan, dtype=np.float32), self._hop_seconds)

    def refresh(self, left: float) -> None:
        while self._times and self._times[0] < left:
            self._times.popleft()
            self._rows.popleft()
            self._dirty = True
        if not self._dirty:
            return
        self._dirty = False
        if not self._rows or self._hop_seconds <= 0:
            self.image.clear()
            return
        #each row in column of hop width, missing frames stay blank
        times = np.asarray(self._times)
        rows = np.asarray(self._rows, dtype=np.float32)
        start = times[0]
        columns = np.rint((times - start) / self._hop_seconds).astype(int)
        data = np.full((columns[-1] + 1, self._bins), np.nan, dtype=np.float32)
        data[columns] = rows
        #check gap is real
        real = ~np.isnan(rows).all(axis=1)
        data[columns[real]] = rows[real]
        finite = data[np.isfinite(data)]
        if finite.size:
            #trim db range to 80
            high = float(finite.max())
            low = high - 80.0 if self._db else float(finite.min())
            levels = (low, high if high > low else low + 1e-6)
        else:
            levels = (0.0, 1.0)
        #each column fills one hop of time, ending at its frame time
        #imageitem reads data as [x, y], which is already frames x bins
        self.image.setImage(data, levels=levels, autoLevels=False)
        self.image.setRect(start - self._hop_seconds, 0, len(data) * self._hop_seconds, self._bins)


class _FeaturePlotView:
    """Own the qt widgets and recent history for every panel in the gui process."""

    def __init__(self, options: dict | None = None, history_seconds: float = 10.0):
        import pyqtgraph as pg

        self._pg = pg
        self._options = options or {}
        self._history_seconds = history_seconds
        self._current_time = 0.0
        self.panels = {}
        self.widget = pg.GraphicsLayoutWidget()
        self.widget.setBackground("w")
        self.widget.setWindowTitle("Live features — PyQtGraph")
        self.widget.resize(1000, 300)

    def _add_panel(self, name: str, values: np.ndarray):
        pg = self._pg
        row = len(self.panels)
        plot = self.widget.addPlot(row=row, col=0, title=name)
        plot.showGrid(x=True, y=True, alpha=0.2)
        plot.setMouseEnabled(x=False, y=False)
        #same axis width so everltyhing lines up
        plot.getAxis("left").setWidth(60)
        if self.panels:
            #use first panel time axis and keep time label on bottom panel only
            first = next(iter(self.panels.values()))
            plot.setXLink(first.plot)
            list(self.panels.values())[-1].plot.getAxis("bottom").showLabel(False)
        else:
            plot.setXRange(0, self._history_seconds, padding=0)
        plot.setLabel("bottom", "Audio time", units="s")

        options = self._options.get(name, {})
        if values.ndim == 1:
            panel = _LinePanel(pg, plot, _COLOURS[row % len(_COLOURS)])
        else:
            panel = _HeatmapPanel(pg, plot, values.shape[1], options.get("db", False), options.get("labels"))
            #double height for heatmaps
            self.widget.ci.layout.setRowStretchFactor(row, 2)
        self.panels[name] = panel
        #panels grow window up to max
        self.widget.resize(1000, min(120 + 180 * len(self.panels), 1000))
        return panel

    def append(self, current_time: float, hop_seconds: float, features: dict) -> None:
        for name, values in features.items():
            values = np.asarray(values, dtype=np.float32)
            panel = self.panels.get(name) or self._add_panel(name, values)
            if len(values) == 0:
                continue
            #frames finish one hop apart, newest at current_time
            times = current_time - hop_seconds * np.arange(len(values) - 1, -1, -1)
            if isinstance(panel, _HeatmapPanel):
                panel.append(times, values, hop_seconds)
            else:
                panel.append(times, values)
        self._current_time = max(self._current_time, current_time)

    def mark_gap(self, time: float) -> None:
        for panel in self.panels.values():
            panel.mark_gap(time)
        self._current_time = max(self._current_time, time)

    def handle(self, message) -> None:
        kind, *args = message
        if kind == "frames":
            self.append(*args)
        elif kind == "gap":
            self.mark_gap(*args)

    def refresh(self) -> None:
        right = max(self._history_seconds, self._current_time)
        left = right - self._history_seconds
        for panel in self.panels.values():
            panel.refresh(left)
        #panels are x-linked, so moving the first moves them all
        if self.panels:
            next(iter(self.panels.values())).plot.setXRange(left, right, padding=0)


def _run_plot(updates, status, stop, options=None, history_seconds=10.0) -> None:
    """Qt's event loop draws on a timer; audio never calls gui drawing methods."""
    #audio process handles ctrl+c and asks for clean gui shutdown
    previous_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        #use the qt binding installed by proj requirements
        from PySide6 import QtCore, QtWidgets

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        view = _FeaturePlotView(options, history_seconds)
        view.widget.show()

        def refresh():
            if stop.is_set():
                app.quit()
                return
            #bound the work per tick for responsiveness
            for _ in range(32):
                try:
                    view.handle(updates.get_nowait())
                except Empty:
                    break
            view.refresh()

        timer = QtCore.QTimer()
        timer.timeout.connect(refresh)
        timer.start(17)  #about 60 display updates per second
        app.processEvents()
        status.put(("ready", None))
        app.exec()
        timer.stop()
        view.widget.close()
    except Exception as error:
        try:
            status.put_nowait(("error", str(error)))
        except Full:
            pass
    finally:
        signal.signal(signal.SIGINT, previous_sigint)
