"""Camera-independent measurement state for a single video stream."""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from . import signal
from .face import FaceTracker
from .methods.chrom import CHROM
from .methods.pos import regional_pulse

WINDOW_SECONDS = 10.0
RECOVERY_SECONDS = 16.0
UPDATE_SECONDS = 1.0
NEURAL_UPDATE_SECONDS = 2.0
NEURAL_MAX_AGE = 5.0
MAX_FRAME_GAP = 0.6
MAX_SIGNAL_GAP = 0.25
MIN_FPS = 12.0
MIN_SNR_DB = 1.0
CONSISTENCY_SECONDS = 6.0
MIN_SUBWINDOW_SNR_DB = -2.0
MAX_SUBWINDOW_DIFFERENCE_BPM = 8.0
MIN_FACE_WIDTH = 32


@dataclass(frozen=True)
class Measurement:
    state: str
    seconds: float = 0.0
    bpm: float | None = None
    quality: str | None = None
    sampled_at: float | None = None
    window_seconds: float = WINDOW_SECONDS


def _consistent_pulse(bvp, fs, bpm):
    length = round(CONSISTENCY_SECONDS * fs)
    for segment in (bvp[:length], bvp[-length:]):
        sub_bpm, sub_snr, _, _ = signal.estimate_hr(segment, fs)
        if not (abs(sub_bpm - bpm) <= MAX_SUBWINDOW_DIFFERENCE_BPM
                and sub_snr >= MIN_SUBWINDOW_SNR_DB):
            return False
    return True


def _regional_confirmation(method, times, regions, candidate, min_snr=-2.0):
    """Check a borderline aggregate against two separately measured areas of skin."""
    votes = 0
    for trace in np.asarray(regions).transpose(1, 0, 2):
        if not np.isfinite(trace).all():
            continue
        fs, bvp = method.bvp(times, trace)
        bpm, snr, _, _ = signal.estimate_hr(bvp, fs)
        if abs(bpm - candidate) <= 6.0 and snr >= min_snr:
            votes += 1
            if votes == 2:
                return True
    return False


def _cross_check(method, times, colors, regions, fs, pos_wave, bpm, snr):
    """Rescue borderline POS only if CHROM and separate skin regions support it."""
    if not np.isfinite(bpm) or snr < -3.0:
        return None
    _, chrom_wave = CHROM(fs=fs).trace(times, colors)
    chrom_bpm, chrom_snr, _, _ = signal.estimate_hr(chrom_wave, fs)
    if not np.isfinite(chrom_bpm) or abs(chrom_bpm - bpm) > 3 or chrom_snr < -3:
        return None
    middle = (bpm + chrom_bpm) / 2
    edges = []
    length = round(CONSISTENCY_SECONDS * fs)
    for part in (slice(0, length), slice(-length, None)):
        pos_hr, pos_snr, _, _ = signal.estimate_hr(pos_wave[part], fs)
        chrom_hr, chrom_snr, _, _ = signal.estimate_hr(chrom_wave[part], fs)
        if not (abs(pos_hr - chrom_hr) <= 4 and min(pos_snr, chrom_snr) >= -5):
            return None
        edges.append((pos_hr + chrom_hr) / 2)
    if (abs(edges[0] - edges[1]) > 16 or abs(np.mean(edges) - middle) > 4
            or max(abs(value - middle) for value in edges) > 10):
        return None
    return middle if _regional_confirmation(method, times, regions, middle, min_snr=-5.0) else None


class MeasurementSession:
    """Accept BGR frames with monotonically increasing timestamps in seconds."""

    def __init__(self, method, executor=None):
        self.method = method
        self.executor = executor
        self.pending = None
        self.generation = 0
        self.tracker = FaceTracker(mesh=False)
        self.recovery = method.needs == "rgb"
        self.buffer_seconds = RECOVERY_SECONDS if self.recovery else WINDOW_SECONDS
        self.samples = deque(maxlen=600)
        self.positions = deque(maxlen=64)
        self.frame_times = deque(maxlen=180)
        self.frame_size = None
        self.last_frame = None
        self.last_image = None
        self.last_changed_at = None
        self.last_skip = None
        self.last_estimate = None
        self.trusted_reading = None
        self.current = Measurement("collecting")

    def face_box(self, frame):
        if self.tracker.face_count != 1 or self.tracker.face is None or self.tracker.missed:
            return None
        height, width = frame.shape[:2]
        return (self.tracker.face[:4] / [width, height, width, height]).tolist()

    def cancel_pending(self):
        if self.pending is not None:
            self.pending[2].cancel()

    def _reset_signal(self, state):
        if not self.samples and self.current.state == state:
            return self.current
        self.generation += 1
        self.cancel_pending()
        self.samples.clear()
        self.last_estimate = None
        self.trusted_reading = None
        self.current = Measurement(state)
        return self.current

    def _skip_frame(self, state, timestamp):
        self.last_skip = state
        if self.samples and timestamp - self.samples[-1][0] <= MAX_SIGNAL_GAP:
            # Leave the window and any in-flight estimate intact, but report the poor frame.
            return Measurement(state, self.current.seconds, window_seconds=self.current.window_seconds)
        if state in {"no_face", "position"}:
            self.positions.clear()
        return self._reset_signal(state)

    def add_frame(self, frame, timestamp):
        if not np.isfinite(timestamp):
            raise ValueError("Non-finite frame timestamp")
        if self.last_frame is not None:
            gap = timestamp - self.last_frame
            if gap <= 0:
                raise ValueError("Frame timestamps must increase")
            if gap > MAX_FRAME_GAP:
                self.positions.clear()
                self._reset_signal("collecting")
        self.last_frame = timestamp
        # A camera can deliver fresh timestamps for repeated images in poor light.
        # Only distinct frames carry new colour samples.
        if self.last_image is not None and np.array_equal(frame, self.last_image):
            if self.last_skip:
                return self._skip_frame(self.last_skip, timestamp)
            if (self.tracker.face_count == 1 and not self.tracker.missed
                    and timestamp - self.last_changed_at > MAX_SIGNAL_GAP):
                self.frame_times.clear()
                return self._skip_frame("frozen", timestamp)
            return self.current
        self.last_skip = None
        self.last_image = frame.copy()
        self.last_changed_at = timestamp
        self.frame_times.append(timestamp)
        while len(self.frame_times) > 2 and self.frame_times[1] <= timestamp - 2:
            self.frame_times.popleft()
        elapsed = timestamp - self.frame_times[0]
        slow_camera = elapsed >= 1.9 and (len(self.frame_times) - 1) / elapsed < MIN_FPS

        if self.frame_size != frame.shape[:2]:
            if self.frame_size is not None:
                self.tracker = FaceTracker(mesh=False)
                self.positions.clear()
                self._reset_signal("collecting")
            self.frame_size = frame.shape[:2]
        self.tracker.update(frame)
        if self.tracker.face is None or self.tracker.missed:
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness = cv2.mean(grey)[0]
            state = "lighting" if brightness < 30 or brightness > 235 else "no_face"
            return self._skip_frame(state, timestamp)

        if self.tracker.face_count > 1:
            self.positions.clear()
            return self._reset_signal("multiple_faces")
        if slow_camera:
            self.positions.clear()
            return self._reset_signal("low_fps")

        x, y, width, height = self.tracker.face[:4]
        frame_height, frame_width = frame.shape[:2]
        if (width < MIN_FACE_WIDTH or x < 1 or y < 1
                or x + width >= frame_width - 1 or y + height >= frame_height - 1):
            return self._skip_frame("position", timestamp)

        rgb, regions = self.tracker.skin_rgb(frame)
        if rgb is None or float(np.mean(rgb)) < 30:
            return self._skip_frame("lighting", timestamp)

        center = np.array([x + width / 2, y + height / 2, width])
        self.positions.append((timestamp, center))
        while self.positions[0][0] < timestamp - 1.0:
            self.positions.popleft()
        if np.ptp([position for _, position in self.positions], axis=0).max() > width * 0.16:
            return self._skip_frame("motion", timestamp)

        sample = rgb if self.method.needs == "rgb" else self.tracker.crop(frame)
        if sample is None:
            return self._skip_frame("position", timestamp)
        if self.samples and timestamp - self.samples[-1][0] > MAX_SIGNAL_GAP:
            self._reset_signal("collecting")
        self.samples.append((timestamp, sample, regions if self.recovery else None))
        while len(self.samples) > 1 and self.samples[1][0] <= timestamp - self.buffer_seconds:
            self.samples.popleft()
        duration = timestamp - self.samples[0][0]
        if duration >= 2.0 and (len(self.samples) - 1) / duration < MIN_FPS:
            if self.current.state != "low_fps":
                self.generation += 1
                self.cancel_pending()
            self.last_estimate = None
            self.current = Measurement("low_fps")
            return self.current
        if duration < WINDOW_SECONDS - 0.04:
            self.current = Measurement("collecting", min(duration, WINDOW_SECONDS))
            return self.current
        if self.executor is not None:
            return self._update_neural(timestamp)
        if self.last_estimate is not None and timestamp - self.last_estimate < UPDATE_SECONDS:
            return self.current

        t, samples, regions = zip(*self.samples)
        t = np.asarray(t)
        start = max(0, int(np.searchsorted(t, timestamp - WINDOW_SECONDS, side="right")) - 1)
        colors = np.asarray(samples[start:])
        fs, bvp = self.method.bvp(t[start:], colors)
        bpm, snr, _, _ = signal.estimate_hr(bvp, fs)
        self.last_estimate = timestamp
        stable = np.isfinite(bpm) and snr >= -2.0 and _consistent_pulse(bvp, fs, bpm)
        confirmed = stable and (snr >= MIN_SNR_DB or (
            self.recovery and _regional_confirmation(self.method, t[start:], regions[start:], bpm)
        ))
        quality = "strong" if snr >= 3.0 else "usable"
        if confirmed:
            self.trusted_reading = (timestamp, bpm)
        elif (self.recovery and self.trusted_reading is not None
              and timestamp - self.trusted_reading[0] <= CONSISTENCY_SECONDS
              and abs(bpm - self.trusted_reading[1]) <= 12):
            # A corroborated update cannot renew its own reference indefinitely.
            alternate = _cross_check(self.method, t[start:], colors, regions[start:], fs, bvp, bpm, snr)
            if alternate is not None:
                bpm, quality, confirmed = alternate, "usable", True
        if confirmed:
            self.current = Measurement("ready", WINDOW_SECONDS, round(bpm, 1), quality, timestamp)
        elif self.recovery and duration < RECOVERY_SECONDS - 0.04:
            self.current = Measurement("refining", duration, window_seconds=RECOVERY_SECONDS)
        elif self.recovery:
            bpm = regional_pulse(self.method, t, np.asarray(regions))
            if bpm is None:
                self.current = Measurement("weak_signal", RECOVERY_SECONDS, window_seconds=RECOVERY_SECONDS)
            else:
                self.trusted_reading = (timestamp, bpm)
                self.current = Measurement("ready", RECOVERY_SECONDS, round(bpm, 1), "usable",
                                           timestamp, RECOVERY_SECONDS)
        else:
            self.current = Measurement("weak_signal", WINDOW_SECONDS)
        return self.current

    def _update_neural(self, timestamp):
        expired = self.current.sampled_at is not None and timestamp - self.current.sampled_at > NEURAL_MAX_AGE
        if expired or self.current.state not in {"ready", "weak_signal", "estimating"}:
            self.current = Measurement("estimating", WINDOW_SECONDS)
        if self.pending is not None:
            generation, sampled_at, future = self.pending
            if not future.done():
                return self.current
            self.pending = None
            if generation == self.generation:
                fs, bvp = future.result()
                bpm, snr, _, _ = signal.estimate_hr(bvp, fs)
                if (timestamp - sampled_at <= NEURAL_MAX_AGE and np.isfinite(bpm) and snr >= MIN_SNR_DB
                        and _consistent_pulse(bvp, fs, bpm)):
                    quality = "strong" if snr >= 3.0 else "usable"
                    self.current = Measurement("ready", WINDOW_SECONDS, round(bpm, 1), quality, sampled_at)
                else:
                    self.current = Measurement("weak_signal", WINDOW_SECONDS)

        if self.last_estimate is None or timestamp - self.last_estimate >= NEURAL_UPDATE_SECONDS:
            times, crops, _ = zip(*self.samples)
            future = self.executor.submit(self.method.bvp, np.asarray(times), np.asarray(crops))
            self.pending = (self.generation, timestamp, future)
            self.last_estimate = timestamp
        return self.current
