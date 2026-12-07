import numpy as np

from rppg.methods.pos import POS
from rppg.session import MeasurementSession
from tests.test_pipeline import PULSE_RGB, pulse


class IntermittentTracker:
    face = np.array([25, 20, 50, 60])
    face_count = 1
    missed = 0
    timestamp = 0.0

    def update(self, frame):
        return not self.missed

    def skin_rgb(self, frame):
        baseline = np.array([170.0, 120.0, 100.0])
        rgb = baseline * (1 + 0.004 * PULSE_RGB * pulse(self.timestamp, 72.0))
        return rgb, np.tile(rgb, (3, 1))


def test_short_detector_gap_preserves_window_but_long_gap_restarts_it():
    session = MeasurementSession(POS())
    session.tracker = IntermittentTracker()
    frame = np.full((100, 100, 3), 127, dtype=np.uint8)

    def push(index, detected=True):
        frame[0, 0, 0] = index % 256
        session.tracker.timestamp = index / 30
        session.tracker.missed = int(not detected)
        return session.add_frame(frame, session.tracker.timestamp)

    for index in range(330):
        result = push(index)
    assert result.state == "ready"

    for index in range(330, 333):
        result = push(index, detected=False)
        assert result.state == "no_face"
        assert result.bpm is None
    assert push(333).state == "ready"

    for index in range(334, 349):
        push(index, detected=False)
    result = push(349)
    assert result.state == "collecting"
    assert result.bpm is None
    assert result.seconds == 0


def test_low_fps_recovers_only_after_a_fresh_window():
    session = MeasurementSession(POS())
    session.tracker = IntermittentTracker()
    frame = np.full((100, 100, 3), 127, dtype=np.uint8)

    def push(t):
        frame[0, 0, 0] = int(round(1000 * t)) % 256
        session.tracker.timestamp = t
        return session.add_frame(frame, t)

    for t in range(6):
        result = push(float(t))
    assert result.state == "low_fps"
    assert result.bpm is None
    for t in np.arange(5 + 1 / 30, 15, 1 / 30):
        result = push(t)
        assert result.bpm is None
    for t in np.arange(15, 19, 1 / 30):
        result = push(t)
    assert result.state == "ready"
    assert abs(result.bpm - 72) < 1


def test_second_face_invalidates_completed_window_and_hides_box():
    session = MeasurementSession(POS())
    session.tracker = IntermittentTracker()
    frame = np.full((100, 100, 3), 127, dtype=np.uint8)
    for i in range(311):
        frame[0, 0, 0] = i % 256
        session.tracker.timestamp = i / 30
        result = session.add_frame(frame, i / 30)
    assert result.state == "ready"
    frame[0, 0, 0] = 55
    session.tracker.face_count = 2
    assert session.add_frame(frame, 311 / 30).state == "multiple_faces"
    assert session.face_box(frame) is None
    frame[0, 0, 0] = 56
    session.tracker.face_count = 1
    recovered = session.add_frame(frame, 312 / 30)
    assert recovered.state == "collecting"
    assert recovered.seconds == 0


def test_static_face_never_produces_a_pulse():
    session = MeasurementSession(POS())
    session.tracker = IntermittentTracker()  # fixed colours at t = 0
    frame = np.full((100, 100, 3), 127, dtype=np.uint8)
    for i in range(530):
        result = session.add_frame(frame, i / 30)
        assert result.bpm is None
    assert result.state == "frozen"
    frame[0, 0, 0] = 1
    assert session.add_frame(frame, 530 / 30).state == "collecting"


def test_repeated_frames_do_not_inflate_camera_cadence():
    session = MeasurementSession(POS())
    session.tracker = IntermittentTracker()
    frame = np.full((100, 100, 3), 127, dtype=np.uint8)
    for i in range(330):
        frame[0, 0, 0] = (i // 5) % 256  # 30 timestamps/s, six distinct images/s
        result = session.add_frame(frame, i / 30)
        assert result.bpm is None
    assert result.state == "low_fps"


def test_repeated_occlusion_never_redisplays_live_measurement():
    session = MeasurementSession(POS())
    session.tracker = IntermittentTracker()
    frame = np.full((100, 100, 3), 127, dtype=np.uint8)
    for i in range(330):
        frame[0, 0, 0] = i % 256
        session.tracker.timestamp = i / 30
        result = session.add_frame(frame, i / 30)
    assert result.state == "ready"
    session.tracker.missed = 1
    frame.fill(126)
    for i in range(330, 350):
        result = session.add_frame(frame, i / 30)
        assert result.state == "no_face"
        assert result.bpm is None
    assert not session.samples


def test_cross_checked_updates_expire_without_a_new_trusted_reading(monkeypatch):
    from rppg import session as measurement

    session = MeasurementSession(POS())
    session.tracker = IntermittentTracker()
    frame = np.full((100, 100, 3), 127, dtype=np.uint8)

    def push(i):
        frame[0, 0, 0] = i % 256
        session.tracker.timestamp = i / 30
        return session.add_frame(frame, i / 30)

    for i in range(330):
        result = push(i)
    assert result.state == "ready"
    anchor, _ = session.trusted_reading

    monkeypatch.setattr(measurement, "_consistent_pulse", lambda *args: False)
    monkeypatch.setattr(measurement, "regional_pulse", lambda *args: None)
    monkeypatch.setattr(measurement, "_cross_check", lambda *args: 72.0)
    updates = []
    for i in range(330, 600):
        result = push(i)
        if result.state == "ready" and result.sampled_at == i / 30:
            updates.append(result.sampled_at)
    assert updates
    assert max(updates) <= anchor + measurement.CONSISTENCY_SECONDS
    assert result.state == "weak_signal"
