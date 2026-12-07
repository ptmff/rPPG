"""Integration checks with the published, 21-second VitalLens sample_video_2.mp4."""
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from eval import video_frames
from rppg.methods.pos import POS
from rppg.session import MeasurementSession

DEFAULT_CLIP = Path(__file__).resolve().parents[1] / "web" / "sample_video_2.mp4"
CLIP = Path(os.environ.get("RPPG_TEST_CLIP", DEFAULT_CLIP))
pytestmark = pytest.mark.skipif(not CLIP.is_file(), reason="Set RPPG_TEST_CLIP to VitalLens sample_video_2.mp4")


@pytest.mark.parametrize(("condition", "expected"), [
    ("original", "ready"), ("half_light", "ready"), ("gentle_motion", "ready"), ("15fps", "ready"),
    ("dark", "lighting"), ("strong_motion", "motion"), ("slow", "low_fps"),
    ("frozen", "frozen"), ("two_faces", "multiple_faces"),
])
def test_public_recording_under_capture_conditions(condition, expected):
    session = MeasurementSession(POS())
    states = set()
    readings = []
    first_frame = None
    for i, (fps, image) in enumerate(video_frames(str(CLIP))):
        if (condition == "slow" and i % 4) or (condition == "15fps" and i % 2):
            continue
        t = i / fps
        h, w = image.shape[:2]
        frame = cv2.resize(image, (320, round(320 * h / w)), interpolation=cv2.INTER_AREA)
        if condition == "frozen":
            if first_frame is None:
                first_frame = frame
            frame = first_frame
        elif condition == "two_faces":
            half = cv2.resize(frame, (160, frame.shape[0] // 2), interpolation=cv2.INTER_AREA)
            frame = np.hstack((half, half))
        elif condition in {"half_light", "dark"}:
            frame = cv2.convertScaleAbs(frame, alpha=0.55 if condition == "half_light" else 0.12)
        elif condition in {"gentle_motion", "strong_motion"}:
            amplitude, speed = (8, 1.35) if condition == "gentle_motion" else (32, 4)
            dx = round(amplitude * np.sin(speed * t))
            frame = cv2.warpAffine(frame, np.float32([[1, 0, dx], [0, 1, 0]]),
                                   frame.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
        result = session.add_frame(frame, t)
        states.add(result.state)
        if result.state == "ready" and result.sampled_at == t:
            readings.append(result.bpm)
    assert expected in states
    if expected == "ready":
        # The contact PPG on this particular recording is near 60 bpm.
        assert len(readings) >= 5
        assert all(54 <= bpm <= 68 for bpm in readings)
    else:
        assert not readings
