"""Measure the web backend on video and synchronized contact PPG.

Use a frame-aligned CSV with a ppg column and optional time in seconds, or native UBFC ground_truth.txt.
Use publicly available sample pairs or other data authorized for research.
"""
import argparse
from collections import Counter
import math
from itertools import islice
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from eval import load_ground_truth, video_frames
from rppg import signal
from rppg.methods.pos import POS
from rppg.session import MeasurementSession, WINDOW_SECONDS
from webapp import MAX_SIDE


def methods_for(weights):
    yield "POS", POS()
    if weights:
        import torch
        from rppg.methods.rhythmmamba import RhythmMambaMethod

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        if device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        for path in weights:
            yield path.stem, RhythmMambaMethod(path, device=device)


def evaluate(video, reference, methods, times=None, max_frames=None):
    if max_frames is not None:
        if max_frames < 1:
            raise ValueError("--max-frames must be positive")
        reference = reference[:max_frames]
        if times is not None:
            times = times[:max_frames]
    if not len(reference) or not np.isfinite(reference).all():
        raise ValueError("Contact PPG must contain finite samples")
    if times is not None:
        times = np.asarray(times, dtype=float)
        if len(times) != len(reference) or not np.isfinite(times).all() or np.any(np.diff(times) < 0):
            raise ValueError("Frame times must be finite, aligned with PPG and nondecreasing")
        times = times - times[0]
    sessions = {name: MeasurementSession(method) for name, method in methods}
    measurements = {name: {} for name in sessions}
    states = {name: Counter() for name in sessions}
    timings = {name: [] for name in sessions}
    frame_count = 0
    previous_time = -math.inf
    next_time = -math.inf
    skipped = 0

    for index, (fps, image) in enumerate(islice(video_frames(str(video)), max_frames)):
        frame_count += 1
        if index >= len(reference):
            raise ValueError("Video has more frames than the reference")
        timestamp = index / fps if times is None else times[index]
        # Match the browser's capture clock, including duplicate presentation timestamps.
        if timestamp <= previous_time or timestamp + 0.006 < next_time:
            skipped += 1
            continue
        next_time = max(next_time + 1 / 30, timestamp + 1 / 30 - 0.006)
        previous_time = timestamp
        height, width = image.shape[:2]
        scale = min(1.0, MAX_SIDE / max(width, height))
        if scale < 1:
            image = cv2.resize(image, (round(width * scale), round(height * scale)),
                               interpolation=cv2.INTER_AREA)
        for name, session in sessions.items():
            started_at = perf_counter()
            result = session.add_frame(image, timestamp)
            timings[name].append((perf_counter() - started_at) * 1000)
            states[name][result.state] += 1
            if result.state == "ready" and result.sampled_at == timestamp:
                measurements[name][index] = (result.bpm, result.window_seconds)

    if not frame_count:
        raise ValueError("Video has no decodable frames")
    if frame_count != len(reference):
        raise ValueError(f"Expected equal frame and PPG counts, got {frame_count} and {len(reference)}")

    if times is None:
        times = np.arange(frame_count) / fps
    # Some UBFC recordings repeat acquisition timestamps. Keep one contact sample per instant.
    keep = np.r_[True, np.diff(times) > 0]
    reference_times, reference_values = times[keep], reference[keep]
    estimates = {}
    for values in measurements.values():
        for index, (_, seconds) in values.items():
            key = (index, seconds)
            if key not in estimates:
                end = times[index]
                grid = end - np.arange(round(seconds * 30))[::-1] / 30
                ppg = np.interp(grid, reference_times, reference_values)
                filtered = signal.bandpass(signal.detrend(ppg), 30)
                estimates[key] = signal.estimate_hr(filtered, 30)[0]
    shared = set.intersection(*(set(values) for values in measurements.values()))
    opportunities = max(0, math.floor(times[-1] - WINDOW_SECONDS + 0.04) + 1)
    print(f"{video.name}: {frame_count} frames at {fps:.2f} fps, {opportunities} full window updates, "
          f"{skipped} frames skipped by capture pacing")
    for name, values in measurements.items():
        errors = {index: bpm - estimates[index, seconds] for index, (bpm, seconds) in values.items()
                  if np.isfinite(estimates[index, seconds])}
        print(f"{name}: accepted {len(values)}/{opportunities}, "
              f"frame processing p95 {np.percentile(timings[name], 95):.1f} ms")
        if errors:
            delta = np.array(list(errors.values()))
            print(f"  MAE {abs(delta).mean():.2f}, RMSE {np.sqrt(np.mean(delta**2)):.2f} bpm, "
                  f"first result {times[min(values)]:.2f} s")
        common_errors = [abs(errors[index]) for index in shared if index in errors]
        if common_errors:
            print(f"  shared-timestamp MAE {np.mean(common_errors):.2f} bpm (n={len(common_errors)})")
        print("  frame states:", dict(states[name]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--weights", type=Path, nargs="*", default=[])
    parser.add_argument("--max-frames", type=int, help="Evaluate only the first N aligned frames")
    args = parser.parse_args()
    try:
        if args.reference.name == "ground_truth.txt":
            times, reference, _ = load_ground_truth(args.reference)
        else:
            data = np.genfromtxt(args.reference, delimiter=",", names=True, encoding="utf-8-sig")
            if "ppg" not in (data.dtype.names or ()):
                raise ValueError("Reference CSV must have a ppg column")
            times = np.atleast_1d(data["time"]) if "time" in data.dtype.names else None
            reference = np.atleast_1d(data["ppg"])
        evaluate(args.video, reference, methods_for(args.weights), times, args.max_frames)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
