from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def extract_frames(video: Path, output: Path, every_n_frames: int = 10) -> dict:
    if every_n_frames < 1:
        raise ValueError("every_n_frames must be at least 1")

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {video}")

    output.mkdir(parents=True, exist_ok=True)
    extracted = 0
    frame_index = 0

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index % every_n_frames == 0:
            cv2.imwrite(str(output / f"frame_{frame_index:06d}.jpg"), frame)
            extracted += 1
        frame_index += 1

    capture.release()
    return {
        "video": str(video),
        "output": str(output),
        "frames_read": frame_index,
        "frames_extracted": extracted,
        "every_n_frames": every_n_frames,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frames for manual instance annotation")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--every-n", type=int, default=10)
    args = parser.parse_args()
    print(extract_frames(args.video, args.output, args.every_n))


if __name__ == "__main__":
    main()
