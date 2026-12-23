"""
Ordered-dither portrait animator
-------------------------------
Creates a short black-and-white ordered-dither MP4 from one portrait.

Install:
    python -m pip install opencv-python mediapipe==0.10.21 numpy scipy

Run:
    python animate_dither.py --input 1000416090.jpg --output ordered_portrait.mp4

Notes:
- Uses MediaPipe Face Mesh + gentle landmark warping for a smile and blink.
- This is a lightweight local animation, not a photorealistic AI reenactment.
- The Bayer 8x8 ordered-dither pattern is applied to every frame.
"""

import argparse
import math
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import Delaunay


BAYER_8 = np.array([
    [ 0, 48, 12, 60,  3, 51, 15, 63],
    [32, 16, 44, 28, 35, 19, 47, 31],
    [ 8, 56,  4, 52, 11, 59,  7, 55],
    [40, 24, 36, 20, 43, 27, 39, 23],
    [ 2, 50, 14, 62,  1, 49, 13, 61],
    [34, 18, 46, 30, 33, 17, 45, 29],
    [10, 58,  6, 54,  9, 57,  5, 53],
    [42, 26, 38, 22, 41, 25, 37, 21],
], dtype=np.float32)


def ordered_dither_bilevel(frame_bgr: np.ndarray) -> np.ndarray:
    """Convert a BGR frame to strict black/white using an 8x8 Bayer matrix."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    tiled = np.tile(BAYER_8, ((h + 7) // 8, (w + 7) // 8))[:h, :w]
    thresholds = (tiled + 0.5) * (255.0 / 64.0)
    bw = np.where(gray >= thresholds, 255, 0).astype(np.uint8)
    return cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)


def smoothstep(a: float, b: float, x: float) -> float:
    x = np.clip((x - a) / (b - a), 0.0, 1.0)
    return float(x * x * (3.0 - 2.0 * x))


def expression_amounts(t: float):
    """Timeline: settle -> gentle smile -> blink -> return to neutral."""
    smile = smoothstep(0.45, 1.35, t) * (1.0 - smoothstep(2.25, 3.0, t))
    blink = math.exp(-0.5 * ((t - 3.35) / 0.10) ** 2)
    return smile, float(np.clip(blink, 0.0, 1.0))


def make_destination_points(points: np.ndarray, face_height: float,
                            smile: float, blink: float) -> np.ndarray:
    dst = points.copy()

    # A restrained smile: lift the mouth corners and pull them slightly outward.
    smile_lift = 0.025 * face_height * smile
    smile_out = 0.012 * face_height * smile
    for idx, direction in ((61, -1.0), (291, 1.0)):
        dst[idx, 1] -= smile_lift
        dst[idx, 0] += direction * smile_out
    # Move nearby cheek/mouth contour points gently to avoid a pinched corner.
    for idx, direction in ((78, -1.0), (308, 1.0)):
        dst[idx, 1] -= 0.010 * face_height * smile
        dst[idx, 0] += direction * 0.004 * face_height * smile

    # Close both eyes by moving upper/lower eyelid landmarks toward each other.
    # The paired points are from the standard MediaPipe Face Mesh topology.
    eye_pairs = [(159, 145), (158, 153), (386, 374), (387, 380)]
    for upper, lower in eye_pairs:
        mid_y = (points[upper, 1] + points[lower, 1]) * 0.5
        dst[upper, 1] = points[upper, 1] * (1.0 - blink) + mid_y * blink
        dst[lower, 1] = points[lower, 1] * (1.0 - blink) + mid_y * blink

    return dst


def warp_triangle(src: np.ndarray, dst: np.ndarray,
                  tri_src: np.ndarray, tri_dst: np.ndarray):
    r1 = cv2.boundingRect(np.float32([tri_src]))
    r2 = cv2.boundingRect(np.float32([tri_dst]))
    x1, y1, w1, h1 = r1
    x2, y2, w2, h2 = r2
    if min(w1, h1, w2, h2) <= 1:
        return

    src_rect = src[y1:y1+h1, x1:x1+w1]
    if src_rect.size == 0:
        return

    t1 = np.float32([[p[0] - x1, p[1] - y1] for p in tri_src])
    t2 = np.float32([[p[0] - x2, p[1] - y2] for p in tri_dst])
    matrix = cv2.getAffineTransform(t1, t2)
    warped = cv2.warpAffine(
        src_rect, matrix, (w2, h2),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    mask = np.zeros((h2, w2), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(t2), 1.0, lineType=cv2.LINE_AA)

    # Clip destination rectangle to the image.
    H, W = dst.shape[:2]
    xa, ya = max(x2, 0), max(y2, 0)
    xb, yb = min(x2 + w2, W), min(y2 + h2, H)
    if xa >= xb or ya >= yb:
        return

    mx1, my1 = xa - x2, ya - y2
    mx2, my2 = xb - x2, yb - y2
    roi = dst[ya:yb, xa:xb].astype(np.float32)
    m = mask[my1:my2, mx1:mx2, None]
    patch = warped[my1:my2, mx1:mx2].astype(np.float32)
    dst[ya:yb, xa:xb] = np.clip(roi * (1.0 - m) + patch * m, 0, 255).astype(np.uint8)


def animate(input_path: Path, output_path: Path, seconds: float, fps: int):
    image = cv2.imread(str(input_path))
    if image is None:
        raise FileNotFoundError(f"Could not open input image: {input_path}")

    # Keep the original portrait proportions while reducing processing time.
    target_width = 640
    scale = target_width / image.shape[1]
    out_w = target_width
    out_h = int(round(image.shape[0] * scale))
    out_h += out_h % 2  # H.264/yuv420p requires even dimensions.
    image = cv2.resize(image, (out_w, out_h), interpolation=cv2.INTER_AREA)

    mp_face_mesh = mp.solutions.face_mesh
    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as face_mesh:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb)

    if not result.multi_face_landmarks:
        raise RuntimeError(
            "No face was detected. Try a clearer, front-facing portrait with "
            "the full face visible."
        )

    face_landmarks = result.multi_face_landmarks[0].landmark
    h, w = image.shape[:2]
    points = np.array([(lm.x * w, lm.y * h) for lm in face_landmarks],
                      dtype=np.float32)

    face_height = max(1.0, float(points[:, 1].max() - points[:, 1].min()))
    triangulation = Delaunay(points)
    triangles = triangulation.simplices

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (out_w, out_h),
    )
    if not writer.isOpened():
        raise RuntimeError("Could not create MP4. Check the output path and codec support.")

    total_frames = int(round(seconds * fps))
    try:
        for frame_no in range(total_frames):
            t = frame_no / fps
            smile, blink = expression_amounts(t)
            destination = make_destination_points(points, face_height, smile, blink)
            frame = image.copy()

            for tri_indices in triangles:
                tri_src = points[tri_indices]
                tri_dst = destination[tri_indices]
                # Ignore degenerate triangles.
                if abs(cv2.contourArea(tri_src.astype(np.float32))) < 1.0:
                    continue
                warp_triangle(image, frame, tri_src, tri_dst)

            frame = ordered_dither_bilevel(frame)
            writer.write(frame)

            if frame_no % max(1, fps) == 0:
                print(f"Rendered {frame_no}/{total_frames} frames")

    finally:
        writer.release()

    print(f"Saved video: {output_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Animate a portrait with ordered dithering.")
    parser.add_argument("--input", default="1000416090.jpg", help="Source portrait image")
    parser.add_argument("--output", default="ordered_portrait.mp4", help="Output MP4 path")
    parser.add_argument("--seconds", type=float, default=5.0, help="Video duration")
    parser.add_argument("--fps", type=int, default=24, help="Frames per second")
    args = parser.parse_args()

    animate(Path(args.input), Path(args.output), args.seconds, args.fps)


if __name__ == "__main__":
    main()
