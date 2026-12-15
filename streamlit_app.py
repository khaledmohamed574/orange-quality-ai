from __future__ import annotations

import csv
import io
import json
import os
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from orange_detection_tracking.main import OrangeTrackingSystem
from orange_detection_tracking.paths import (
    REPO_ROOT,
    default_classifier_checkpoint,
    default_line_config,
    default_quality_mapping_config,
    default_tracking_config,
)
from orange_detection_tracking.quality.mapping import build_cv_prediction_contract, to_binary_classification
from orange_detection_tracking.tracking.line_crossing import LineCrossing
from orange_detection_tracking.utils.visualization import draw_tracks

try:
    import psutil
except ImportError:
    psutil = None

QUALITY_CLASSES = ("fresh", "green", "cankered", "rotten", "blackspotted")
YOLO_WEIGHTS_DEFAULT = REPO_ROOT / "orange_detection_tracking" / "weights" / "yolo11n.pt"
STREAMLIT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "streamlit"


st.set_page_config(
    page_title="Orange AI — CV Quality Inspection",
    page_icon="🍊",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading YOLO11n + ResNet18 models...")
def load_cv_system(
    yolo_weights: str,
    classifier_weights: str,
    tracking_cfg_path: str,
) -> OrangeTrackingSystem:
    return OrangeTrackingSystem(
        weights=yolo_weights,
        tracking_config=tracking_cfg_path,
        line_config=default_line_config(),
        freshguard_config=None,
        quality_config=default_quality_mapping_config(),
        quality_weights=classifier_weights,
    )


def _image_results_to_csv(detections: list[dict]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "orange_index",
        "predicted_class",
        "status",
        "classification",
        "defect_type",
        "confidence",
        "confidence_percentage",
        "detection_confidence",
        "needs_review",
        "size_px",
        "size_category",
        "bbox",
    ])
    for det in detections:
        writer.writerow([
            det["orange_index"],
            det["predicted_class"],
            det["status"],
            det["classification"],
            det["defect_type"] or "",
            det["confidence"],
            det["confidence_percentage"],
            det["detection_confidence"],
            det["needs_review"],
            det["size_px"],
            det["size_category"],
            ";".join(map(str, det["bbox"])),
        ])
    return buf.getvalue().encode("utf-8")


def _render_class_metrics(breakdown: dict[str, int]) -> None:
    cols = st.columns(5)
    for col, cls_name in zip(cols, QUALITY_CLASSES):
        col.metric(cls_name.capitalize(), int(breakdown.get(cls_name, 0)))


def _verify_video_file(video_path: Path, expected_frames: int) -> bool:
    if not video_path.is_file() or video_path.stat().st_size == 0:
        return False
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return False
        decoded = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if decoded <= 0:
            ok, _ = cap.read()
            return bool(ok)
        return decoded == expected_frames or decoded > 0
    finally:
        cap.release()


def process_video_for_streamlit(
    system: OrangeTrackingSystem,
    video_path: Path,
    output_dir: Path,
    orientation: str,
    position_ratio: float,
    crossing_direction: str,
    *,
    show_live_ui: bool = True,
) -> dict:
    """Process a video with YOLO11n + ByteTrack + ResNet18 and write both MP4 and browser-playable WebM."""
    system.reset_state()
    system.line = LineCrossing(
        orientation=orientation,
        position_ratio=position_ratio,
        margin=3,
        crossing_direction=crossing_direction,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video file: {video_path.name}")

    mp4_writer = None
    webm_writer = None
    sampled_frames: list[tuple[int, np.ndarray]] = []
    frame_idx = 0

    if show_live_ui:
        progress_bar = st.progress(0, text="Initializing video pipeline...")
        kpi_placeholder = st.empty()
        class_kpi_placeholder = st.empty()
        preview_placeholder = st.empty()
    else:
        progress_bar = kpi_placeholder = class_kpi_placeholder = preview_placeholder = None

    proc = psutil.Process(os.getpid()) if psutil is not None else None
    if proc is not None:
        proc.cpu_percent(interval=None)

    output_dir.mkdir(parents=True, exist_ok=True)
    mp4_out_file = output_dir / "annotated.mp4"
    webm_out_file = output_dir / "annotated.webm"

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            total_frames = 0
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                total_frames += 1
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        system.total_frames = total_frames

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            raise RuntimeError("Invalid video frame dimensions.")
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        mp4_writer = cv2.VideoWriter(
            str(mp4_out_file),
            cv2.VideoWriter_fourcc(*"mp4v"),
            video_fps,
            (width, height),
        )
        if not mp4_writer.isOpened():
            raise RuntimeError("Could not initialize OpenCV mp4v VideoWriter.")

        webm_writer = cv2.VideoWriter(
            str(webm_out_file),
            cv2.VideoWriter_fourcc(*"VP80"),
            video_fps,
            (width, height),
        )
        if not webm_writer.isOpened():
            webm_writer.release()
            webm_writer = None

        line_pts = system.line.position(width, height)
        sample_step = max(1, total_frames // 24) if total_frames > 0 else 5
        start = time.perf_counter()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            objects = system.detect_and_track(frame)
            elapsed = time.perf_counter() - start
            frame_idx += 1
            system.fps = frame_idx / elapsed if elapsed > 0 else 0.0
            system.avg_latency = elapsed / frame_idx

            annotated = draw_tracks(
                frame,
                objects,
                line_pts,
                len(system.crossed_ids),
                system.fps,
                inplace=True,
            )
            mp4_writer.write(annotated)
            if webm_writer is not None:
                webm_writer.write(annotated)

            if frame_idx == 1 or frame_idx % sample_step == 0:
                rgb_preview = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                sampled_frames.append((frame_idx, rgb_preview))

            if show_live_ui and (frame_idx == 1 or frame_idx % 5 == 0 or (total_frames > 0 and frame_idx == total_frames)):
                pct = min(100, int((frame_idx / total_frames) * 100)) if total_frames > 0 else 0
                progress_bar.progress(pct, text=f"Processing frame {frame_idx}/{total_frames or '?'} ({system.fps:.1f} FPS)")

                breakdown = system.get_class_breakdown()
                with kpi_placeholder.container():
                    k1, k2, k3, k4, k5 = st.columns(5)
                    k1.metric("Detected Oranges", len(system.get_classified_fruits()))
                    k2.metric("Tracked Oranges", len(system.fruit_states))
                    k3.metric("Crossed Line", len(system.crossed_ids))
                    k4.metric("Avg Latency (ms)", f"{system.avg_latency * 1000:.1f}")
                    k5.metric("Processing FPS", f"{system.fps:.2f}")

                with class_kpi_placeholder.container():
                    _render_class_metrics(breakdown)

                if sampled_frames and (frame_idx == 1 or frame_idx % max(5, sample_step) == 0):
                    preview_placeholder.image(
                        sampled_frames[-1][1],
                        caption=f"Live Annotated Frame #{frame_idx}",
                        use_container_width=True,
                    )
    finally:
        cap.release()
        if mp4_writer is not None:
            mp4_writer.release()
        if webm_writer is not None:
            webm_writer.release()

    if frame_idx == 0:
        raise RuntimeError("No readable video frames found in the uploaded file.")

    mp4_valid = _verify_video_file(mp4_out_file, frame_idx)
    if not mp4_valid:
        raise RuntimeError(f"Output video was not generated or is invalid: {mp4_out_file}")

    webm_valid = _verify_video_file(webm_out_file, frame_idx) if webm_out_file.is_file() else False

    if show_live_ui:
        progress_bar.progress(100, text=f"Completed {frame_idx} frames at {system.fps:.2f} FPS")

    processing_time = time.perf_counter() - start
    cpu_percent = round(float(proc.cpu_percent(interval=None)), 1) if proc is not None else None
    memory_mb = round(float(proc.memory_info().rss / (1024 * 1024)), 1) if proc is not None else None

    all_fruits = system.get_classified_fruits()
    sorted_crossed = sorted(
        system.crossed_fruits,
        key=lambda item: (item["timestamp"], item["frame_index"], item["fruit_id"]),
    )
    class_breakdown = system.get_class_breakdown()

    summary = {
        "total_frames": system.total_frames,
        "processed_frames": frame_idx,
        "video_duration_seconds": round(frame_idx / video_fps, 2) if video_fps > 0 else 0,
        "processing_time_seconds": round(processing_time, 2),
        "avg_fps": round(system.fps, 2),
        "avg_latency_ms": round(system.avg_latency * 1000, 2),
        "yolo_time_seconds": round(system.yolo_time_seconds, 3),
        "avg_yolo_ms": round((system.yolo_time_seconds / frame_idx) * 1000, 2),
        "resnet_time_seconds": round(system.resnet_time_seconds, 3),
        "avg_resnet_ms": round((system.resnet_time_seconds / max(1, system.resnet_calls)) * 1000, 2) if system.resnet_calls else 0.0,
        "resnet_calls": system.resnet_calls,
        "resnet_batches": system.resnet_batches,
        "cpu_percent": cpu_percent,
        "memory_mb": memory_mb,
        "device": str(system.tracker.device),
        "total_tracked_count": len(system.fruit_states),
        "total_detected_count": len(all_fruits),
        "total_crossed_count": len(sorted_crossed),
        "good_count": system.good_count,
        "bad_count": system.bad_count,
        "class_breakdown": class_breakdown,
    }

    result_data = {
        "summary": summary,
        "fruits": all_fruits,
        "crossed_fruits": sorted_crossed,
    }
    json_path = output_dir / "results.json"
    json_path.write_text(json.dumps(result_data, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = output_dir / "results.csv"
    csv_rows = all_fruits if all_fruits else sorted_crossed
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow([
            "fruit_id",
            "frame_index",
            "timestamp",
            "captured_at",
            "product_type",
            "predicted_class",
            "status",
            "classification",
            "defect_type",
            "confidence",
            "needs_review",
            "size_px",
            "size_category",
            "model_version",
            "bbox",
        ])
        for fruit in csv_rows:
            csv_writer.writerow([
                fruit["fruit_id"],
                fruit["frame_index"],
                fruit["timestamp"],
                fruit["captured_at"],
                fruit["product_type"],
                fruit["predicted_class"],
                fruit["status"],
                fruit["classification"],
                fruit["defect_type"],
                fruit["confidence"],
                fruit["needs_review"],
                fruit["size_px"],
                fruit["size_category"],
                fruit["model_version"],
                ";".join(map(str, fruit["bbox"])),
            ])

    return {
        "result_data": result_data,
        "mp4_path": mp4_out_file,
        "webm_path": webm_out_file if webm_valid else None,
        "csv_path": csv_path,
        "json_path": json_path,
        "sampled_frames": sampled_frames,
    }


def main() -> None:
    st.title("🍊 Orange AI — Computer Vision Quality Inspection")
    st.caption("YOLO11n Detection • ByteTrack Tracking • Virtual Sorting Line • ResNet18 5-Class Quality Classification")

    with st.sidebar:
        st.header("Pipeline Configuration")
        yolo_weights_input = st.text_input("YOLO11n Weights", value=str(YOLO_WEIGHTS_DEFAULT))
        clf_weights_input = st.text_input("ResNet18 Checkpoint", value=str(default_classifier_checkpoint()))
        profile_mode = st.selectbox(
            "Detection/Tracking Profile",
            ["Optimized (High Recall)", "Baseline Fallback"],
            index=0,
        )
        is_baseline = profile_mode == "Baseline Fallback"
        tracking_cfg_file = (
            REPO_ROOT / "orange_detection_tracking" / "configs" / "tracking_baseline.yaml"
            if is_baseline
            else default_tracking_config()
        )
        default_conf = 0.12 if is_baseline else 0.08
        conf_threshold = st.slider("YOLO Confidence Threshold", 0.05, 0.80, default_conf, 0.01)
        iou_threshold = st.slider("YOLO NMS IoU Threshold", 0.10, 0.90, 0.60, 0.05)
        max_det = st.slider("Max Detections / Frame", 50, 500, 300, 50)
        image_tta = st.checkbox("Image Test-Time Augmentation (TTA)", value=False)

        st.divider()
        st.subheader("Virtual Sorting Line")
        orientation = st.selectbox("Orientation", ["horizontal", "vertical"], index=0)
        position_ratio = st.slider("Line Position Ratio", 0.10, 0.90, 0.65, 0.05)
        dir_options = ["down", "up"] if orientation == "horizontal" else ["right", "left"]
        crossing_direction = st.selectbox("Crossing Direction", dir_options, index=0)

    try:
        system = load_cv_system(yolo_weights_input, clf_weights_input, str(tracking_cfg_file))
        system.tracker.conf = float(conf_threshold)
        system.tracker.iou = float(iou_threshold)
        system.tracker.max_det = int(max_det)
    except Exception as exc:
        st.error(f"Model initialization error: {exc}")
        st.stop()

    st.sidebar.success(f"Models loaded on `{system.tracker.device}`")

    tab_image, tab_video = st.tabs(["🖼️ Image Inspection", "🎥 Video Inspection"])

    with tab_image:
        st.subheader("Single / Multi-Orange Image Inspection")
        uploaded_img = st.file_uploader(
            "Upload an orange image (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            key="image_uploader",
        )

        if uploaded_img is not None:
            try:
                pil_image = Image.open(uploaded_img).convert("RGB")
                rgb_image = np.asarray(pil_image)
                bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

                with st.spinner("Running YOLO11n + ResNet18 inspection..."):
                    result = system.inspect_image(bgr_image, augment=image_tta)

                summary = result["summary"]
                detections = result["detections"]
                annotated_rgb = cv2.cvtColor(result["annotated_image"], cv2.COLOR_BGR2RGB)

                c1, c2 = st.columns(2)
                c1.image(rgb_image, caption="Original Image", use_container_width=True)
                c2.image(annotated_rgb, caption="Annotated Detections & Quality", use_container_width=True)

                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Detected Oranges", summary["detected_count"])
                m2.metric("Classified", summary["classified_count"])
                m3.metric("Good", summary["good_count"])
                m4.metric("Defective", summary["bad_count"])
                m5.metric("Total Latency (ms)", f"{summary['total_ms']:.1f}")

                _render_class_metrics(summary["class_breakdown"])

                if not detections:
                    st.warning(
                        "No oranges were detected by YOLO11n at the current confidence threshold. "
                        "If this is a tight close-up single-orange crop without background, you can classify it directly below."
                    )
                    if st.button("Classify Full Image Directly with ResNet18"):
                        pred = system.classify_crop(bgr_image)
                        contract = build_cv_prediction_contract(
                            predicted_class=pred["predicted_class"],
                            confidence=pred["confidence"],
                            probabilities=pred["probabilities"],
                            product_type=system.freshguard_product_type,
                            size_category=None,
                            model_version=system.video_model_version,
                            review_threshold=system.review_threshold,
                            quality_mapping=system.quality_mapping,
                        )
                        direct_row = {
                            "Predicted Class": contract["predicted_class"].capitalize(),
                            "Status": contract["status"],
                            "Binary Classification": to_binary_classification(contract["status"]),
                            "Defect Type": contract["defect_type"] or "none",
                            "Confidence": contract["confidence_percentage"],
                            "Needs Review": contract["needs_review"],
                        }
                        st.dataframe(pd.DataFrame([direct_row]), use_container_width=True, hide_index=True)
                else:
                    table_rows = [
                        {
                            "Orange #": d["orange_index"],
                            "Predicted Class": d["predicted_class"].capitalize(),
                            "Status": d["status"],
                            "Defect Type": d["defect_type"] or "none",
                            "Classification Confidence": d["confidence_percentage"],
                            "Detection Confidence": f"{d['detection_confidence'] * 100:.1f}%",
                            "Size": f"{d['size_category']} ({d['size_px']} px)",
                            "Needs Review": d["needs_review"],
                            "BBox": str(d["bbox"]),
                        }
                        for d in detections
                    ]
                    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

                    st.markdown("**Extracted Orange Crops**")
                    crop_cols = st.columns(min(5, len(detections)))
                    for idx, det in enumerate(detections):
                        col = crop_cols[idx % len(crop_cols)]
                        crop_rgb = cv2.cvtColor(det["crop_bgr"], cv2.COLOR_BGR2RGB)
                        col.image(
                            crop_rgb,
                            caption=f"#{det['orange_index']}: {det['predicted_class'].capitalize()} ({det['confidence_percentage']})",
                            use_container_width=True,
                        )

                    st.download_button(
                        "⬇️ Download Image Inspection CSV",
                        data=_image_results_to_csv(detections),
                        file_name="image_inspection_results.csv",
                        mime="text/csv",
                    )
            except Exception as exc:
                st.error(f"Failed to process uploaded image: {exc}")

    with tab_video:
        st.subheader("Conveyor Video Inspection (YOLO11n + ByteTrack + Line Crossing + ResNet18)")
        uploaded_vid = st.file_uploader(
            "Upload an inspection video (MP4, AVI, MOV, MKV)",
            type=["mp4", "avi", "mov", "mkv"],
            key="video_uploader",
        )

        if uploaded_vid is not None:
            if st.button("▶️ Run Video Inspection", type="primary"):
                try:
                    run_id = uuid.uuid4().hex[:10]
                    run_dir = STREAMLIT_OUTPUT_ROOT / run_id
                    run_dir.mkdir(parents=True, exist_ok=True)
                    suffix = Path(uploaded_vid.name).suffix or ".mp4"
                    in_path = run_dir / f"input{suffix}"
                    in_path.write_bytes(uploaded_vid.getbuffer())

                    run_out = process_video_for_streamlit(
                        system=system,
                        video_path=in_path,
                        output_dir=run_dir / "outputs",
                        orientation=orientation,
                        position_ratio=position_ratio,
                        crossing_direction=crossing_direction,
                        show_live_ui=True,
                    )

                    st.session_state["video_run"] = {
                        "summary": run_out["result_data"]["summary"],
                        "fruits": run_out["result_data"]["fruits"],
                        "crossed_fruits": run_out["result_data"]["crossed_fruits"],
                        "mp4_path": str(run_out["mp4_path"]),
                        "webm_path": str(run_out["webm_path"]) if run_out["webm_path"] else None,
                        "mp4_bytes": run_out["mp4_path"].read_bytes(),
                        "webm_bytes": run_out["webm_path"].read_bytes() if run_out["webm_path"] else None,
                        "csv_bytes": run_out["csv_path"].read_bytes(),
                        "json_bytes": run_out["json_path"].read_bytes(),
                        "sampled_frames": run_out["sampled_frames"],
                    }
                except Exception as exc:
                    st.error(f"Video processing failed: {exc}")

        video_run = st.session_state.get("video_run")
        if video_run:
            summary = video_run["summary"]
            st.success(
                f"Processed {summary['processed_frames']} frames in {summary['processing_time_seconds']}s "
                f"({summary['avg_fps']} FPS, {summary['avg_latency_ms']} ms/frame)."
            )
            st.caption(f"Saved output video: `{video_run['webm_path'] or video_run['mp4_path']}`")

            s1, s2, s3, s4, s5, s6 = st.columns(6)
            s1.metric("Detected Oranges", summary["total_detected_count"])
            s2.metric("Tracked Oranges", summary["total_tracked_count"])
            s3.metric("Crossed Line", summary["total_crossed_count"])
            s4.metric("Good", summary["good_count"])
            s5.metric("Defective", summary["bad_count"])
            s6.metric("Avg FPS", summary["avg_fps"])

            _render_class_metrics(summary["class_breakdown"])

            p1, p2, p3, p4 = st.columns(4)
            p1.metric("YOLO Avg (ms/frame)", summary["avg_yolo_ms"])
            p2.metric("ResNet18 Avg (ms/call)", summary["avg_resnet_ms"])
            p3.metric("CPU %", summary["cpu_percent"] if summary["cpu_percent"] is not None else "N/A")
            p4.metric("Memory (MB)", summary["memory_mb"] if summary["memory_mb"] is not None else "N/A")

            col_vid, col_frames = st.columns(2)
            with col_vid:
                st.markdown("**Annotated Output Video**")
                if video_run.get("webm_bytes"):
                    st.video(video_run["webm_bytes"], format="video/webm")
                else:
                    st.warning(
                        "Browser-playable WebM encoding is unavailable in this environment; "
                        "use the frame inspector on the right or download `annotated.mp4` below."
                    )
                    st.video(video_run["mp4_bytes"], format="video/mp4")
            with col_frames:
                sampled = video_run["sampled_frames"]
                if sampled:
                    st.markdown("**Annotated Frame Inspector**")
                    idx = 0 if len(sampled) == 1 else st.slider("Sampled Frame", 0, len(sampled) - 1, len(sampled) - 1)
                    f_num, f_img = sampled[idx]
                    st.image(f_img, caption=f"Frame #{f_num}", use_container_width=True)

            st.markdown("**Tracked & Classified Oranges**")
            fruits = video_run["fruits"]
            if fruits:
                crossed_set = {f["fruit_id"] for f in video_run["crossed_fruits"]}
                df = pd.DataFrame([
                    {
                        "Track ID": f["fruit_id"],
                        "Crossed Line": f["fruit_id"] in crossed_set,
                        "First Frame": f["frame_index"],
                        "Timestamp (s)": f["timestamp"],
                        "Predicted Class": f["predicted_class"].capitalize(),
                        "Status": f["status"],
                        "Defect Type": f["defect_type"] or "none",
                        "Confidence": f["confidence"],
                        "Size": f"{f['size_category']} ({f['size_px']} px)",
                        "Samples": f.get("samples", 1),
                        "BBox": str(f["bbox"]),
                    }
                    for f in fruits
                ])
                st.dataframe(df, use_container_width=True, hide_index=True)
            else:
                st.info("No oranges were tracked and classified in this video.")

            d1, d2, d3, d4 = st.columns(4)
            d1.download_button(
                "⬇️ Download Results CSV",
                data=video_run["csv_bytes"],
                file_name="results.csv",
                mime="text/csv",
            )
            d2.download_button(
                "⬇️ Download Results JSON",
                data=video_run["json_bytes"],
                file_name="results.json",
                mime="application/json",
            )
            d3.download_button(
                "⬇️ Download Annotated MP4",
                data=video_run["mp4_bytes"],
                file_name="annotated.mp4",
                mime="video/mp4",
            )
            if video_run.get("webm_bytes"):
                d4.download_button(
                    "⬇️ Download Annotated WebM",
                    data=video_run["webm_bytes"],
                    file_name="annotated.webm",
                    mime="video/webm",
                )


if __name__ == "__main__":
    main()
