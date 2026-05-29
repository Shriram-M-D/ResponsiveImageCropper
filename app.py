"""Streamlit application for content-aware image resizing with seam carving."""

from __future__ import annotations

import logging
import time
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

from src import config
from src.algorithms.energy import compute_energy
from src.algorithms.seam_finder import build_cost_matrix, find_horizontal_seam, find_vertical_seam
from src.algorithms.seam_remover import (
    remove_horizontal_seam,
    remove_vertical_seam,
    seam_carve,
)
from src.utils.image_loader import ImageValidationError, sanitize_filename, validate_and_load
from src.utils.metrics import format_seconds, image_dimensions, seam_counts
from src.utils.visualizer import (
    create_seam_visualization,
    draw_seams_on_image,
    energy_to_heatmap,
    matrix_to_heatmap,
)


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
)
LOGGER = logging.getLogger(__name__)


def _array_to_pil(image: np.ndarray) -> Image.Image:
    """Convert a float image in [0, 1] or a uint8 image to a PIL RGB image."""
    if image.dtype == np.uint8:
        array = image
    else:
        array = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def _center_crop(image: np.ndarray, target_width: int, target_height: int) -> np.ndarray:
    """Crop the center of an image to the requested dimensions."""
    height, width = image.shape[:2]
    if target_width > width or target_height > height:
        raise ValueError("Crop dimensions must not exceed source dimensions.")

    left = (width - target_width) // 2
    top = (height - target_height) // 2
    return image[top : top + target_height, left : left + target_width]


@st.cache_data
def _create_demo_image() -> np.ndarray:
    """Create a demo image where center crop loses side subjects."""
    width, height = 900, 500
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)

    sky = np.stack(
        (
            0.66 - 0.10 * yy,
            0.82 - 0.12 * yy,
            0.98 - 0.08 * yy,
        ),
        axis=2,
    )
    grass = np.stack(
        (
            0.34 + 0.08 * xx,
            0.62 - 0.10 * yy,
            0.31 + 0.03 * xx,
        ),
        axis=2,
    )
    image = np.where((yy > 0.68)[..., None], grass, sky)
    pil = _array_to_pil(image)
    draw = ImageDraw.Draw(pil)
    font = ImageFont.load_default()

    draw.rectangle((0, 0, width - 1, height - 1), outline=(36, 48, 60), width=5)
    draw.text((350, 44), "quiet low-energy space", fill=(88, 107, 125), font=font)
    draw.text((360, 66), "seam carving removes this first", fill=(88, 107, 125), font=font)

    draw.ellipse((60, 115, 220, 275), fill=(235, 88, 65), outline=(84, 33, 28), width=5)
    draw.polygon([(68, 195), (212, 195), (175, 260), (105, 260)], fill=(255, 202, 74))
    draw.rectangle((118, 290, 162, 330), fill=(112, 77, 46), outline=(54, 36, 24), width=4)
    draw.line((115, 270, 124, 290), fill=(54, 36, 24), width=4)
    draw.line((168, 270, 159, 290), fill=(54, 36, 24), width=4)
    draw.text((56, 345), "LEFT SUBJECT", fill=(22, 36, 52), font=font)

    draw.rectangle((695, 145, 828, 310), fill=(245, 247, 250), outline=(30, 42, 58), width=6)
    draw.rectangle((712, 168, 811, 250), fill=(38, 122, 190), outline=(16, 55, 88), width=4)
    draw.ellipse((735, 185, 790, 240), fill=(255, 211, 93), outline=(98, 72, 28), width=3)
    draw.rectangle((730, 275, 795, 295), fill=(245, 153, 69), outline=(96, 54, 22), width=3)
    draw.text((692, 345), "RIGHT SUBJECT", fill=(22, 36, 52), font=font)

    for offset in range(0, width, 32):
        draw.line((offset, 390, offset + 20, 382), fill=(70, 128, 65), width=2)

    return np.asarray(pil, dtype=np.float32) / 255.0


def _encode_image(image: Image.Image, fmt: str) -> bytes:
    """Encode a PIL image into PNG or JPEG bytes."""
    buffer = BytesIO()
    if fmt.upper() == "JPEG":
        image.save(buffer, format="JPEG", quality=config.JPEG_QUALITY, optimize=True)
    else:
        image.save(buffer, format="PNG")
    return buffer.getvalue()


def _render_algorithm_walkthrough(
    image_array: np.ndarray,
    vertical_seams: int,
    horizontal_seams: int,
) -> None:
    """Show the actual Sobel, DP, backtracking, and one-seam removal steps."""
    total_seams = vertical_seams + horizontal_seams
    st.subheader("Algorithm Walkthrough")
    st.caption("This panel exposes the exact computations used by the resize button.")

    st.code(
        "M(i, j) = E(i, j) + min(M(i-1, j-1), M(i-1, j), M(i-1, j+1))",
        language="text",
    )

    if total_seams == 0:
        st.info("Choose a smaller target width or height to activate seam extraction.")
        return

    energy = compute_energy(image_array)
    orientation = "vertical" if vertical_seams > 0 else "horizontal"

    if orientation == "vertical":
        cost, _ = build_cost_matrix(energy)
        seam = find_vertical_seam(energy)
        seam_energy = float(energy[np.arange(image_array.shape[0]), seam].sum())
        one_step = remove_vertical_seam(image_array, seam)
        seam_overlay = draw_seams_on_image(image_array, [seam], orientation="vertical")
        seam_table = pd.DataFrame(
            {
                "row": np.arange(len(seam), dtype=np.int32),
                "selected_column": seam,
                "pixel_energy": energy[np.arange(len(seam)), seam],
            }
        )
        removal_text = f"One vertical seam removes 1 pixel from each of {image_array.shape[0]} rows."
    else:
        transposed_energy = energy.T
        cost, _ = build_cost_matrix(transposed_energy)
        seam = find_horizontal_seam(energy)
        seam_energy = float(energy[seam, np.arange(image_array.shape[1])].sum())
        one_step = remove_horizontal_seam(image_array, seam)
        seam_overlay = draw_seams_on_image(image_array, [seam], orientation="horizontal")
        seam_table = pd.DataFrame(
            {
                "column": np.arange(len(seam), dtype=np.int32),
                "selected_row": seam,
                "pixel_energy": energy[seam, np.arange(len(seam))],
            }
        )
        removal_text = f"One horizontal seam removes 1 pixel from each of {image_array.shape[1]} columns."

    metric_cols = st.columns(4)
    metric_cols[0].metric("Demo seam type", orientation.title())
    metric_cols[1].metric("Seam length", str(len(seam)))
    metric_cols[2].metric("Seam energy", f"{seam_energy:.4f}")
    metric_cols[3].metric(
        "One-step size",
        f"{one_step.shape[1]} x {one_step.shape[0]}",
    )

    step_cols = st.columns(4)
    step_cols[0].image(_array_to_pil(image_array), caption="1. Input image")
    step_cols[1].image(energy_to_heatmap(energy), caption="2. Sobel energy E")
    step_cols[2].image(matrix_to_heatmap(cost), caption="3. DP cumulative M")
    step_cols[3].image(seam_overlay, caption="4. Backtracked minimum seam")

    st.image(_array_to_pil(one_step), caption=f"5. After removing one seam. {removal_text}")

    with st.expander("Inspect selected seam coordinates"):
        st.dataframe(seam_table.head(30), use_container_width=True)
        st.caption("Only the first 30 entries are shown to keep the demo readable.")


def _snapshot_milestones(total: int) -> set[int]:
    """Return seam counts at which to keep visual conversion snapshots."""
    if total <= 0:
        return set()
    fractions = (0.25, 0.5, 0.75, 1.0)
    return {max(1, min(total, round(total * fraction))) for fraction in fractions}


def _render_conversion_timeline(snapshots: list[tuple[int, int, np.ndarray]]) -> None:
    """Render captured intermediate images from a completed seam-carving run."""
    if not snapshots:
        return
    st.subheader("Conversion Timeline")
    st.caption("These checkpoints are captured during the actual iterative seam-removal loop.")
    columns = st.columns(len(snapshots))
    for column, (done, total, snapshot) in zip(columns, snapshots):
        with column:
            st.image(
                _array_to_pil(snapshot),
                caption=f"{done}/{total} seams removed: {snapshot.shape[1]} x {snapshot.shape[0]}",
            )


def _render_statistics(
    original_shape: tuple[int, int, int],
    target_width: int,
    target_height: int,
    elapsed_seconds: float | None,
) -> None:
    """Render dimensions, seam counts, and timing in the sidebar."""
    original_width, original_height = image_dimensions(original_shape)
    vertical, horizontal = seam_counts(original_width, original_height, target_width, target_height)

    st.sidebar.subheader("Statistics")
    st.sidebar.metric("Original dimensions", f"{original_width} x {original_height}")
    st.sidebar.metric("New dimensions", f"{target_width} x {target_height}")
    st.sidebar.metric("Vertical seams removed", str(vertical))
    st.sidebar.metric("Horizontal seams removed", str(horizontal))
    if elapsed_seconds is not None:
        st.sidebar.metric("Processing time", format_seconds(elapsed_seconds))


def _target_controls(
    width: int,
    height: int,
    default_width: int | None = None,
    default_height: int | None = None,
) -> tuple[int, int]:
    """Render resizing controls and return the requested target size."""
    st.sidebar.subheader("Resize Controls")
    use_percentage = st.sidebar.checkbox("Use Percentage Mode", value=False)
    lock_aspect_ratio = st.sidebar.checkbox("Lock Aspect Ratio", value=False)
    default_width = min(max(default_width or width, config.MIN_IMAGE_DIMENSION), width)
    default_height = min(max(default_height or height, config.MIN_IMAGE_DIMENSION), height)

    if use_percentage:
        default_width_percent = round(default_width / width * 100)
        default_height_percent = round(default_height / height * 100)
        width_percent = st.sidebar.slider("Target width (%)", 10, 100, default_width_percent, 1)
        if lock_aspect_ratio:
            height_percent = width_percent
            st.sidebar.slider("Target height (%)", 10, 100, height_percent, 1, disabled=True)
        else:
            height_percent = st.sidebar.slider("Target height (%)", 10, 100, default_height_percent, 1)
        target_width = max(config.MIN_IMAGE_DIMENSION, round(width * width_percent / 100))
        target_height = max(config.MIN_IMAGE_DIMENSION, round(height * height_percent / 100))
    else:
        target_width = st.sidebar.slider(
            "Target width (px)",
            config.MIN_IMAGE_DIMENSION,
            width,
            default_width,
            1,
        )
        if lock_aspect_ratio:
            target_height = max(config.MIN_IMAGE_DIMENSION, round(target_width * height / width))
            target_height = min(target_height, height)
            st.sidebar.slider(
                "Target height (px)",
                config.MIN_IMAGE_DIMENSION,
                height,
                target_height,
                1,
                disabled=True,
            )
        else:
            target_height = st.sidebar.slider(
                "Target height (px)",
                config.MIN_IMAGE_DIMENSION,
                height,
                default_height,
                1,
            )

    target_width = min(max(target_width, config.MIN_IMAGE_DIMENSION), width)
    target_height = min(max(target_height, config.MIN_IMAGE_DIMENSION), height)
    return target_width, target_height


def main() -> None:
    """Run the Streamlit application."""
    st.set_page_config(
        page_title=config.APP_TITLE,
        page_icon=":frame_with_picture:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title(config.APP_TITLE)
    st.caption("Content-aware resizing with Sobel energy maps and Dynamic Programming.")

    if "result_image" not in st.session_state:
        st.session_state.result_image = None
        st.session_state.elapsed_seconds = None
        st.session_state.conversion_snapshots = []
        st.session_state.result_source_key = None
        st.session_state.result_target_size = None

    with st.sidebar:
        image_source = st.radio(
            "Image source",
            ("Built-in demo image", "Upload image"),
            horizontal=False,
        )
        uploaded_file = None
        if image_source == "Upload image":
            uploaded_file = st.file_uploader(
                "Upload an image",
                type=sorted(config.SUPPORTED_EXTENSIONS),
                accept_multiple_files=False,
            )
        show_seams = st.checkbox("Show Seam Visualization", value=False)
        if show_seams:
            st.info("Seam visualization adds extra computation time.")
        show_energy = st.checkbox("Show Energy Map", value=False)
        show_walkthrough = st.checkbox("Show Algorithm Walkthrough", value=True)
        capture_timeline = st.checkbox("Capture Conversion Timeline", value=True)
        reset_clicked = st.button("Reset")

    if reset_clicked:
        st.session_state.result_image = None
        st.session_state.elapsed_seconds = None
        st.session_state.conversion_snapshots = []
        st.session_state.result_source_key = None
        st.session_state.result_target_size = None
        st.rerun()

    if image_source == "Upload image" and uploaded_file is None:
        st.info("Upload a JPG, PNG, BMP, or WEBP image to begin.")
        return

    if image_source == "Built-in demo image":
        image_array = _create_demo_image()
        source_name = "seam_demo.png"
        source_key = "demo-image"
        default_target_width = 560
        default_target_height = image_array.shape[0]
        st.info(
            "Demo mode uses side subjects and empty center space. "
            "Click Apply Seam Carving to see the advanced crop preserve both subjects."
        )
    else:
        try:
            image_array = validate_and_load(uploaded_file, uploaded_file.name, uploaded_file.type)
        except ImageValidationError as exc:
            LOGGER.warning("Upload validation failed: %s", exc)
            st.error(str(exc))
            return
        source_name = uploaded_file.name
        source_key = f"upload:{uploaded_file.name}:{uploaded_file.size}"
        default_target_width = None
        default_target_height = None

    height, width = image_array.shape[:2]
    target_width, target_height = _target_controls(
        width,
        height,
        default_width=default_target_width,
        default_height=default_target_height,
    )
    target_size = (target_width, target_height)
    if st.session_state.result_source_key != source_key:
        st.session_state.result_image = None
        st.session_state.elapsed_seconds = None
        st.session_state.conversion_snapshots = []
        st.session_state.result_source_key = source_key
        st.session_state.result_target_size = None
    _render_statistics(image_array.shape, target_width, target_height, st.session_state.elapsed_seconds)

    vertical_seams, horizontal_seams = seam_counts(width, height, target_width, target_height)
    total_seams = vertical_seams + horizontal_seams
    if total_seams == 0:
        st.warning("No resizing needed - dimensions unchanged.")
    elif total_seams > config.LARGE_SEAM_WARNING_THRESHOLD:
        st.warning(
            f"This resize removes {total_seams} seams and may take a while on Streamlit Cloud."
        )

    if show_energy:
        try:
            st.subheader("Energy Map")
            st.image(energy_to_heatmap(compute_energy(image_array)), caption="Sobel energy heatmap")
        except Exception as exc:  # pragma: no cover - defensive UI guard
                LOGGER.exception("Energy map rendering failed")
                st.error(f"Could not render energy map: {exc}")

    if show_walkthrough:
        try:
            _render_algorithm_walkthrough(image_array, vertical_seams, horizontal_seams)
        except Exception as exc:  # pragma: no cover - defensive UI guard
            LOGGER.exception("Algorithm walkthrough failed")
            st.error(f"Could not render algorithm walkthrough: {exc}")

    if show_seams and total_seams > 0:
        with st.spinner("Computing sample seam overlay..."):
            try:
                overlay = create_seam_visualization(
                    image_array,
                    vertical_seams=vertical_seams,
                    horizontal_seams=horizontal_seams,
                    max_seams=config.MAX_VISUALIZED_SEAMS,
                )
                st.subheader("Seam Visualization")
                st.image(overlay, caption=f"First {min(total_seams, config.MAX_VISUALIZED_SEAMS)} seams")
            except Exception as exc:  # pragma: no cover - defensive UI guard
                LOGGER.exception("Seam visualization failed")
                st.error(f"Could not render seam visualization: {exc}")

    process_clicked = st.button("Apply Seam Carving", type="primary", disabled=total_seams == 0)

    if process_clicked:
        progress_bar = st.progress(0.0)
        status = st.empty()
        snapshots: list[tuple[int, int, np.ndarray]] = []
        milestones = _snapshot_milestones(total_seams)

        def update_progress(done: int, total: int) -> None:
            if total <= 0:
                return
            if done == total or done % config.PROGRESS_UPDATE_INTERVAL == 0:
                progress_bar.progress(done / total)
                status.write(f"Removed {done} of {total} seams...")

        def capture_snapshot(done: int, total: int, current_image: np.ndarray) -> None:
            if capture_timeline and done in milestones:
                snapshots.append((done, total, current_image.copy()))

        try:
            with st.spinner("Removing low-energy seams..."):
                start_time = time.perf_counter()
                result = seam_carve(
                    image_array,
                    target_width=target_width,
                    target_height=target_height,
                    progress_callback=update_progress,
                    snapshot_callback=capture_snapshot,
                )
                elapsed = time.perf_counter() - start_time
            st.session_state.result_image = result
            st.session_state.elapsed_seconds = elapsed
            st.session_state.conversion_snapshots = snapshots
            st.session_state.result_source_key = source_key
            st.session_state.result_target_size = target_size
            progress_bar.progress(1.0)
            status.success(f"Done in {format_seconds(elapsed)}")
            st.rerun()
        except MemoryError:
            LOGGER.exception("Memory exhausted during seam carving")
            st.session_state.result_image = None
            st.session_state.conversion_snapshots = []
            st.error("Image too complex for current memory. Try a smaller image.")
        except ValueError as exc:
            LOGGER.exception("Invalid processing request")
            st.session_state.result_image = None
            st.session_state.conversion_snapshots = []
            st.error(str(exc))
        except Exception as exc:  # pragma: no cover - Streamlit safety net
            LOGGER.exception("Unexpected processing error")
            st.session_state.result_image = None
            st.session_state.conversion_snapshots = []
            st.error(f"Processing failed. Try a different image or dimensions. Details: {exc}")

    st.subheader("Comparison")
    st.caption("Normal crop removes the image edges. Seam carving removes low-energy paths.")
    normal_crop = _center_crop(image_array, target_width, target_height)
    original_col, crop_col, result_col = st.columns(3)
    with original_col:
        st.image(_array_to_pil(image_array), caption=f"Original: {width} x {height}")

    with crop_col:
        st.image(
            _array_to_pil(normal_crop),
            caption=f"Normal center crop: {target_width} x {target_height}",
        )

    with result_col:
        result_image = st.session_state.result_image
        result_matches_current_target = st.session_state.result_target_size == target_size
        if result_image is None:
            st.image(
                _array_to_pil(normal_crop),
                caption="Advanced result appears here after processing",
            )
        elif not result_matches_current_target:
            st.image(
                _array_to_pil(normal_crop),
                caption="Click Apply Seam Carving to refresh this target size",
            )
        else:
            result_pil = _array_to_pil(result_image)
            st.image(result_pil, caption=f"Advanced seam crop: {target_width} x {target_height}")

            base_name = sanitize_filename(source_name)
            png_name = f"{base_name}_seam_carved_{target_width}x{target_height}.png"
            jpg_name = f"{base_name}_seam_carved_{target_width}x{target_height}.jpg"
            download_col1, download_col2 = st.columns(2)
            with download_col1:
                st.download_button(
                    "Download PNG",
                    data=_encode_image(result_pil, "PNG"),
                    file_name=png_name,
                    mime="image/png",
                )
            with download_col2:
                st.download_button(
                    "Download JPEG",
                    data=_encode_image(result_pil, "JPEG"),
                    file_name=jpg_name,
                    mime="image/jpeg",
                )

    _render_conversion_timeline(st.session_state.conversion_snapshots)


if __name__ == "__main__":
    main()
