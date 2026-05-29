# Responsive Image Cropper Using Seam Carving

A Streamlit web application that shrinks images with content-aware seam carving instead of ordinary scaling or hard cropping. Users can try a built-in comparison demo, upload their own image, choose target dimensions, inspect the Sobel energy map, visualize seams, compare normal center crop against the advanced crop, and download the result as PNG or JPEG.

## Demo Capabilities

The app is designed to make the algorithm visible during a presentation:

- Built-in Demo Image provides a standard example where normal center crop removes important side subjects, while seam carving removes low-energy space from the middle.
- Side-by-Side Comparison shows the original image, normal center crop, and advanced seam-carved crop at the same target size.
- Algorithm Walkthrough shows the exact transformation pipeline: input image, Sobel energy map `E`, Dynamic Programming cumulative matrix `M`, minimum seam backtracking, and the image after one seam removal.
- The walkthrough displays the recurrence used by the DP algorithm and a table of selected seam coordinates with per-pixel energy values.
- Seam Visualization overlays a red sample of seams that will be removed from the original image.
- Conversion Timeline captures intermediate images at 25%, 50%, 75%, and 100% of the actual seam-removal loop, making the resize process easy to explain live.

## Project Overview

Seam carving removes connected low-energy paths of pixels from an image. Because low-energy seams usually pass through visually quiet regions, the algorithm can reduce image width or height while preserving important objects better than uniform resizing or fixed center cropping.

The application supports JPG, JPEG, PNG, BMP, and WEBP uploads up to 10 MB. PNG transparency is flattened to white for predictable RGB processing.

This implementation focuses on reducing image dimensions. It does not enlarge images.

## DAA Concepts Used

- Dynamic Programming for cumulative seam energy minimization.
- Optimal substructure: the best seam ending at a pixel depends on the best seam ending at one of three pixels above it.
- Path reconstruction through parent pointers.
- Matrix-based bottom-up computation.
- Time and space complexity analysis over image dimensions.

## Dynamic Programming Explanation

For an energy map `E`, define `M(i, j)` as the minimum cumulative energy of any vertical seam that reaches pixel `(i, j)`.

```text
M(i, j) = E(i, j) + min(
    M(i - 1, j - 1),
    M(i - 1, j),
    M(i - 1, j + 1)
)
```

The first row is initialized as `M(0, j) = E(0, j)`. While filling the matrix row by row, the implementation stores which predecessor column was chosen. The seam is recovered by starting from the minimum value in the final row and backtracking to the first row.

Horizontal seams use the same logic by transposing the energy map.

## Time Complexity Analysis

For an image of height `H`, width `W`, and `K` seams removed:

- Energy computation: `O(H * W)`
- One seam DP pass: `O(H * W)`
- One seam removal: `O(H * W)`
- Removing `K` seams with full recomputation: `O(K * H * W)`
- DP memory: `O(H * W)` for the cost and parent matrices

The v1.0 implementation recomputes the full energy map after every seam for correctness and clarity.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

On macOS/Linux, activate with:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Running Locally

```bash
python -m streamlit run app.py
```

Then open the local URL shown by Streamlit.

To see the clearest visual difference:

1. Select `Built-in demo image` in the sidebar.
2. Keep the default target size.
3. Click `Apply Seam Carving`.
4. Compare `Normal center crop` with `Advanced seam crop`.

## Testing

```bash
python -m pytest tests/ -v
python -m pytest tests/ --cov=src --cov-report=term-missing
```

## Deployment on Streamlit Cloud

1. Push this repository to GitHub.
2. Visit [Streamlit Community Cloud](https://share.streamlit.io/).
3. Select the repository and branch.
4. Set the main file path to `app.py`.
5. In Advanced settings, select Python 3.11 or newer.
6. Deploy. Streamlit Cloud installs `requirements.txt`.

The dependency ranges are intentionally Python-3.14-ready because Streamlit Cloud may default new deployments to the newest supported Python runtime. If Cloud ignores `runtime.txt` and uses Python 3.14, these packages still install from wheels instead of compiling old source distributions.

## Screenshots

Suggested screenshots after deployment:

- `assets/screenshots/upload.png`
- `assets/screenshots/built_in_demo.png`
- `assets/screenshots/seam_visualization.png`
- `assets/screenshots/result_comparison.png`
- `assets/screenshots/energy_map.png`

## Future Enhancements

- Forward energy seam carving to reduce edge artifacts.
- User-drawn protection masks.
- User-drawn object removal masks.
- Batch image processing from ZIP files.
- Incremental energy updates near removed seams.
- GPU acceleration with CuPy.
- FastAPI endpoint for programmatic resizing.

## Resume Bullet Points

- Built a content-aware image cropper using Seam Carving in Python, implementing Dynamic Programming over a Sobel energy map to identify and remove minimum-energy pixel paths.
- Engineered a modular computer vision pipeline with NumPy, OpenCV, Pillow, and Streamlit, including a normal-vs-advanced comparison demo, seam visualization, energy heatmaps, robust upload validation, and downloadable PNG/JPEG outputs.
- Added pytest coverage for energy generation, seam extraction, seam removal, image loading, visualization, and end-to-end resizing behavior.
