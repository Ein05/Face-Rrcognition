## Repository quick guide for AI coding agents

Target: a small face-detection + recognition project using ONNX models and OpenCV.

Keep this short — actions an AI agent should take first when editing this repo.

1) Big picture
- Entry point: `run.py` — reads an input image, calls `load_model()` and `frame_processor()` to detect and identify faces.
- Model loader: `load_model.py` — creates ONNX Runtime sessions (CUDA when available) and returns detector/recognizer objects.
- Detector: `models/scrfd.py` — SCRFD wrapper around an ONNX detector. Important methods: `detect(image, max_num)` and `forward()`.
- Recognizer: `models/arcface.py` — ArcFace embedding extractor. Use `__call__(image, kps)` to get 512-d embedding.
- Processing layer: `service/processing.py` builds gallery targets from `faces3/student_faces`. `service/frame_processor.py` handles per-frame detection → embedding → similarity matching → drawing.
- Config/consts: `c/cConst.py` centralizes paths, thresholds and other runtime values. Edit here to change model paths and thresholds.

2) Runtime & environment
- Models are ONNX files in `weights/` (det_10g.onnx, w600k_r50.onnx). Code initializes onnxruntime with `CUDAExecutionProvider` if available.
- Main dependencies are listed in `requirements.txt` (OpenCV, onnxruntime_gpu, numpy, flask, torch, scikit-image...). Use the same Python interpreter used for development; prefer virtualenv.

3) Typical developer flows (what to run)
- Process a single image (example flow): `python run.py` — `run.py` expects images under `input_images/` and writes to `output_images/` by default.
- Load models without GPU: edit `load_model.py` or `c/cConst.py` to pass CPU provider to ONNXRuntime if CUDA isn't available.

4) Project-specific conventions & patterns
- ONNX sessions may be passed into model wrappers (see `load_model.py` → SCRFD(session=...) and ArcFace(session=...)). When changing model loading, keep the session injection pattern to avoid duplicate session creation.
- `service/processing.py` expects a gallery layout: `faces3/student_faces/<label>/*` — each subfolder is a person label. New faces should be added under that structure.
- Similarity threshold: controlled by `similarity_thresh` in `c/cConst.py` (default 0.3). Tests and fixes that tune matching should reference this constant rather than hardcoding numbers.
- Visual helpers: `utils/helpers.py` contains drawing and alignment helpers. Prefer using `norm_crop_image()` before calling ArcFace to ensure consistent embeddings.

5) Editing guidance and examples (do this when changing models or behaviors)
- Changing model path: update `c/cConst.py` and ensure `weights/` contains the ONNX files. Keep provider list `['CUDAExecutionProvider','CPUExecutionProvider']` when creating sessions.
- Add a debug run: modify `run.py` to point `input_image_path` to a known image and call `process_single_image(...)` to quickly validate changes.
- When modifying detection logic, check `models/scrfd.py` for layout of outputs (outputs are grouped by stride and need postprocessing). Use `detect()` to get final boxes and keypoints.

6) Tests & quick checks (manual)
- Quick smoke test: run `python run.py` and observe printed logs + `output_images/processed_<name>` files.
- If ONNX fails to load, exception text is printed in `_initialize_model()` in `models/scrfd.py` — follow that stack for missing providers/unsupported ops.

7) Important files to inspect for changes
- `run.py` — high-level usage examples and input/output paths
- `load_model.py` — ONNX session creation and model wrapper instantiation
- `c/cConst.py` — paths and thresholds
- `service/processing.py` — gallery creation (embedding extraction for known faces)
- `service/frame_processor.py` — detection → recognition → drawing flow
- `models/scrfd.py`, `models/arcface.py`, `utils/helpers.py` — model and helper implementations

8) When adding features
- Preserve session-injection pattern: accept an ONNX session in model constructors to avoid duplicating sessions and to centralize provider selection in `load_model.py`.
- Keep gallery-building in `service/processing.py` — it is simple and synchronous: embedding every image in each label folder.

If anything above is unclear or you want more examples (unit tests, CI, or running without GPU), tell me which part to expand and I will iterate.
