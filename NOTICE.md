# Third-party notices

Audit recorded 2026-12-26. Only official/original-author sources are used.
No code was copied from existing face-swap apps; pipeline principles were
reimplemented from the public InsightFace/FaceFusion behavior.

## ONNX Runtime (build-time dependency, not committed)
- Source: https://github.com/microsoft/onnxruntime , tag v1.32.0
- License: MIT
- How used: CI builds `onnxruntime.xcframework` (CoreML EP) from source with
  Microsoft's own `tools/ci_build/github/apple/build_apple_framework.py`;
  the binary is cached in Actions, never committed to this repo.
- Note: `microsoft/onnxruntime-swift-package-manager` returned 404 from
  2026-11-18 through 2026-12-26, hence the from-source build instead of SPM
  or an unverified mirror.

## XcodeGen (build-time tool)
- Source: https://github.com/yonaskolb/XcodeGen (installed via Homebrew in CI)
- License: MIT
- How used: generates the Xcode project from `project.yml`.

## Models (downloaded by the app at first launch, never committed/bundled)
- retinaface_10g.onnx, arcface_w600k_r50.onnx, inswapper_128_fp16.onnx
- Source: https://github.com/facefusion/facefusion-assets release `models-3.0.0`
  (FaceFusion official asset channel; model vendor InsightFace)
- License: InsightFace non-commercial research terms. Personal use only.
- SHA256 + official CRC32 `.hash` cross-check: see `FaceSwap/Resources/models.json`.
- The emap matrix is extracted at runtime from the downloaded inswapper
  model; it is not redistributed here.
