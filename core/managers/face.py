from __future__ import annotations

from threading import local
from typing import TYPE_CHECKING, Any, Optional

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from core.logger import log_with_component

if TYPE_CHECKING:
    from insightface.app import FaceAnalysis

    from core.logger import AppLogger, LoggerLike

    from .registry import ModelRegistry

thread_local = local()


def get_face_landmarker(model_path: str, logger: "LoggerLike", model_registry: Optional["ModelRegistry"] = None) -> Any:
    """Returns a thread-local MediaPipe FaceLandmarker instance, utilizing model_registry when provided."""
    if model_registry is not None:
        return model_registry.get_face_landmarker(model_path, logger)

    if hasattr(thread_local, "face_landmarker_instance"):
        return thread_local.face_landmarker_instance

    log_with_component(
        logger, "info", "Initializing MediaPipe FaceLandmarker for new thread.", component="face_landmarker"
    )
    try:
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
        )
        detector = vision.FaceLandmarker.create_from_options(options)
        thread_local.face_landmarker_instance = detector
        log_with_component(
            logger,
            "success",
            "Face landmarker model initialized successfully for this thread.",
            component="face_landmarker",
        )
        return detector

    except Exception as e:
        log_with_component(
            logger,
            "error",
            f"Could not initialize MediaPipe face landmarker model. Error: {e}",
            component="face_landmarker",
        )
        raise RuntimeError("Could not initialize MediaPipe face landmarker model.") from e


def get_face_analyzer(
    model_name: str,
    models_path: str,
    det_size_tuple: tuple,
    logger: "AppLogger",
    model_registry: "ModelRegistry",
    device: str = "cpu",
) -> "FaceAnalysis":
    """Gets or loads the InsightFace FaceAnalysis app, with OOM handling."""
    from insightface.app import FaceAnalysis

    model_key = f"face_analyzer_{model_name}_{device}_{det_size_tuple}"

    def _loader():
        logger.info(f"Loading face model: {model_name} on device: {device}")
        try:
            is_cuda = device == "cuda"
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if is_cuda else ["CPUExecutionProvider"]
            analyzer = FaceAnalysis(name=model_name, root=models_path, providers=providers)
            analyzer.prepare(ctx_id=0 if is_cuda else -1, det_size=det_size_tuple)
            if hasattr(logger, "success"):
                logger.success(f"Face model loaded with {'CUDA' if is_cuda else 'CPU'}.")  # type: ignore
            else:
                logger.info(f"Face model loaded with {'CUDA' if is_cuda else 'CPU'}.")
            return analyzer
        except Exception as e:
            if "out of memory" in str(e) and device == "cuda":
                if hasattr(logger, "warning"):
                    logger.warning("CUDA OOM, retrying with CPU...")
                else:
                    logger.info("CUDA OOM, retrying with CPU...")
                try:
                    analyzer = FaceAnalysis(name=model_name, root=models_path, providers=["CPUExecutionProvider"])
                    analyzer.prepare(ctx_id=-1, det_size=det_size_tuple)
                    return analyzer
                except Exception as cpu_e:
                    logger.error(f"CPU fallback also failed: {cpu_e}")
                    raise RuntimeError(
                        f"Could not initialize face analysis model. CPU fallback also failed: {cpu_e}"
                    ) from cpu_e
            raise RuntimeError(f"Could not initialize face analysis model. Error: {e}") from e

    return model_registry.get_or_load(model_key, _loader)
