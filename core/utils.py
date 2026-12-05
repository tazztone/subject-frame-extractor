from __future__ import annotations

import functools
import inspect
import traceback
from typing import TYPE_CHECKING, Any, Callable, Optional

import numpy as np


def _setup_triton_mock():
    """Mocks the Triton library if it's missing (e.g., on Windows or non-CUDA environments)."""
    import sys
    import types
    from importlib.machinery import ModuleSpec
    from unittest.mock import MagicMock

    try:
        import triton  # noqa: F401

        return False
    except ImportError:
        pass

    mock_triton = types.ModuleType("triton")
    mock_triton.__spec__ = ModuleSpec("triton", None)
    mock_triton.__path__ = []
    setattr(mock_triton, "jit", lambda fn: fn)
    setattr(mock_triton, "language", types.ModuleType("triton.language"))

    class MockTL:
        constexpr = lambda x: x
        program_id = MagicMock(return_value=0)
        load = MagicMock(return_value=0)
        store = MagicMock()

    for attr in dir(MockTL):
        if not attr.startswith("_"):
            setattr(mock_triton.language, attr, getattr(MockTL, attr))

    sys.modules["triton"] = mock_triton
    sys.modules["triton.language"] = mock_triton.language
    return True


if TYPE_CHECKING:
    from core.models import AnalysisParameters, Scene


def _exception_to_failure(exc: Exception, logger: Any = None) -> Any:
    """Maps an exception to a standardized PipelineFailure and logs it."""
    from core.models import PipelineFailure

    if isinstance(exc, FileNotFoundError):
        msg = f"File not found: {exc}"
        if logger:
            logger.error(msg)
        return PipelineFailure(unified_log=f"[ERROR] {msg}", status_message="File not found", error_message=str(exc))

    if isinstance(exc, (ValueError, TypeError)):
        msg = f"Invalid input: {exc}"
        if logger:
            logger.error(msg)
        return PipelineFailure(unified_log=f"[ERROR] {msg}", status_message="Invalid input", error_message=str(exc))

    if isinstance(exc, RuntimeError):
        if "CUDA out of memory" in str(exc):
            if logger:
                logger.error("CUDA OOM")
            return PipelineFailure(
                unified_log="[ERROR] CUDA OOM", status_message="GPU memory error", error_message="CUDA out of memory"
            )
        msg = f"Runtime error: {exc}"
        if logger:
            logger.error(msg)
        return PipelineFailure(unified_log=f"[ERROR] {msg}", status_message="Processing error", error_message=str(exc))

    msg = f"Unexpected error: {exc}\n{traceback.format_exc()}"
    if logger:
        logger.critical(msg)
    else:
        print(f"CRITICAL: {msg}")
    return PipelineFailure(unified_log=f"[CRITICAL] {msg}", status_message="Critical error", error_message=str(exc))


def handle_common_errors(result_class_or_func: Any = None):
    """Decorator to catch common exceptions and return a standardized PipelineFailure or yield it if a generator."""
    from pydantic import BaseModel

    is_decorator_factory = result_class_or_func is None or (
        isinstance(result_class_or_func, type) and issubclass(result_class_or_func, BaseModel)
    )

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            logger = kwargs.get("logger")
            if not logger:
                context = kwargs.get("context")
                if context and hasattr(context, "logger"):
                    logger = context.logger
                else:
                    for arg in args:
                        if hasattr(arg, "logger"):
                            logger = arg.logger
                            break
                        if hasattr(arg, "critical") and hasattr(arg, "error"):
                            logger = arg
                            break

            if inspect.isgeneratorfunction(func):

                def gen_wrapper():
                    try:
                        yield from func(*args, **kwargs)
                    except Exception as e:
                        yield _exception_to_failure(e, logger)

                return gen_wrapper()

            try:
                return func(*args, **kwargs)
            except Exception as e:
                return _exception_to_failure(e, logger)

        return wrapper

    return decorator if is_decorator_factory else decorator(result_class_or_func)


def estimate_totals(params: "AnalysisParameters", video_info: dict, scenes: Optional[list["Scene"]]) -> dict:
    """Estimates the total work items for each pipeline stage."""
    total_frames = int(video_info.get("frame_count") or 0)
    method = params.method

    if method == "every_nth_frame":
        extraction_total = max(1, int(total_frames / max(1, params.nth_frame)))
    elif method == "all":
        extraction_total = total_frames
    elif method == "keyframes":
        # Heuristic: assume ~15% of frames are keyframes/cuts
        extraction_total = max(1, int(total_frames * 0.15))
    else:
        extraction_total = total_frames
    scenes_count = len(scenes or [])
    pre_analysis_total = max(0, scenes_count)
    propagation_total = 0
    if scenes:
        for sc in scenes:
            propagation_total += max(0, sc.end_frame - sc.start_frame + 1)
    return {"extraction": extraction_total, "pre_analysis": pre_analysis_total, "propagation": propagation_total}


def _to_json_safe(obj: Any) -> Any:
    """Recursively converts objects (NumPy types, Path, etc.) to JSON-serializable types."""
    from pathlib import Path

    from pydantic import BaseModel

    if isinstance(obj, dict):
        return {k: _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, BaseModel):
        return obj.model_dump()
    return obj
