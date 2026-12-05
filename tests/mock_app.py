import os
import sys
import time
import types
from pathlib import Path
from queue import Queue
from unittest.mock import MagicMock

# Ensure project root is in path
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Install mocks BEFORE any core/ui imports to prevent PortAudio, CUDA,
# and native library crashes in the mock app subprocess.
from tests.helpers.mock_env import install_mocks

_should_skip = os.environ.get("PYTEST_INTEGRATION_MODE") == "true" or "tests/ui" in " ".join(sys.argv)
if not _should_skip:
    install_mocks()

import gradio as gr
import numpy as np
from PIL import Image

import core.export
import core.face_clustering
import core.filtering
import core.fingerprint
import core.managers
import core.photo_utils
import core.utils
import core.xmp_writer

# Import core modules early for patching
import ui.app_ui
import ui.handlers.filtering_handler as fh
import ui.handlers.pipeline_handlers as ph
import ui.handlers.subject_handler as sh
from core.application_state import ApplicationState
from core.models import Scene
from core.pipelines import ExtractionPipeline

# --- 2. Pipeline Mock Logic ---


def get_mock_delay(default_seconds: float) -> float:
    if "tests/unit/" in os.environ.get("PYTEST_CURRENT_TEST", ""):
        return 0.0
    return default_seconds


def mock_extraction_run(self, tracker=None):
    output_dir = os.path.join(self.config.downloads_dir, "mock_video")
    os.makedirs(output_dir, exist_ok=True)
    thumb_dir = os.path.join(output_dir, "thumbs")
    os.makedirs(thumb_dir, exist_ok=True)
    for i in range(1, 11):
        thumb_path = os.path.join(thumb_dir, f"frame_{i:06d}.webp")
        if not os.path.exists(thumb_path):
            Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8)).save(thumb_path, "WEBP")

    import json

    frame_map = {i: f"frame_{i:06d}.webp" for i in range(1, 11)}
    with open(os.path.join(output_dir, "frame_map.json"), "w") as f:
        json.dump(list(frame_map.keys()), f)

    return {
        "done": True,
        "output_dir": output_dir,
        "video_path": "mock_video.mp4",
        "extracted_frames_dir_state": output_dir,
        "extracted_video_path_state": "mock_video.mp4",
        "unified_status": "Extraction Complete",
    }


def mock_pre_analysis_execution(event, context):
    from core.models import PreAnalysisResult

    scenes = [
        Scene(
            shot_id=1,
            start_frame=0,
            end_frame=25,
            status="included",
            filename="frame_000001.webp",
            seed_result={"bbox": [100, 100, 200, 200], "conf": 0.9},
            seed_metrics={"score": 0.9},
        ).model_dump()
    ]
    yield PreAnalysisResult(
        unified_log="Pre-Analysis Complete.",
        scenes=scenes,
        done=True,
        output_dir=event.output_folder,
        video_path=event.video_path,
    )


def mock_propagation_execution(event, context):
    from core.models import PropagationResult

    yield PropagationResult(
        unified_log="Propagation complete.",
        done=True,
        output_dir=event.output_folder,
    )


def mock_analysis_execution(event, context):
    from core.models import AnalysisResult

    yield AnalysisResult(
        unified_log="Analysis complete.",
        done=True,
        output_dir=event.output_folder,
    )


def mock_ingest_folder(folder_path, output_dir, recursive=False, thumbnails_only=True):
    return [{"id": "mock", "source": Path("test.jpg"), "preview": Path("test.jpg"), "type": "jpeg"}]


def mock_export_xmps_for_photos(photos, star_thresholds=None):
    return len(photos)


def mock_export_kept_frames(event, config, logger, progress_queue=None, cancel_event=None):
    return "Export Complete (MOCKED)"


# --- 3. Wrapper Mocks ---


def mock_extraction_wrapper(self, current_state: ApplicationState, *args, **kwargs):
    source_path = args[0] if args else None
    upload_video = args[1] if len(args) > 1 else None
    effective_source = source_path or upload_video
    if not effective_source:
        log_msg = "[ERROR] Please provide a Source Path"
        self.app.progress_queue.put({"log": log_msg})
        # Direct yield for immediate feedback in synchronous handlers,
        # though LogViewer will eventually refresh from queue.
        yield {
            self.app.components["unified_status"]: "⚠️ Failure in execute_extraction",
            self.app.components["unified_log"]: log_msg,
        }
        return

    is_mock = effective_source.endswith(".mp4") or effective_source == "/home/user/pics"
    if not is_mock and not os.path.exists(effective_source):
        log_msg = f"[ERROR] Source path does not exist: {effective_source}"
        self.app.progress_queue.put({"log": log_msg})
        yield {
            self.app.components["unified_status"]: "⚠️ Failure in execute_extraction",
            self.app.components["unified_log"]: log_msg,
        }
        return

    # Yield busy state
    yield {
        self.app.components["unified_status"]: "Mock Extraction",
        self.app.components["unified_log"]: "[INFO] Mock Extraction started...",
        self.app.components["cancel_button"]: gr.update(interactive=True),
    }

    # Small delay to ensure UI transition is detectable and allow cancel check
    delay = get_mock_delay(0.1)
    for _ in range(5):
        if delay > 0:
            time.sleep(delay)
        if self.app.cancel_event.is_set():
            self.app.cancel_event.clear()
            yield {
                self.app.components["unified_status"]: "⚠️ Extraction Cancelled",
                self.app.components["unified_log"]: "Cancelled by user.",
                self.app.components["cancel_button"]: gr.update(interactive=False),
            }
            return

    # Simulate extraction results that update the state
    new_state = current_state.model_copy()
    output_dir = os.path.join(self.config.downloads_dir, "mock_video")
    new_state.extracted_video_path = effective_source if effective_source.endswith(".mp4") else ""
    new_state.extracted_frames_dir = output_dir

    msg = """<div class="success-card"><h3>Extraction Complete</h3></div>"""

    self.logger.info("Extraction Complete.")
    yield {
        self.app.components["application_state"]: new_state,
        self.app.components["unified_status"]: msg,
        self.app.components["unified_log"]: "Extraction Complete.",
        self.app.components["cancel_button"]: gr.update(interactive=False),
    }


def mock_pre_analysis_wrapper(self, current_state: ApplicationState, *args, **kwargs):
    if not current_state.extracted_video_path and not current_state.extracted_frames_dir:
        log_msg = "[ERROR] No extracted video or frames directory found."
        self.app.progress_queue.put({"log": log_msg})
        yield {
            self.app.components["unified_status"]: "⚠️ Error: No extracted video or frames directory found.",
            self.app.components["unified_log"]: log_msg,
        }
        return

    # Ensure progress log is visible
    self.app.progress_queue.put({"log": "[INFO] Pre-Analysis Started (MOCKED)."})
    time.sleep(get_mock_delay(0.5))

    # Simulate success
    new_state = current_state.model_copy()
    output_dir = getattr(current_state, "extracted_frames_dir", "") or "/tmp/mock"
    new_state.scenes = [
        {
            "shot_id": 1,
            "start_frame": 0,
            "end_frame": 25,
            "status": "included",
            "rejection_reasons": [],
            "preview_path": os.path.join(output_dir, "thumbs", "frame_000001.webp"),
        }
    ]
    new_state.extracted_frames_dir = output_dir
    if not new_state.extracted_video_path:
        self.app.progress_queue.put({"log": "[INFO] Propagation is not needed for image folders."})

    msg = """<div class="success-card"><h3>Pre-Analysis Complete</h3></div>"""

    self.logger.info("Pre-Analysis Complete.")
    dummy_img = os.path.join(output_dir, "thumbs", "frame_000001.webp")
    yield {
        self.app.components["application_state"]: new_state,
        self.app.components["unified_status"]: msg,
        self.app.components["unified_log"]: "Pre-Analysis Complete.",
        self.app.components["scene_gallery"]: [(dummy_img, "Scene 1 (Included)")],
        self.app.components["scene_filter_status"]: "1 scenes found",
        self.app.components["propagate_masks_button"]: gr.update(visible=True, interactive=True),
        self.app.components["seeding_results_column"]: gr.update(visible=True),
        self.app.components["propagation_group"]: gr.update(visible=True),
    }


def mock_propagation_wrapper(self, current_state: ApplicationState, *args, **kwargs):
    print("[Mock] Running Propagation Wrapper")
    yield {
        self.app.components["unified_status"]: "Mock Propagation",
        self.app.components["unified_log"]: "[INFO] Mock Propagation started...",
        self.app.components["cancel_button"]: gr.update(interactive=True),
    }

    # Small delay to ensure UI transition is detectable and allow cancel check
    delay = get_mock_delay(0.1)
    for _ in range(5):
        if delay > 0:
            time.sleep(delay)
        if self.app.cancel_event.is_set():
            self.app.cancel_event.clear()
            yield {
                self.app.components["unified_status"]: "⚠️ Propagation Cancelled",
                self.app.components["unified_log"]: "Cancelled by user.",
                self.app.components["cancel_button"]: gr.update(interactive=False),
            }
            return

    new_state = current_state.model_copy()
    msg = """<div class="success-card"><h3>Mask Propagation Complete</h3></div>"""
    self.logger.info("Propagation Complete.")
    yield {
        self.app.components["application_state"]: new_state,
        self.app.components["unified_status"]: msg,
        self.app.components["unified_log"]: "Propagation Complete.",
        self.app.components["cancel_button"]: gr.update(interactive=False),
    }


def mock_analysis_wrapper(self, current_state: ApplicationState, *args, **kwargs):
    print("[Mock] Running Analysis Wrapper")
    time.sleep(get_mock_delay(0.5))
    new_state = current_state.model_copy()
    new_state.analysis_metadata_path = "mock_metadata.db"
    new_state.analysis_output_dir = current_state.extracted_frames_dir
    msg = """<div class="success-card"><h3>Analysis Complete</h3></div>"""
    self.logger.info("Analysis Complete.")
    yield {
        self.app.components["application_state"]: new_state,
        self.app.components["unified_status"]: msg,
        self.app.components["unified_log"]: "Analysis Complete.",
        self.app.components["filtering_tab"]: gr.update(interactive=True),
        self.app.components["export_button"]: gr.update(interactive=True),
        self.app.components["dry_run_button"]: gr.update(interactive=True),
    }


# --- 4. The Factory ---

_active_app = None


def get_active_app():
    return _active_app


def build_mock_app(downloads_dir=None):
    """Factory to create a fresh AppUI instance with all mocks applied."""
    global _active_app

    # 1. Class-level patches for methods called during __init__
    ui.app_ui.AppUI.preload_models = MagicMock(side_effect=lambda *args: None)

    ExtractionPipeline._run_impl = mock_extraction_run
    core.fingerprint.create_fingerprint = MagicMock(return_value={})
    core.fingerprint.save_fingerprint = MagicMock()
    core.utils.download_model = MagicMock()

    # Missing attributes for signature test
    core.photo_utils.ingest_folder = mock_ingest_folder
    core.xmp_writer.export_xmps_for_photos = mock_export_xmps_for_photos
    core.export.export_kept_frames = mock_export_kept_frames
    mock_dry_run = MagicMock(return_value="🔍 Dry Run: 10 / 10 frames would be exported.")
    core.export.dry_run_export = mock_dry_run

    # Patch bound imports in ui handlers
    fh.export_kept_frames = mock_export_kept_frames
    fh.dry_run_export = mock_dry_run

    mock_scan_faces = MagicMock(return_value=[])
    core.face_clustering.scan_faces_in_session = mock_scan_faces
    sh.scan_faces_in_session = mock_scan_faces

    mock_frames = [
        {
            "id": i,
            "filename": f"frame_{i:06d}.jpg",
            "metrics": {
                "quality_score": 90.0,
                "sharpness": 80.0,
            },
        }
        for i in range(10)
    ]
    mock_metric_values = {"quality_score": [90.0] * 10, "sharpness": [80.0] * 10}
    core.filtering.load_and_prep_filter_data = MagicMock(return_value=(mock_frames, mock_metric_values))

    # 2. Instantiate
    from core.config import Config
    from core.logger import AppLogger, setup_logging

    progress_queue = Queue()
    config = Config()
    if downloads_dir:
        config.downloads_dir = downloads_dir

    session_log_file = setup_logging(config, progress_queue=progress_queue)
    logger = AppLogger(config, session_log_file=session_log_file)
    import threading

    cancel_event = threading.Event()
    thumbnail_manager = MagicMock()
    thumbnail_manager.get.return_value = np.zeros((100, 100, 3), dtype=np.uint8)
    model_registry = MagicMock()

    app_instance = ui.app_ui.AppUI(config, logger, progress_queue, cancel_event, thumbnail_manager, model_registry)

    # 3. Instance-level patches for handlers (CRITICAL for component alignment)
    # We use __get__ to bind the function as a method to the instance
    app_instance.pipeline_handler.run_extraction_wrapper = mock_extraction_wrapper.__get__(
        app_instance.pipeline_handler, ph.PipelineHandler
    )
    app_instance.pipeline_handler.run_pre_analysis_wrapper = mock_pre_analysis_wrapper.__get__(
        app_instance.pipeline_handler, ph.PipelineHandler
    )
    app_instance.pipeline_handler.run_propagation_wrapper = mock_propagation_wrapper.__get__(
        app_instance.pipeline_handler, ph.PipelineHandler
    )
    app_instance.pipeline_handler.run_analysis_wrapper = mock_analysis_wrapper.__get__(
        app_instance.pipeline_handler, ph.PipelineHandler
    )

    # Wrap build_ui to add the reset button
    original_build_ui = app_instance.build_ui

    def build_ui_with_reset(self):
        demo = original_build_ui()
        with demo:
            with gr.Accordion("Tests (Experimental)", open=True, visible=True):
                reset_btn = gr.Button("Reset State (MOCKED)", variant="stop", elem_id="reset_state_button")

                def reset_handler():
                    app_instance.log_viewer.all_logs.clear()
                    app_instance.log_viewer.all_logs.append("[INFO] System Reset Ready.")
                    app_instance.cancel_event.clear()
                    while not progress_queue.empty():
                        try:
                            progress_queue.get_nowait()
                        except:
                            break
                    import shutil

                    mock_video_dir = os.path.join(app_instance.config.downloads_dir, "mock_video")
                    if os.path.exists(mock_video_dir):
                        try:
                            shutil.rmtree(mock_video_dir)
                        except Exception:
                            pass
                    return [
                        "[INFO] System Reset Ready.",  # unified_log
                        "System Reset Ready.",  # unified_status
                        ApplicationState(),  # application_state
                    ]

                reset_btn.click(
                    fn=reset_handler,
                    inputs=[],
                    outputs=[
                        app_instance.components["unified_log"],
                        app_instance.components["unified_status"],
                        app_instance.components["application_state"],
                    ],
                )
        return demo

    app_instance.build_ui = types.MethodType(build_ui_with_reset, app_instance)
    app_instance.build_ui()  # Populate components
    _active_app = app_instance
    return app_instance


if __name__ == "__main__":
    port = int(os.environ.get("APP_SERVER_PORT", 7860))
    app_ui = build_mock_app()
    demo = app_ui.build_ui()
    demo.launch(server_name="127.0.0.1", server_port=port)
