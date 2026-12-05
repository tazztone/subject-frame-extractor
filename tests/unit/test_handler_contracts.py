from unittest.mock import MagicMock, patch

import gradio as gr
import pytest

from core.application_state import ApplicationState
from ui.app_ui import AppUI


@pytest.fixture
def mock_app():
    from core.config import Config

    config = Config()
    config.default_tracker_model_name = "sam3"
    config.models_dir = "/tmp/models"
    config.user_agent = "test"
    config.retry_max_attempts = 1
    config.retry_backoff_seconds = [1]
    config.default_max_resolution = "maximum available"
    config.default_method = "all"
    config.default_seed_strategy = "Largest Person"
    config.default_primary_seed_strategy = "🤖 Automatic Detection"
    config.default_face_model_name = "buffalo_l"
    config.debug = True
    config.gradio_auto_pctl_input = 50
    config.gradio_show_mask_overlay = True
    config.gradio_overlay_alpha = 0.5
    config.export_enable_crop = True
    config.export_crop_padding = 10
    config.export_crop_ars = "1:1, 9:16"
    config.default_require_face_match = True
    config.default_scene_detect = True
    config.default_interval = 1.0
    config.default_nth_frame = 10
    config.filter_default_quality_score = {"min": 0, "max": 100, "step": 1, "default_min": 50}
    config.default_subject_detector_model = "YOLO12l-Seg"
    config.default_subject_detector_class = "person"
    config.default_subject_detector_threshold = 0.3
    config.default_thumb_megapixels = 0.5
    config.default_pre_analysis_enabled = True
    config.default_pre_sample_nth = 1

    logger = MagicMock()
    progress_queue = MagicMock()
    cancel_event = MagicMock()
    thumbnail_manager = MagicMock()
    model_registry = MagicMock()

    # Mock return values for registry to return strings for component choices
    model_registry.get_tracker_names.return_value = ["sam3"]
    model_registry.get_tracker_vram_requirement.return_value = 4000
    model_registry.get_detector_names.return_value = ["YOLO12l-Seg", "YOLO26n"]

    with patch("torch.cuda.is_available", return_value=False, create=True):
        app = AppUI(config, logger, progress_queue, cancel_event, thumbnail_manager, model_registry)
        # Avoid thread startup
        with patch.object(app, "preload_models"):
            with gr.Blocks() as demo:
                app.build_ui()
                app._create_event_handlers()
            app.demo = demo
    return app


def _find_dep(demo, component, trigger_name: str):
    """Find dependency config and callable for a component trigger in Gradio demo."""
    comp_id = component._id
    dep_config = next(
        d for d in demo.config["dependencies"] if any(t[0] == comp_id and t[1] == trigger_name for t in d["targets"])
    )
    return dep_config, demo.fns[dep_config["id"]].fn


def test_pagination_contract(mock_app):
    """Verify that pagination handlers return exactly 4 values as wired."""
    dep_config, fn = _find_dep(mock_app.demo, mock_app.components["next_page_button"], "click")

    # Sanity check: verify wiring says 4 outputs
    assert len(dep_config["outputs"]) == 4

    # Inputs: [app_state, view, page_num]
    state = ApplicationState()
    result = fn(state, "All", "1")

    # Assert return count (app_state, items, pages_text, dropdown_update)
    assert isinstance(result, tuple)
    assert len(result) == 4
    assert isinstance(result[0], ApplicationState)


def test_reset_filters_contract(mock_app):
    """Verify reset_filters_button output arity and sorted accordion order."""
    dep_config, fn = _find_dep(mock_app.demo, mock_app.components["reset_filters_button"], "click")

    sorted_acc_ids = [
        mock_app.components["metric_accs"][k]._id for k in sorted(mock_app.components["metric_accs"].keys())
    ]
    output_ids = dep_config["outputs"]
    acc_positions = [output_ids.index(acc_id) for acc_id in sorted_acc_ids]
    assert acc_positions == sorted(acc_positions)

    result = fn(ApplicationState(smart_filter_enabled=True))
    assert isinstance(result, tuple)
    assert len(result) == len(output_ids)
    assert isinstance(result[0], ApplicationState)
    assert result[0].smart_filter_enabled is False


def test_smart_filter_checkbox_contract(mock_app):
    """Verify smart_filter_checkbox updates ApplicationState and matches output arity."""
    dep_config, fn = _find_dep(mock_app.demo, mock_app.components["smart_filter_checkbox"], "change")

    res_on = fn(ApplicationState(), True)
    assert len(res_on) == len(dep_config["outputs"])
    assert isinstance(res_on[0], ApplicationState)
    assert res_on[0].smart_filter_enabled is True

    res_off = fn(res_on[0], False)
    assert len(res_off) == len(dep_config["outputs"])
    assert res_off[0].smart_filter_enabled is False


def test_filter_preset_dropdown_contract(mock_app):
    """Verify filter_preset_dropdown updates smart_filter_enabled and matches output arity."""
    dep_config, fn = _find_dep(mock_app.demo, mock_app.components["filter_preset_dropdown"], "change")

    res_on = fn("Portrait/Selfie", ApplicationState())
    assert len(res_on) == len(dep_config["outputs"])
    assert isinstance(res_on[0], ApplicationState)
    assert res_on[0].smart_filter_enabled is True

    res_off = fn("None", res_on[0])
    assert len(res_off) == len(dep_config["outputs"])
    assert res_off[0].smart_filter_enabled is False


def test_apply_auto_threshold_contract(mock_app):
    """Verify apply_auto_button passes checkboxes in sorted key order and matches output arity."""
    dep_config, fn = _find_dep(mock_app.demo, mock_app.components["apply_auto_button"], "click")

    sorted_cb_ids = [
        mock_app.components["metric_auto_threshold_cbs"][k]._id
        for k in sorted(mock_app.components["metric_auto_threshold_cbs"].keys())
    ]
    assert dep_config["inputs"][2:] == sorted_cb_ids

    state = ApplicationState(per_metric_values={"quality_score": [10.0, 50.0, 90.0]})
    result = fn(state, 50, *([False] * len(sorted_cb_ids)))
    assert len(result) == len(dep_config["outputs"])


def test_pipeline_wrappers_yield_component_keys(mock_app):
    """Verify that pipeline wrappers yield dictionaries with component-object keys."""
    # We'll test run_extraction_wrapper as a representative
    state = ApplicationState()
    # Mock _run_pipeline to yield a dummy update
    with patch.object(mock_app, "_run_pipeline") as mock_run:
        # Yield a dict with a component key
        comp = mock_app.components["unified_status"]
        mock_run.return_value = [{"unified_status": "Starting...", comp: "Starting..."}]

        # The wrapper catch-block yields the error dict if it fails,
        # but here we test the normal flow yield
        gen = mock_app.pipeline_handler.run_extraction_wrapper(state)
        first_yield = next(gen)

        assert isinstance(first_yield, dict)
        # Verify keys are component objects, not just strings
        # (Though some internal updates might use strings, the final output to Gradio must use objects or be handled by _run_pipeline)
        # Our contract says PipelineHandler.on_success returns component objects.
        for key in first_yield.keys():
            if not isinstance(key, str):
                assert hasattr(key, "_id"), f"Key {key} should be a Gradio component object"
                assert key in mock_app.components.values()
