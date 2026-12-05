"""
Tests for AppUI handlers and state management.

These tests verify that AppUI methods correctly handle the consolidated
ApplicationState and perform UI updates as expected.
"""

from unittest.mock import MagicMock, patch

import pytest

from core.models import AnalysisResult, ExtractionResult, PreAnalysisResult, PropagationResult
from ui.app_ui import ApplicationState, AppUI


class TestAppUIHandlers:
    """Tests for AppUI event handlers."""

    @pytest.fixture
    def test_list_images(self, tmp_path, mock_config):
        mock_config.utility_image_extensions = [".jpg", ".png", ".webp"]
        # Create some dummy image files
        (tmp_path / "image1.jpg").touch()
        (tmp_path / "image2.png").touch()
        (tmp_path / "document.pdf").touch()
        (tmp_path / "image3.webp").touch()
        (tmp_path / "subdir").mkdir()
        (tmp_path / "subdir" / "image4.jpg").touch()
        return tmp_path

    @pytest.fixture
    def app_ui(
        self,
        mock_config,
        mock_logger,
        mock_thumbnail_manager,
        mock_model_registry,
        mock_progress_queue,
        mock_cancel_event,
    ):
        """Create an AppUI instance for testing."""
        app = AppUI(
            config=mock_config,
            logger=mock_logger,
            progress_queue=mock_progress_queue,
            cancel_event=mock_cancel_event,
            thumbnail_manager=mock_thumbnail_manager,
            model_registry=mock_model_registry,
        )
        # Manually initialize critical components for testing
        app.components["application_state"] = MagicMock()
        app.components["unified_log"] = MagicMock()
        app.components["unified_status"] = MagicMock()
        app.components["main_tabs"] = MagicMock()
        # app.components["stepper"] = MagicMock() # Removed from UI
        app.components["seeding_results_column"] = MagicMock()
        app.components["propagation_group"] = MagicMock()
        app.components["propagate_masks_button"] = MagicMock()
        app.components["scene_filter_status"] = MagicMock()
        app.components["scene_gallery"] = MagicMock()
        app.components["total_pages_label"] = MagicMock()
        app.components["page_number_input"] = MagicMock()
        app.components["filtering_tab"] = MagicMock()
        app.components["export_button"] = MagicMock()
        app.components["dry_run_button"] = MagicMock()
        app.components["metric_sliders"] = {}
        app.components["metric_accs"] = {}
        return app

    def test_on_extraction_success(self, app_ui):
        """Test _on_extraction_success updates ApplicationState correctly."""
        current_state = ApplicationState()
        result = ExtractionResult(
            unified_log="Extraction Complete",
            video_path="/path/to/video.mp4",
            output_dir="/path/to/frames",
        )

        updates = app_ui.pipeline_handler._on_extraction_success(result, current_state)

        new_state = updates[app_ui.components["application_state"]]
        assert new_state.extracted_video_path == "/path/to/video.mp4"
        assert new_state.extracted_frames_dir == "/path/to/frames"

    def test_on_pre_analysis_success(self, app_ui):
        """Test _on_pre_analysis_success updates ApplicationState correctly."""
        current_state = ApplicationState(extracted_video_path="/path/to/video.mp4")
        result = PreAnalysisResult(
            unified_log="Pre-analysis complete.",
            scenes=[{"shot_id": 1, "start_frame": 0, "end_frame": 100}],
            output_dir="/test/output",
            video_path="/path/to/video.mp4",
        )

        updates = app_ui.pipeline_handler._on_pre_analysis_success(result, current_state)

        new_state = updates[app_ui.components["application_state"]]
        assert len(new_state.scenes) == 1
        assert new_state.analysis_output_dir == "/test/output"

    def test_on_propagation_success(self, app_ui):
        """Test _on_propagation_success returns the state."""
        current_state = ApplicationState(analysis_output_dir="/test")
        result = PropagationResult(
            unified_log="Propagation Complete",
            output_dir="/test",
        )

        updates = app_ui.pipeline_handler._on_propagation_success(result, current_state)

        assert updates[app_ui.components["application_state"]] == current_state

    def test_on_analysis_success(self, app_ui):
        """Test _on_analysis_success updates ApplicationState correctly."""
        current_state = ApplicationState()
        result = AnalysisResult(
            unified_log="Analysis Complete",
            metadata_path="/test/metadata.db",
            output_dir="/test",
        )

        updates = app_ui.pipeline_handler._on_analysis_success(result, current_state)

        new_state = updates[app_ui.components["application_state"]]
        assert new_state.analysis_metadata_path == "/test/metadata.db"

    def test_on_reset_filters(self, app_ui):
        """Test on_reset_filters resets ApplicationState, bounds, accordions, and pagination."""
        current_state = ApplicationState(smart_filter_enabled=True)
        slider_q = MagicMock()
        slider_q.label = "Quality Score (%)"
        slider_y = MagicMock()
        slider_y.label = "Yaw"
        app_ui.components["metric_sliders"] = {"quality_score_min": slider_q, "yaw_min": slider_y}
        app_ui.components["metric_accs"] = {"dedup": MagicMock(), "quality_score": MagicMock()}

        updates = app_ui.filtering_handler.on_reset_filters(current_state)

        assert len(updates) == 1 + 2 + 5 + 2 + 3
        new_state = updates[0]
        assert new_state.smart_filter_enabled is False
        assert updates[1]["label"] == "Quality Score"
        assert updates[1]["minimum"] == app_ui.config.filter_default_quality_score["min"]
        assert updates[1]["maximum"] == app_ui.config.filter_default_quality_score["max"]
        assert updates[-2] == "/ 1 pages"
        assert updates[-1]["value"] == "1"

    def test_on_filters_changed_wrapper(self, app_ui, tmp_path):
        """Test on_filters_changed_wrapper uses ApplicationState data."""
        with patch("ui.handlers.filtering_handler.on_filters_changed") as mock_on_filters:
            import sys

            print("MOCK:", mock_on_filters)
            print("ACTUAL IN MODULE:", sys.modules["ui.handlers.filtering_handler"].on_filters_changed)
            # Use a dictionary that behaves like the expected return
            mock_on_filters.return_value = {
                "filter_status_text": "OK",
                "results_gallery": {"value": []},
                "filter_total_pages_label": "Pages",
                "filter_page_number_input": "Page",
            }

            # Use a real path to pass FilterEvent validation
            out_dir = str(tmp_path / "analysis_out_handlers")
            (tmp_path / "analysis_out_handlers").mkdir()
            state = ApplicationState(all_frames_data=[{"f": 1}], analysis_output_dir=out_dir)

            slider_vals = [0.0, 0.0, 0.0]
            app_ui.components["metric_sliders"] = {
                "slider1": MagicMock(),
                "slider2": MagicMock(),
                "slider3": MagicMock(),
            }

            status, gallery_update, pages_label, page_input = app_ui.filtering_handler.on_filters_changed_wrapper(
                state, "Kept", "Score (Desc)", False, 0.6, False, 5, "pHash", "1", *slider_vals
            )

            assert str(status) == "OK"
            assert gallery_update["value"] == []
