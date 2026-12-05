from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import gradio as gr
import numpy as np

from core.application_state import ApplicationState
from core.events import ExportEvent, FilterEvent
from core.export import dry_run_export, export_kept_frames
from ui.decorators import safe_ui_callback
from ui.gallery_utils import auto_set_thresholds, on_filters_changed

if TYPE_CHECKING:
    from ui.app_ui import AppUI


class FilteringHandler:
    """
    Handles filtering logic, auto-thresholds, presets, and updates to the results gallery.
    Extracted from monolith app_ui.py to improve maintainability.
    """

    def __init__(self, app: "AppUI"):
        self.app = app
        self.config = app.config
        self.logger = app.logger
        self.thumbnail_manager = app.thumbnail_manager

    @safe_ui_callback("Preset Change")
    def on_preset_changed(self, preset_name: str) -> list[Any]:
        """Updates filter sliders when a preset is selected."""
        is_preset_active = preset_name != "None" and preset_name in self.app.FILTER_PRESETS
        final_updates = []
        slider_keys = sorted(self.app.components["metric_sliders"].keys())
        preset_values = self.app.FILTER_PRESETS.get(preset_name, {})
        for key in slider_keys:
            if is_preset_active and key in preset_values:
                val = preset_values[key]
            else:
                metric_key = re.sub(r"_(min|max)$", "", key)
                default_key = "default_max" if key.endswith("_max") else "default_min"
                val = getattr(self.config, f"filter_default_{metric_key}", {}).get(default_key, 0)

            # If Preset, enable smart mode (0-100) except angles
            if is_preset_active and "yaw" not in key and "pitch" not in key:
                final_updates.append(
                    gr.update(
                        minimum=0.0,
                        maximum=100.0,
                        step=1.0,
                        value=val,
                        label=f"{self.app.components['metric_sliders'][key].label.split('(')[0].strip()} (%)",
                    )
                )
            elif "yaw" in key or "pitch" in key:
                final_updates.append(gr.update(value=val))
            else:
                f_def = getattr(self.config, f"filter_default_{re.sub(r'_(min|max)$', '', key)}", {})
                final_updates.append(
                    gr.update(
                        minimum=f_def.get("min", 0),
                        maximum=f_def.get("max", 100),
                        step=f_def.get("step", 0.5),
                        value=val,
                        label=self.app.components["metric_sliders"][key].label.replace(" (%)", ""),
                    )
                )

        return [gr.update()] + final_updates + [gr.update(value=is_preset_active)]

    @safe_ui_callback("Filter Change")
    def on_filters_changed_wrapper(
        self,
        state: ApplicationState,
        gallery_view: str,
        sort_by: str,
        show_overlay: bool,
        overlay_alpha: float,
        require_face_match: bool,
        dedup_thresh: int,
        dedup_method_ui: str,
        page: str,
        *slider_values: float,
    ) -> tuple[str, Any, Any, Any]:
        """
        Updates the results gallery when filters change.
        """
        slider_keys = sorted(self.app.components["metric_sliders"].keys())
        assert len(slider_values) == len(slider_keys), (
            f"Expected {len(slider_keys)} slider values, got {len(slider_values)}"
        )

        all_frames_data = state.all_frames_data
        per_metric_values = state.per_metric_values
        output_dir = state.analysis_output_dir
        smart_mode_enabled = state.smart_filter_enabled

        slider_values_dict = {k: v for k, v in zip(slider_keys, slider_values)}
        if smart_mode_enabled and per_metric_values:
            for key, val in slider_values_dict.items():
                if "yaw" in key or "pitch" in key:
                    continue
                metric_data = per_metric_values.get(re.sub(r"_(min|max)$", "", key))
                if metric_data:
                    try:
                        slider_values_dict[key] = float(np.percentile(np.array(metric_data), val))
                    except Exception:
                        pass

        dedup_method = self.app._map_dedup_method(dedup_method_ui)

        try:
            page_num = int(page)
        except (ValueError, TypeError):
            page_num = 1

        result = on_filters_changed(
            FilterEvent(
                all_frames_data=all_frames_data or [],
                per_metric_values=per_metric_values,
                output_dir=output_dir,
                gallery_view=gallery_view,
                sort_by=sort_by,
                show_overlay=show_overlay,
                overlay_alpha=overlay_alpha,
                require_face_match=require_face_match,
                dedup_thresh=dedup_thresh,
                slider_values=slider_values_dict,
                dedup_method=dedup_method,
                page=page_num,
            ),
            self.thumbnail_manager,
            self.config,
            self.logger,
        )
        return (
            result["filter_status_text"],
            result["results_gallery"],
            result["filter_total_pages_label"],
            result["filter_page_number_input"],
        )

    @safe_ui_callback("Reset Filters")
    def on_reset_filters(self, state: ApplicationState) -> tuple:
        """Resets all filter settings to their defaults."""
        c = self.app.components
        slider_keys = sorted(c["metric_sliders"].keys())
        slider_updates = []
        for key in slider_keys:
            metric_key = re.sub(r"_(min|max)$", "", key)
            default_key = "default_max" if key.endswith("_max") else "default_min"
            val = getattr(self.config, f"filter_default_{metric_key}", {}).get(default_key, 0)
            slider_updates.append(gr.update(value=val))

        acc_updates = []
        for key in sorted(c["metric_accs"].keys()):
            acc_updates.append(gr.update(open=(key == "quality_score")))

        new_state = state.model_copy()
        new_state.smart_filter_enabled = False

        return tuple(
            [new_state]
            + slider_updates
            + [5, False, "Filters Reset.", gr.update(), "Fast (pHash)"]
            + acc_updates
            + [False]
        )

    @safe_ui_callback("Auto Thresholds")
    def on_auto_set_thresholds(self, per_metric_values: dict, p: int, *checkbox_values: bool) -> list[Any]:
        """Automatically sets filter thresholds based on data percentiles."""
        slider_keys = sorted(self.app.components["metric_sliders"].keys())
        auto_threshold_cbs_keys = sorted(self.app.components["metric_auto_threshold_cbs"].keys())

        assert len(checkbox_values) == len(auto_threshold_cbs_keys), (
            f"Expected {len(auto_threshold_cbs_keys)} checkbox values, got {len(checkbox_values)}"
        )

        selected_metrics = [
            metric_name for metric_name, is_selected in zip(auto_threshold_cbs_keys, checkbox_values) if is_selected
        ]
        updates = auto_set_thresholds(per_metric_values, p, slider_keys, selected_metrics)
        return [updates.get(f"slider_{key}", gr.update()) for key in slider_keys]

    def _get_smart_mode_updates(self, is_enabled: bool) -> list[Any]:
        """Calculates slider updates when toggling 'Smart Mode'."""
        updates = []
        c = self.app.components
        slider_keys = sorted(c["metric_sliders"].keys())
        for key in slider_keys:
            if "yaw" in key or "pitch" in key:
                updates.append(gr.update())
                continue
            if is_enabled:
                updates.append(
                    gr.update(
                        minimum=0.0,
                        maximum=100.0,
                        step=1.0,
                        label=f"{c['metric_sliders'][key].label.split('(')[0].strip()} (%)",
                    )
                )
            else:
                metric_key = re.sub(r"_(min|max)$", "", key)
                f_def = getattr(self.config, f"filter_default_{metric_key}", {})
                label = c["metric_sliders"][key].label.replace(" (%)", "")
                updates.append(
                    gr.update(
                        minimum=f_def.get("min", 0),
                        maximum=f_def.get("max", 100),
                        step=f_def.get("step", 0.5),
                        label=label,
                    )
                )
        return updates

    def _load_frames_into_state(self, state: ApplicationState) -> ApplicationState:
        """Load frame metadata from the analysis DB into state. Returns a new state copy."""
        output_dir = state.analysis_output_dir
        if not output_dir:
            return state

        from core.filtering import load_and_prep_filter_data

        all_frames, metric_values = load_and_prep_filter_data(output_dir, self.app._get_all_filter_keys, self.config)
        self.logger.info(f"[Filtering] Loaded {len(all_frames)} frames from {output_dir}")

        return state.model_copy(
            update={
                "all_frames_data": all_frames,
                "per_metric_values": metric_values,
                "analysis_output_dir": output_dir,  # Ensure consistency
            }
        )

    def setup_handlers(self):
        """Configures event handlers for the filtering and export tab."""
        c = self.app.components
        slider_keys, slider_comps = (
            sorted(c["metric_sliders"].keys()),
            [c["metric_sliders"][k] for k in sorted(c["metric_sliders"].keys())],
        )
        fast_filter_inputs = [
            c["application_state"],
            c["gallery_view_toggle"],
            c["gallery_sort_dropdown"],
            c["show_mask_overlay_input"],
            c["overlay_alpha_slider"],
            c["require_face_match_input"],
            c["dedup_thresh_input"],
            c["dedup_method_input"],
            c["filter_page_number_input"],
        ] + slider_comps
        fast_filter_outputs = [
            c["filter_status_text"],
            c["results_gallery"],
            c["filter_total_pages_label"],
            c["filter_page_number_input"],
        ]

        def on_filter_next_page(
            state,
            gallery_view,
            sort_by,
            show_overlay,
            overlay_alpha,
            require_face_match,
            dedup_thresh,
            dedup_method_ui,
            current_page,
            *slider_values,
        ):
            try:
                page = int(current_page) + 1
            except Exception:
                page = 1
            return self.on_filters_changed_wrapper(
                state,
                gallery_view,
                sort_by,
                show_overlay,
                overlay_alpha,
                require_face_match,
                dedup_thresh,
                dedup_method_ui,
                str(page),
                *slider_values,
            )

        def on_filter_prev_page(
            state,
            gallery_view,
            sort_by,
            show_overlay,
            overlay_alpha,
            require_face_match,
            dedup_thresh,
            dedup_method_ui,
            current_page,
            *slider_values,
        ):
            try:
                page = max(1, int(current_page) - 1)
            except Exception:
                page = 1
            return self.on_filters_changed_wrapper(
                state,
                gallery_view,
                sort_by,
                show_overlay,
                overlay_alpha,
                require_face_match,
                dedup_thresh,
                dedup_method_ui,
                str(page),
                *slider_values,
            )

        c["filter_next_page_button"].click(on_filter_next_page, fast_filter_inputs, fast_filter_outputs)
        c["filter_prev_page_button"].click(on_filter_prev_page, fast_filter_inputs, fast_filter_outputs)

        def on_filter_page_change(
            state,
            gallery_view,
            sort_by,
            show_overlay,
            overlay_alpha,
            require_face_match,
            dedup_thresh,
            dedup_method_ui,
            current_page,
            *slider_values,
        ):
            return self.on_filters_changed_wrapper(
                state,
                gallery_view,
                sort_by,
                show_overlay,
                overlay_alpha,
                require_face_match,
                dedup_thresh,
                dedup_method_ui,
                current_page,
                *slider_values,
            )

        c["filter_page_number_input"].change(on_filter_page_change, fast_filter_inputs, fast_filter_outputs)

        c["smart_filter_checkbox"].change(
            lambda state, e: (
                state.model_copy(update={"smart_filter_enabled": e}),
                *self._get_smart_mode_updates(e),
                f"Smart Mode: {'On' if e else 'Off'}",
            ),
            inputs=[c["application_state"], c["smart_filter_checkbox"]],
            outputs=[c["application_state"]] + slider_comps + [c["filter_status_text"]],
        )

        for control in slider_comps + [
            c["dedup_thresh_input"],
            c["gallery_view_toggle"],
            c["gallery_sort_dropdown"],
            c["show_mask_overlay_input"],
            c["overlay_alpha_slider"],
            c["require_face_match_input"],
            c["dedup_method_input"],
        ]:
            (
                control.release
                if hasattr(control, "release")
                else control.input
                if hasattr(control, "input")
                else control.change
            )(self.on_filters_changed_wrapper, fast_filter_inputs, fast_filter_outputs)

        load_outputs = (
            [
                c["application_state"],
                c["filter_status_text"],
                c["results_gallery"],
                c.get("filter_total_pages_label"),
                c.get("filter_page_number_input"),
                c["results_group"],
                c["export_group"],
                c["export_button"],
                c["dry_run_button"],
            ]
            + [c["metric_plots"].get(k) for k in self.app._get_all_filter_keys() if c["metric_plots"].get(k)]
            + slider_comps
            + [c["require_face_match_input"]]
            + [c["metric_accs"].get(k) for k in sorted(c["metric_accs"].keys()) if c["metric_accs"].get(k)]
        )

        def load_and_trigger_update(state):
            output_dir = state.analysis_output_dir
            if not output_dir:
                return [gr.update()] * len(load_outputs)

            new_state = self._load_frames_into_state(state)
            all_frames = new_state.all_frames_data
            metric_values = new_state.per_metric_values

            from core.filtering import build_all_metric_svgs

            svgs = build_all_metric_svgs(metric_values, self.app._get_all_filter_keys, self.logger)

            updates = {
                c["application_state"]: new_state,
                c["results_group"]: gr.update(visible=True),
                c["export_group"]: gr.update(visible=True),
                c["export_button"]: gr.update(interactive=bool(all_frames)),
                c["dry_run_button"]: gr.update(interactive=bool(all_frames)),
            }
            for k in self.app._get_all_filter_keys():
                acc = c["metric_accs"].get(k)
                has_data = bool(k in metric_values and metric_values.get(k))
                if acc:
                    updates[acc] = gr.update(visible=has_data)
                if k in c["metric_plots"]:
                    updates[c["metric_plots"][k]] = gr.update(value=svgs.get(k, ""))

            slider_values_dict = {key: c["metric_sliders"][key].value for key in slider_keys}
            dedup_val = self.app._map_dedup_method(c["dedup_method_input"].value)
            filter_event = FilterEvent(
                all_frames_data=all_frames or [],
                per_metric_values=metric_values or {},
                output_dir=output_dir,
                gallery_view="Kept Frames",
                show_overlay=c["show_mask_overlay_input"].value,
                overlay_alpha=c["overlay_alpha_slider"].value,
                require_face_match=c["require_face_match_input"].value,
                dedup_thresh=c["dedup_thresh_input"].value,
                slider_values=slider_values_dict,
                dedup_method=dedup_val,
            )
            filter_updates = on_filters_changed(filter_event, self.thumbnail_manager, self.config, self.logger)
            updates.update(
                {
                    c["filter_status_text"]: filter_updates["filter_status_text"],
                    c["results_gallery"]: filter_updates["results_gallery"],
                    c.get("filter_total_pages_label"): filter_updates.get("filter_total_pages_label", gr.update()),
                    c.get("filter_page_number_input"): filter_updates.get("filter_page_number_input", gr.update()),
                }
            )
            return [updates.get(comp, gr.update()) for comp in load_outputs]

        c["filtering_tab"].select(load_and_trigger_update, [c["application_state"]], load_outputs)

        def auto_load_data(state: ApplicationState):
            if state.analysis_output_dir and state.all_frames_data is None and not self.app.is_busy:
                return load_and_trigger_update(state)
            return [gr.update()] * len(load_outputs)

        c["application_state"].change(auto_load_data, [c["application_state"]], load_outputs)

        c["export_button"].click(
            self.export_kept_frames_wrapper,
            [
                c["application_state"],
                c["enable_crop_input"],
                c["crop_ar_input"],
                c["crop_padding_input"],
                c["enable_xmp_export_input"],
                c["require_face_match_input"],
                c["dedup_thresh_input"],
                c["dedup_method_input"],
            ]
            + slider_comps,
            [c["application_state"], c["unified_status"]],
        )
        c["dry_run_button"].click(
            self.dry_run_export_wrapper,
            [
                c["application_state"],
                c["enable_crop_input"],
                c["crop_ar_input"],
                c["crop_padding_input"],
                c["enable_xmp_export_input"],
                c["require_face_match_input"],
                c["dedup_thresh_input"],
                c["dedup_method_input"],
            ]
            + slider_comps,
            [c["application_state"], c["unified_status"]],
        )

        # Reset Filters
        c["reset_filters_button"].click(
            self.on_reset_filters,
            [c["application_state"]],
            [c["application_state"]]
            + slider_comps
            + [
                c["dedup_thresh_input"],
                c["require_face_match_input"],
                c["filter_status_text"],
                c["results_gallery"],
                c["dedup_method_input"],
            ]
            + list(c["metric_accs"].values())
            + [c["smart_filter_checkbox"]]
            + [c["filter_total_pages_label"], c["filter_page_number_input"]],
        )

        # Auto Threshold
        c["apply_auto_button"].click(
            lambda state, p, *cbs: self.on_auto_set_thresholds(state.per_metric_values, p, *cbs),
            [c["application_state"], c["auto_pctl_input"]] + list(c["metric_auto_threshold_cbs"].values()),
            slider_comps,
        ).then(self.on_filters_changed_wrapper, fast_filter_inputs, fast_filter_outputs)

        # Preset
        c["filter_preset_dropdown"].change(
            self.on_preset_changed,
            [c["filter_preset_dropdown"]],
            [c["application_state"]]
            + slider_comps
            + [c["smart_filter_checkbox"]],  # Note: this is a bit broken as we need state to update
        ).then(self.on_filters_changed_wrapper, fast_filter_inputs, fast_filter_outputs)

        # Visual Diff
        c["calculate_diff_button"].click(
            self.calculate_visual_diff,
            [
                c["results_gallery"],
                c["application_state"],
                c["dedup_method_input"],
                c["dedup_thresh_input"],
                c["ssim_threshold_input"],
                c["lpips_threshold_input"],
            ],
            [c["visual_diff_image"]],
        ).then(lambda: gr.update(visible=True), None, c["visual_diff_image"])

    @safe_ui_callback("Visual Diff")
    def calculate_visual_diff(
        self,
        gallery: gr.Gallery,
        state: ApplicationState,
        dedup_method_ui: str,
        dedup_thresh: int,
        ssim_thresh: float,
        lpips_thresh: float,
    ) -> Optional[np.ndarray]:
        """Computes a side-by-side comparison image for duplicate inspection."""
        all_frames_data = state.all_frames_data
        if not all_frames_data or not gallery or not gallery.selection:  # type: ignore
            return None
        dedup_method = self.app._map_dedup_method(dedup_method_ui)

        selected_image_index = gallery.selection["index"]  # type: ignore
        selected_frame_data = all_frames_data[selected_image_index]
        duplicate_frame_data = None
        import imagehash

        for frame_data in all_frames_data:
            if frame_data["filename"] == selected_frame_data["filename"]:
                continue
            if "pHash" in dedup_method:
                hash1 = imagehash.hex_to_hash(selected_frame_data["phash"])
                hash2 = imagehash.hex_to_hash(frame_data["phash"])
                if hash1 - hash2 <= dedup_thresh:
                    duplicate_frame_data = frame_data
                    break

        if duplicate_frame_data:
            img1 = self.thumbnail_manager.get(
                Path(self.config.downloads_dir)
                / Path(selected_frame_data["filename"]).parent.name
                / "thumbs"
                / selected_frame_data["filename"]
            )
            img2 = self.thumbnail_manager.get(
                Path(self.config.downloads_dir)
                / Path(duplicate_frame_data["filename"]).parent.name
                / "thumbs"
                / duplicate_frame_data["filename"]
            )
            if img1 is not None and img2 is not None:
                h, w, _ = img1.shape
                comparison_image = np.zeros((h, w * 2, 3), dtype=np.uint8)
                comparison_image[:, :w] = img1
                comparison_image[:, w:] = img2
                return comparison_image
        return None

    def _prepare_export_event(
        self,
        state: ApplicationState,
        enable_crop: bool,
        crop_ars: str,
        crop_padding: int,
        enable_xmp_export: bool,
        require_face_match: bool,
        dedup_thresh: int,
        dedup_method_ui: str,
        *slider_values: float,
        context_label: str,
    ) -> tuple[ApplicationState, Optional[ExportEvent], Optional[dict]]:
        """Self-heals frame data from DB if needed and builds an ExportEvent."""
        if state.all_frames_data is None and state.analysis_output_dir:
            self.logger.info(f"[{context_label}] all_frames_data is None — loading from DB before export.")
            state = self._load_frames_into_state(state)

        c = self.app.components
        if not state.all_frames_data:
            return (
                state,
                None,
                {
                    c["application_state"]: state,
                    c["unified_status"]: "⚠️ No frames loaded. Run Analysis first.",
                },
            )

        slider_values_dict = dict(zip(sorted(c["metric_sliders"].keys()), slider_values))
        dedup_method = self.app._map_dedup_method(dedup_method_ui)
        filter_args: dict[str, Any] = {
            **slider_values_dict,
            "require_face_match": require_face_match,
            "dedup_thresh": dedup_thresh,
            "dedup_method": dedup_method,
            "enable_dedup": dedup_method != "None",
        }
        event = ExportEvent(
            all_frames_data=state.all_frames_data,
            output_dir=state.analysis_output_dir,
            video_path=state.extracted_video_path,
            enable_crop=enable_crop,
            crop_ars=crop_ars,
            crop_padding=crop_padding,
            enable_xmp_export=enable_xmp_export,
            filter_args=filter_args,
        )
        return state, event, None

    @safe_ui_callback("Export")
    def export_kept_frames_wrapper(
        self,
        state: ApplicationState,
        enable_crop: bool,
        crop_ars: str,
        crop_padding: int,
        enable_xmp_export: bool,
        require_face_match: bool,
        dedup_thresh: int,
        dedup_method_ui: str,
        *slider_values: float,
    ) -> dict:
        """Wrapper to execute the final frame export."""
        state, event, err_resp = self._prepare_export_event(
            state,
            enable_crop,
            crop_ars,
            crop_padding,
            enable_xmp_export,
            require_face_match,
            dedup_thresh,
            dedup_method_ui,
            *slider_values,
            context_label="Export",
        )
        if err_resp or event is None:
            return err_resp or {}
        msg = export_kept_frames(event, self.config, self.logger, self.app.progress_queue, self.app.cancel_event)
        return {self.app.components["application_state"]: state, self.app.components["unified_status"]: msg}

    @safe_ui_callback("Export Dry Run")
    def dry_run_export_wrapper(
        self,
        state: ApplicationState,
        enable_crop: bool,
        crop_ars: str,
        crop_padding: int,
        enable_xmp_export: bool,
        require_face_match: bool,
        dedup_thresh: int,
        dedup_method_ui: str,
        *slider_values: float,
    ) -> dict:
        """Wrapper to perform a dry run of the export."""
        state, event, err_resp = self._prepare_export_event(
            state,
            enable_crop,
            crop_ars,
            crop_padding,
            enable_xmp_export,
            require_face_match,
            dedup_thresh,
            dedup_method_ui,
            *slider_values,
            context_label="Dry Run",
        )
        if err_resp or event is None:
            return err_resp or {}
        msg = dry_run_export(event, self.config, self.logger)
        self.logger.info(msg)
        return {self.app.components["application_state"]: state, self.app.components["unified_status"]: msg}
