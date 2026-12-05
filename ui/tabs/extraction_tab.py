from __future__ import annotations

from typing import TYPE_CHECKING

import gradio as gr

if TYPE_CHECKING:
    from ui.app_ui import AppUI


def build_extraction_tab(app: "AppUI") -> None:
    """Creates the content for the 'Source' tab."""
    config = app.config
    app._create_section_header(
        "Step 1: Input & Extraction", "Select your video source and preferred processing method."
    )

    # 1. Source Selection
    with gr.Group():
        gr.Markdown("#### Source Selection")
        with gr.Tabs():
            with gr.Tab("Path / URL"):
                with gr.Row():
                    with gr.Column(scale=4):
                        app._reg(
                            "source_path",
                            app._create_component(
                                "source_input",
                                "textbox",
                                {
                                    "label": "Input Path or URL",
                                    "placeholder": "Paste YouTube URL or local path (file/folder)...",
                                    "show_label": True,
                                    "container": True,
                                    "max_lines": 3,
                                    "scale": 4,
                                    "elem_id": "source_input",
                                },
                            ),
                        )
                    with gr.Column(scale=1, min_width=150):
                        app._reg(
                            "max_resolution",
                            app._create_component(
                                "max_resolution",
                                "dropdown",
                                {
                                    "choices": app.MAX_RESOLUTION_CHOICES,
                                    "value": config.default_max_resolution,
                                    "label": "YouTube Res",
                                    "info": "Only for YouTube downloads.",
                                    "show_label": True,
                                    "container": True,
                                    "scale": 1,
                                    "elem_id": "max_resolution",
                                },
                            ),
                        )

            with gr.Tab("Upload File"):
                app._reg(
                    "upload_video",
                    app._create_component(
                        "upload_video_input",
                        "file",
                        {
                            "label": "Upload Video File",
                            "file_count": "multiple",
                            "file_types": ["video"],
                            "type": "filepath",
                            "height": 80,
                        },
                    ),
                )

    # 2. Strategy & Settings
    with gr.Group():
        gr.Markdown("#### Extraction Strategy")
        with gr.Row(equal_height=True):
            with gr.Column(scale=2):
                app._reg(
                    "method",
                    app._create_component(
                        "method_input",
                        "dropdown",
                        {
                            "choices": app.METHOD_CHOICES,
                            "value": config.default_method,
                            "label": "Extraction Method",
                            "info": "Selection method for frame anchors.",
                            "elem_id": "method_input",
                        },
                    ),
                )
            with gr.Column(scale=1):
                app._reg(
                    "scene_detect",
                    app._create_component(
                        "ext_scene_detect_input",
                        "checkbox",
                        {
                            "label": "Split by Scenes",
                            "value": config.default_scene_detect,
                            "info": "Divide video into distinct shots.",
                        },
                    ),
                )

        # Dynamic settings based on method
        with gr.Row():
            app._reg(
                "interval",
                app._create_component(
                    "interval_input",
                    "number",
                    {
                        "label": "Interval (seconds)",
                        "value": config.default_interval,
                        "minimum": 0.1,
                        "step": 0.1,
                        "visible": config.default_method == "interval",
                        "info": "Extract one frame every X seconds.",
                    },
                ),
            )
            app._reg(
                "nth_frame",
                app._create_component(
                    "nth_frame_input",
                    "number",
                    {
                        "label": "N-th Frame",
                        "value": config.default_nth_frame,
                        "minimum": 1,
                        "step": 1,
                        "visible": config.default_method in ["every_nth_frame", "nth_plus_keyframes"],
                        "info": "Extract every Nth frame (e.g., 10 = 10% sample).",
                    },
                ),
            )

    # 3. Advanced Settings (Hidden by default)
    with gr.Accordion("Advanced Processing Settings", open=False):
        with gr.Group(visible=True) as thumbnail_group:
            app.components["thumbnail_group"] = thumbnail_group
            app._reg(
                "thumb_megapixels",
                app._create_component(
                    "thumb_megapixels_input",
                    "slider",
                    {
                        "label": "Analysis Resolution (Megapixels)",
                        "minimum": 0.1,
                        "maximum": 2.0,
                        "step": 0.1,
                        "value": config.default_thumb_megapixels,
                        "info": "Lower is faster; 0.5 MP is usually optimal.",
                        "elem_id": "thumb_megapixels_input",
                    },
                ),
            )

    # 4. Action Area
    with gr.Row(elem_id="extraction_actions"):
        app.components["start_extraction_button"] = gr.Button(
            "🚀 Start Extraction", variant="primary", scale=2, size="lg", elem_id="start_extraction_button"
        )
