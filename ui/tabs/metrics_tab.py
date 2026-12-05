from __future__ import annotations

from typing import TYPE_CHECKING

import gradio as gr

if TYPE_CHECKING:
    from ui.app_ui import AppUI


def build_metrics_tab(app: "AppUI") -> None:
    """Creates the content for the 'Metrics' tab."""
    app._create_section_header("Step 4: Analysis Metrics", "Choose what properties to calculate for each frame.")

    with gr.Row():
        with gr.Column():
            with gr.Group():
                gr.Markdown("#### Visual Quality")
                app._reg(
                    "compute_quality_score",
                    app._create_component(
                        "compute_quality_score",
                        "checkbox",
                        {
                            "label": "Quality Score (Recommended)",
                            "value": True,
                            "info": "Composite score of sharpness, face visibility, and composition.",
                        },
                    ),
                )
                app._reg(
                    "compute_sharpness",
                    app._create_component(
                        "compute_sharpness",
                        "checkbox",
                        {"label": "Sharpness", "value": True, "info": "Detects blurriness and fine detail."},
                    ),
                )
                try:
                    import pyiqa

                    niqe_avail = pyiqa is not None
                except ImportError:
                    niqe_avail = False

                app._reg(
                    "compute_niqe",
                    app._create_component(
                        "compute_niqe",
                        "checkbox",
                        {
                            "label": "NIQE (Natural Image Quality)",
                            "value": False,
                            "interactive": niqe_avail,
                            "info": "No-reference image quality assessment. (Slow but accurate).",
                        },
                    ),
                )

        with gr.Column():
            with gr.Group():
                gr.Markdown("#### Subject & Content")
                app._reg(
                    "compute_face_sim",
                    app._create_component(
                        "compute_face_sim",
                        "checkbox",
                        {
                            "label": "Face Identity Match",
                            "value": True,
                            "info": "How much does the face look like the reference?",
                        },
                    ),
                )
                app._reg(
                    "compute_eyes_open",
                    app._create_component(
                        "compute_eyes_open",
                        "checkbox",
                        {
                            "label": "Eyes Open Score",
                            "value": True,
                            "info": "Detects blinking (1.0 = Open, 0.0 = Closed).",
                        },
                    ),
                )
                app._reg(
                    "compute_subject_mask_area",
                    app._create_component(
                        "compute_subject_mask_area",
                        "checkbox",
                        {
                            "label": "Subject Size (%)",
                            "value": True,
                            "info": "Percentage of the frame occupied by the subject.",
                        },
                    ),
                )

        with gr.Column():
            with gr.Group():
                gr.Markdown("#### Geometry & Composition")
                app._reg(
                    "compute_yaw",
                    app._create_component(
                        "compute_yaw",
                        "checkbox",
                        {
                            "label": "Head Yaw (L/R)",
                            "value": False,
                            "info": "Head rotation: Left vs Right profile.",
                        },
                    ),
                )
                app._reg(
                    "compute_pitch",
                    app._create_component(
                        "compute_pitch",
                        "checkbox",
                        {
                            "label": "Head Pitch (Up/Down)",
                            "value": False,
                            "info": "Head rotation: Looking up vs down.",
                        },
                    ),
                )

    with gr.Accordion("Advanced / Legacy Metrics", open=False):
        with gr.Row():
            with gr.Column():
                app._reg(
                    "compute_edge_strength",
                    app._create_component(
                        "compute_edge_strength",
                        "checkbox",
                        {"label": "Edge Strength", "value": False, "info": "Overall contrast of edges."},
                    ),
                )
                app._reg(
                    "compute_contrast",
                    app._create_component(
                        "compute_contrast",
                        "checkbox",
                        {"label": "Contrast", "value": False, "info": "Luma variance."},
                    ),
                )
            with gr.Column():
                app._reg(
                    "compute_brightness",
                    app._create_component(
                        "compute_brightness",
                        "checkbox",
                        {"label": "Brightness", "value": False, "info": "Average pixel intensity."},
                    ),
                )
                app._reg(
                    "compute_entropy",
                    app._create_component(
                        "compute_entropy",
                        "checkbox",
                        {"label": "Entropy", "value": False, "info": "Information density."},
                    ),
                )

    with gr.Accordion("Deduplication Preparation", open=False):
        app._reg(
            "compute_phash",
            app._create_component(
                "compute_phash",
                "checkbox",
                {
                    "label": "Compute Perceptual Hash (p-Hash)",
                    "value": True,
                    "info": "Required for identifying duplicate frames later.",
                },
            ),
        )

    app.components["start_analysis_button"] = gr.Button(
        "Run Analysis", variant="primary", size="lg", elem_id="start_analysis_button"
    )
