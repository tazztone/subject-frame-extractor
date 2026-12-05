from __future__ import annotations

from ui.tabs.extraction_tab import build_extraction_tab
from ui.tabs.filtering_tab import build_filtering_tab
from ui.tabs.metrics_tab import build_metrics_tab
from ui.tabs.scene_tab import build_scene_tab
from ui.tabs.subject_tab import build_subject_tab

__all__ = [
    "build_extraction_tab",
    "build_subject_tab",
    "build_scene_tab",
    "build_metrics_tab",
    "build_filtering_tab",
]
