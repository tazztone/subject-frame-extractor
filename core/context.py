from __future__ import annotations

import threading
from dataclasses import dataclass, field
from queue import Queue
from typing import TYPE_CHECKING, Callable, Optional

if TYPE_CHECKING:
    from core.config import Config
    from core.logger import AppLogger
    from core.managers import ModelRegistry, ThumbnailManager


@dataclass
class AnalysisContext:
    """Bundles pipeline execution parameters to deepen interfaces and manage model lifecycles."""

    config: Config
    logger: AppLogger
    progress_queue: Queue
    cancel_event: threading.Event
    thumbnail_manager: ThumbnailManager
    model_registry: ModelRegistry
    cuda_available: bool
    progress: Optional[Callable] = None
    loaded_models: dict = field(default_factory=dict)
    pause_event: Optional[threading.Event] = None
