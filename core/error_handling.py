"""
Error Handling Infrastructure for Frame Extractor & Analyzer
"""

import functools
import time
import traceback
from typing import TYPE_CHECKING, Any, Callable, Optional

from core.logger import log_with_component

if TYPE_CHECKING:
    from core.logger import LoggerLike


class ErrorHandler:
    def __init__(self, logger: "LoggerLike", max_attempts: int, backoff_seconds: list):
        """
        Initializes the ErrorHandler.

        Args:
            logger: Application logger.
            max_attempts: Default maximum retry attempts.
            backoff_seconds: List of backoff delays in seconds.
        """
        self.logger = logger
        self.max_attempts = max_attempts
        self.backoff_seconds = backoff_seconds

    def with_retry(
        self,
        max_attempts: Optional[int] = None,
        backoff_seconds: Optional[list] = None,
        recoverable_exceptions: tuple = (Exception,),
    ):
        """
        Decorator that retries the function call upon failure.

        Args:
            max_attempts: Maximum number of attempts.
            backoff_seconds: List of backoff times between retries.
            recoverable_exceptions: Tuple of exceptions to catch and retry.

        Returns:
            Decorated function.
        """
        max_attempts = max_attempts or self.max_attempts
        backoff_seconds = backoff_seconds or self.backoff_seconds

        def decorator(func: Callable) -> Callable:
            @functools.wraps(func)
            def wrapper(*args, **kwargs) -> Any:
                last_exception = None
                for attempt in range(max_attempts):
                    try:
                        return func(*args, **kwargs)
                    except recoverable_exceptions as e:
                        last_exception = e
                        if attempt < max_attempts - 1:
                            sleep_time = backoff_seconds[min(attempt, len(backoff_seconds) - 1)]
                            log_with_component(
                                self.logger,
                                "warning",
                                f"Attempt {attempt + 1} failed, retrying in {sleep_time}s: {str(e)}",
                                component="error_handler",
                            )
                            time.sleep(sleep_time)
                        else:
                            log_with_component(
                                self.logger,
                                "error",
                                f"All retry attempts failed for {func.__name__}: {str(e)}",
                                component="error_handler",
                                stack_trace=traceback.format_exc(),
                            )
                if last_exception:
                    raise last_exception

            return wrapper

        return decorator
