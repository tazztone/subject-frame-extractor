"""
Tests for system health diagnostics.
"""

from unittest.mock import MagicMock, patch

from core.system_health import check_dependencies, check_environment, check_paths_and_assets


def test_check_environment():
    from tests.conftest import _torch_mod

    with (
        patch("core.system_health.torch", _torch_mod),
        patch("core.system_health.torch.cuda.is_available", return_value=True),
        patch("core.system_health.torch.cuda.get_device_name", return_value="Test GPU"),
        patch("core.system_health.torch.version.cuda", "12.1"),
    ):
        report = check_environment()
        assert any("CUDA: OK" in line for line in report)
        assert any("CUDA: OK" in line for line in report)
        assert any("Test GPU" in line for line in report)


def test_check_environment_no_cuda():
    from tests.conftest import _torch_mod

    with (
        patch("core.system_health.torch", _torch_mod),
        patch("core.system_health.torch.cuda.is_available", return_value=False),
    ):
        report = check_environment()
        assert any("Running in CPU mode" in line for line in report)
        assert any("Running in CPU mode" in line for line in report)


def test_check_dependencies():
    report = check_dependencies()
    assert any("gradio: OK" in line for line in report)


def test_check_paths_and_assets():
    config = MagicMock()
    config.models_dir = "models"
    with patch("shutil.which", return_value="/usr/bin/exiftool"), patch("subprocess.run") as mock_run:
        mock_run.return_value.stdout = "12.30"
        report = check_paths_and_assets(config)
        assert any("ExifTool: OK" in line for line in report)


def test_generate_full_diagnostic_report():
    config = MagicMock()
    config.models_dir = "models"
    logger = MagicMock()
    queue = MagicMock()
    cancel = MagicMock()
    tm = MagicMock()
    with patch("shutil.which", return_value=None):
        from core.system_health import generate_full_diagnostic_report

        gen = generate_full_diagnostic_report(config, logger, queue, cancel, tm, False)
        report = next(gen)
        assert "--- System Diagnostics Report ---" in report
        assert "[SECTION 1: System & Environment]" in report
        assert "[SECTION 3: Paths & Assets]" in report


def test_check_environment_torch_exception():
    from tests.conftest import _torch_mod

    with (
        patch("core.system_health.torch", _torch_mod),
        patch("core.system_health.torch.cuda.is_available", side_effect=Exception("Torch Crash")),
    ):
        from core.system_health import check_environment

        report = check_environment()
        assert any("PyTorch/CUDA Check: FAILED" in line for line in report)


def test_memory_watchdog_start_enabled():

    from core.system_health import MemoryWatchdog

    config = MagicMock()
    config.monitoring_memory_watchdog_enabled = True
    logger = MagicMock()

    watchdog = MemoryWatchdog(config, logger)

    with patch("threading.Thread") as mock_thread_class:
        mock_thread_instance = MagicMock()
        mock_thread_class.return_value = mock_thread_instance

        watchdog.start()

        # Check if stop_event was cleared
        assert not watchdog.stop_event.is_set()

        # Check if thread was created correctly
        mock_thread_class.assert_called_once_with(target=watchdog._run, daemon=True)

        # Check if thread was started
        mock_thread_instance.start.assert_called_once()

        # Check if logger was called
        logger.info.assert_called_once_with("Memory watchdog started.", component="monitor")


def test_memory_watchdog_start_disabled():
    from core.system_health import MemoryWatchdog

    config = MagicMock()
    config.monitoring_memory_watchdog_enabled = False
    logger = MagicMock()

    watchdog = MemoryWatchdog(config, logger)

    with patch("threading.Thread") as mock_thread_class:
        watchdog.start()

        # Thread should not be created if disabled
        mock_thread_class.assert_not_called()
        # Logger should not be called
        logger.info.assert_not_called()
