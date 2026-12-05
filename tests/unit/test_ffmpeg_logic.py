import subprocess
from unittest.mock import MagicMock, patch

from core.scene_utils.ffmpeg import _cleanup_partial_export, perform_ffmpeg_export


def test_perform_ffmpeg_export_empty_frames(tmp_path):
    """Empty frame list returns (True, None) without spawning ffmpeg."""
    with patch("subprocess.Popen") as mock_popen:
        success, stderr = perform_ffmpeg_export("test.mp4", [], tmp_path / "export", MagicMock())
        assert (success, stderr) == (True, None)
        mock_popen.assert_not_called()


def test_perform_ffmpeg_export_success(tmp_path):
    """Happy path builds select filter and returns (True, None)."""
    logger = MagicMock()
    export_dir = tmp_path / "export"

    with patch("subprocess.Popen") as mock_popen:
        process = MagicMock()
        process.returncode = 0
        process.communicate.return_value = ("", "")
        mock_popen.return_value = process

        success, stderr = perform_ffmpeg_export("video.mp4", [1, 5], export_dir, logger)
        assert (success, stderr) == (True, None)
        cmd = mock_popen.call_args[0][0]
        assert "select='eq(n,1)+eq(n,5)'" in cmd
        assert export_dir.exists()


def test_perform_ffmpeg_export_popen_oserror(tmp_path):
    """Popen OSError returns (False, msg) and removes partial frame files."""
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    partial_file = export_dir / "frame_000001.png"
    partial_file.touch()

    with patch("subprocess.Popen", side_effect=OSError("ffmpeg not found")):
        success, err = perform_ffmpeg_export("video.mp4", [1], export_dir, MagicMock())
        assert success is False
        assert "ffmpeg not found" in (err or "")
        assert not partial_file.exists()


def test_cleanup_partial_export_missing_dir(tmp_path):
    """_cleanup_partial_export handles missing directories cleanly."""
    _cleanup_partial_export(tmp_path / "does_not_exist")


def test_perform_ffmpeg_export_timeout(tmp_path):
    """Test perform_ffmpeg_export handling of timeout and cleanup."""
    logger = MagicMock()
    video_path = "test.mp4"
    frames = [1, 2, 3]
    export_dir = tmp_path / "export"
    export_dir.mkdir()

    # Create a partial file
    partial_file = export_dir / "frame_000001.png"
    partial_file.touch()

    with patch("subprocess.Popen") as mock_popen:
        process = MagicMock()
        process.communicate.side_effect = [subprocess.TimeoutExpired(cmd=["ffmpeg"], timeout=1), ("", "")]
        mock_popen.return_value = process

        success, stderr = perform_ffmpeg_export(video_path, frames, export_dir, logger, timeout=1)

        assert success is False
        assert "timed out" in stderr.lower()
        process.kill.assert_called()
        # Verify cleanup of frame_*.png
        assert not partial_file.exists()


def test_perform_ffmpeg_export_failure(tmp_path):
    """Test perform_ffmpeg_export handling of non-zero exit code and cleanup."""
    logger = MagicMock()
    video_path = "test.mp4"
    frames = [1, 2, 3]
    export_dir = tmp_path / "export"
    export_dir.mkdir()

    partial_file = export_dir / "frame_000001.png"
    partial_file.touch()

    with patch("subprocess.Popen") as mock_popen:
        process = MagicMock()
        process.returncode = 1
        process.communicate.return_value = ("", "FFmpeg failed")
        mock_popen.return_value = process

        success, stderr = perform_ffmpeg_export(video_path, frames, export_dir, logger)

        assert success is False
        assert "FFmpeg failed" in stderr
        # Verify cleanup
        assert not partial_file.exists()
