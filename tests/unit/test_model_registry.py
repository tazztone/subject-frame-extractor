import hashlib
import io
from unittest.mock import MagicMock, patch

import pytest

from core.io_utils import _compute_sha256, download_model
from core.managers.registry import ModelRegistry


class TestModelRegistry:
    """
    Tests for ModelRegistry loading logic and core/io_utils.py (download_model)
    """

    @pytest.fixture
    def mock_deps(self):
        logger = MagicMock()
        error_handler = MagicMock()
        # Mock retry decorator to just call the function
        error_handler.with_retry.side_effect = lambda **kwargs: lambda f: f
        return logger, error_handler

    def test_get_lpips_metric(self):

        # Rely on global mock from conftest.py
        with patch("lpips.LPIPS") as mock_lpips:
            registry = ModelRegistry()
            registry.get_lpips_metric("alex", "cpu")
            mock_lpips.assert_called_with(net="alex")

    def test_download_model_happy_path(self, mock_deps, tmp_path):
        logger, error_handler = mock_deps
        dest_path = tmp_path / "model.pt"
        content = b"fake model content"
        expected_sha = hashlib.sha256(content).hexdigest()

        # Mock urllib.request
        mock_resp = MagicMock()
        mock_resp.getheader.side_effect = lambda h: str(len(content)) if h == "Content-Length" else None
        mock_resp.read.side_effect = io.BytesIO(content).read
        mock_resp.__enter__.return_value = mock_resp

        with patch("urllib.request.urlopen", return_value=mock_resp), patch("urllib.request.Request") as mock_req:
            download_model(
                url="http://fake.url/model.pt",
                dest_path=dest_path,
                description="Test Model",
                logger=logger,
                error_handler=error_handler,
                user_agent="test-agent",
                expected_sha256=expected_sha,
                min_size=10,  # ensure content is larger than min_size
            )

            assert dest_path.exists()
            assert dest_path.read_bytes() == content
            mock_req.assert_called_once_with("http://fake.url/model.pt", headers={"User-Agent": "test-agent"})
            logger.info.assert_any_call("Test Model downloaded and verified successfully.")

    def test_download_model_checksum_mismatch(self, mock_deps, tmp_path):
        logger, error_handler = mock_deps
        dest_path = tmp_path / "model.pt"
        content = b"fake model content"
        wrong_sha = "wrongsha256"

        # Mock urllib.request
        mock_resp = MagicMock()
        mock_resp.getheader.side_effect = lambda h: str(len(content)) if h == "Content-Length" else None
        mock_resp.read.side_effect = io.BytesIO(content).read
        mock_resp.__enter__.return_value = mock_resp

        with patch("urllib.request.urlopen", return_value=mock_resp):
            with pytest.raises(RuntimeError, match="Failed to download required model"):
                download_model(
                    url="http://fake.url/model.pt",
                    dest_path=dest_path,
                    description="Test Model",
                    logger=logger,
                    error_handler=error_handler,
                    user_agent="test-agent",
                    expected_sha256=wrong_sha,
                    min_size=5,
                )

            # Check that failed file is unlinked
            assert not dest_path.exists()

    def test_download_model_cached_valid(self, mock_deps, tmp_path):
        logger, error_handler = mock_deps
        dest_path = tmp_path / "model.pt"
        content = b"cached content"
        dest_path.write_bytes(content)
        sha = hashlib.sha256(content).hexdigest()

        with patch("urllib.request.urlopen") as mock_url:
            download_model(
                url="http://fake.url/model.pt",
                dest_path=dest_path,
                description="Cached Model",
                logger=logger,
                error_handler=error_handler,
                user_agent="test",
                expected_sha256=sha,
            )
            mock_url.assert_not_called()
            logger.info.assert_any_call(f"Using cached and verified Cached Model: {dest_path}")

    def test_download_model_directory_creation(self, mock_deps, tmp_path):
        logger, error_handler = mock_deps
        nested_dest = tmp_path / "deeply" / "nested" / "model.pt"
        content = b"a" * 20

        mock_resp = MagicMock()
        mock_resp.getheader.side_effect = lambda h: str(len(content)) if h == "Content-Length" else None
        mock_resp.read.side_effect = io.BytesIO(content).read
        mock_resp.__enter__.return_value = mock_resp

        with patch("urllib.request.urlopen", return_value=mock_resp):
            download_model(
                url="http://fake.url/model.pt",
                dest_path=nested_dest,
                description="Nested Model",
                logger=logger,
                error_handler=error_handler,
                user_agent="test",
                min_size=10,
            )
            assert nested_dest.exists()

    def test_initialize_analysis_models_basic(self, tmp_path):
        from core.models import AnalysisParameters

        config = MagicMock()
        config.models_dir = tmp_path / "models"
        config.face_landmarker_url = "http://fake.url/landmarker.task"
        config.face_landmarker_sha256 = None
        config.retry_max_attempts = 1
        config.retry_backoff_seconds = 1
        config.user_agent = "test"

        params = AnalysisParameters(output_folder=str(tmp_path), video_path="test.mp4", compute_face_sim=False)
        logger = MagicMock()
        registry = ModelRegistry(logger=logger, config=config)

        with (
            patch("core.io_utils.download_model"),
            patch.object(registry, "get_face_landmarker", return_value="mock_landmarker"),
        ):
            # Create dummy file to avoid download logic for landmarker check
            (tmp_path / "models").mkdir()
            (tmp_path / "models" / "landmarker.task").touch()

            res = registry.get_analysis_models(params)
            assert res["face_landmarker"] == "mock_landmarker"
            assert res["face_analyzer"] is None

    def test_compute_sha256(self, tmp_path):
        p = tmp_path / "test.txt"
        p.write_bytes(b"hello")
        expected = hashlib.sha256(b"hello").hexdigest()
        assert _compute_sha256(p) == expected

    def test_get_or_load_cache_hit_and_failed_short_circuit(self):
        logger = MagicMock(spec=["info", "warning", "error"])
        registry = ModelRegistry(logger=logger)
        loader = MagicMock(return_value="model_a")

        assert registry.get_or_load("k1", loader) == "model_a"
        assert registry.get_or_load("k1", loader) == "model_a"
        loader.assert_called_once()
        logger.info.assert_any_call("Model 'k1' loaded successfully.")

        def bad_loader():
            raise ValueError("bad weights")

        with pytest.raises(ValueError, match="bad weights"):
            registry.get_or_load("k_fail", bad_loader)
        assert registry.get_or_load("k_fail", MagicMock(return_value="x")) is None

    def test_get_or_load_oom_retries_after_clear(self):
        import torch

        logger = MagicMock()
        registry = ModelRegistry(logger=logger)

        cuda_calls = {"n": 0}

        def cuda_oom_once():
            cuda_calls["n"] += 1
            if cuda_calls["n"] == 1:
                raise torch.cuda.OutOfMemoryError("oom")
            return "recovered_cuda"

        with patch.object(registry, "clear") as mock_clear:
            assert registry.get_or_load("k_cuda", cuda_oom_once) == "recovered_cuda"
            mock_clear.assert_called_once()

        generic_calls = {"n": 0}

        def generic_oom_once():
            generic_calls["n"] += 1
            if generic_calls["n"] == 1:
                raise RuntimeError("CUDA out of memory")
            return "recovered_generic"

        with patch.object(registry, "clear") as mock_clear:
            assert registry.get_or_load("k_gen", generic_oom_once) == "recovered_generic"
            mock_clear.assert_called_once()

    def test_clear_closes_models_and_landmarkers_and_empties_cuda(self):
        logger = MagicMock()
        registry = ModelRegistry(logger=logger)

        m_shutdown = MagicMock()
        m_shutdown.shutdown.side_effect = RuntimeError("shutdown err")
        m_close = MagicMock()
        del m_close.shutdown
        m_close.close.side_effect = RuntimeError("close err")
        lm = MagicMock()
        lm.close.side_effect = RuntimeError("lm err")

        registry._models = {"a": m_shutdown, "b": m_close}
        registry._landmarkers = [lm]

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.empty_cache") as mock_empty,
        ):
            registry.clear()

        assert registry._models == {}
        assert registry._landmarkers == []
        assert logger.warning.call_count == 3
        mock_empty.assert_called_once()

    def test_get_face_analyzer_variants(self, tmp_path):
        config = MagicMock()
        config.models_dir = tmp_path / "models"
        logger = MagicMock()
        registry = ModelRegistry(logger=logger, config=config)

        assert registry.get_face_analyzer("", (640, 640)) is None

        with patch("insightface.app.FaceAnalysis") as mock_fa:
            # CPU success
            res = registry.get_face_analyzer("buffalo_l", (640, 640), device="cpu")
            assert res is mock_fa.return_value

            # CUDA -> CPU fallback
            inst_cpu = MagicMock()
            mock_fa.side_effect = [RuntimeError("cuda fail"), inst_cpu]
            res_fb = registry.get_face_analyzer("buffalo_s", (640, 640), device="cuda")
            assert res_fb is inst_cpu

            # CUDA -> CPU double failure
            mock_fa.side_effect = [RuntimeError("cuda fail"), RuntimeError("cpu fail")]
            with pytest.raises(RuntimeError, match="CPU fallback also failed"):
                registry.get_face_analyzer("buffalo_m", (640, 640), device="cuda")

            # Direct CPU failure
            mock_fa.side_effect = RuntimeError("cpu init fail")
            with pytest.raises(RuntimeError, match="Could not initialize face analysis model"):
                registry.get_face_analyzer("buffalo_x", (640, 640), device="cpu")

    def test_get_face_landmarker_download_and_thread_local_reuse(self, tmp_path):
        config = MagicMock()
        config.models_dir = tmp_path / "models"
        config.models_dir.mkdir()
        config.face_landmarker_url = "https://example.com/face_landmarker.task"
        config.face_landmarker_sha256 = None
        config.retry_max_attempts = 1
        config.retry_backoff_seconds = [1]
        config.user_agent = "test"

        no_cfg_registry = ModelRegistry(logger=MagicMock(spec=["info", "warning", "error"]))
        with pytest.raises(ValueError, match="No model_path or config"):
            no_cfg_registry.get_face_landmarker()

        registry = ModelRegistry(logger=MagicMock(), config=config)
        with (
            patch("core.io_utils.download_model") as mock_dl,
            patch("mediapipe.tasks.python.BaseOptions"),
            patch("mediapipe.tasks.python.vision.FaceLandmarkerOptions"),
            patch("mediapipe.tasks.python.vision.FaceLandmarker.create_from_options") as mock_create,
        ):
            lm1 = registry.get_face_landmarker()
            lm2 = registry.get_face_landmarker()
            assert mock_dl.call_count == 2
            mock_create.assert_called_once()
            assert lm1 is lm2

    def test_get_tracker_and_load_tracker_impl(self, tmp_path):
        logger = MagicMock()
        no_path_reg = ModelRegistry(logger=logger)
        assert no_path_reg.get_tracker("sam3") is None

        config = MagicMock()
        config.models_dir = tmp_path / "models"
        config.models_dir.mkdir()
        config.user_agent = "test"
        config.sam3_checkpoint_url = "https://example.com/sam3.safetensors"
        config.huggingface_token = None
        reg = ModelRegistry(logger=logger, config=config)

        with pytest.raises(ValueError, match="retired"):
            reg._load_tracker_impl("sam2", str(config.models_dir), "ua", (1, [1]), "cpu", config)
        with pytest.raises(ValueError, match="Unknown tracker model"):
            reg._load_tracker_impl("sam99", str(config.models_dir), "ua", (1, [1]), "cpu", config)
        with pytest.raises(ValueError, match="No checkpoint URL provided"):
            reg._load_tracker_impl("sam3", str(config.models_dir), "ua", (1, [1]), "cpu", None)

        with (
            patch("core.io_utils.download_model") as mock_dl,
            patch("core.managers.sam3.SAM3Wrapper") as mock_sam3,
            patch("torch.cuda.is_available", return_value=True),
        ):
            mock_sam3.side_effect = [RuntimeError("cuda oom"), "cpu_tracker"]
            res = reg.get_tracker("sam3")
            assert res == "cpu_tracker"
            assert reg.runtime_device_override == "cpu"
            assert mock_dl.call_count == 2

    def test_get_subject_detector_variants(self, tmp_path):
        logger = MagicMock()
        no_cfg_reg = ModelRegistry(logger=MagicMock(spec=["info", "warning", "error"]))
        with pytest.raises(ValueError, match="No model_path or config"):
            no_cfg_reg.get_subject_detector("YOLO12l-Seg")

        config = MagicMock()
        config.models_dir = tmp_path / "models"
        config.models_dir.mkdir()
        config.yolo12l_seg_url = "https://example.com/yolo12l-seg.onnx"
        config.retry_max_attempts = 1
        config.retry_backoff_seconds = [1]
        config.user_agent = "test"
        reg = ModelRegistry(logger=logger, config=config)

        assert reg.get_subject_detector("UnknownModel") is None

        with (
            patch("core.io_utils.download_model"),
            patch("core.managers.subject_detector.SubjectDetector") as mock_sd,
        ):
            mock_sd.side_effect = [RuntimeError("cuda fail"), "cpu_detector"]
            assert reg.get_subject_detector("YOLO12l-Seg", device="cuda") == "cpu_detector"
            assert reg.runtime_device_override == "cpu"

            mock_sd.side_effect = RuntimeError("bad onnx")
            assert reg.get_subject_detector("YOLO26n", model_path=str(tmp_path / "x.onnx"), device="cpu") is None

    def test_get_analysis_models_face_ref_and_detector(self, tmp_path):
        import numpy as np

        with pytest.raises(ValueError, match="No configuration available"):
            ModelRegistry(logger=MagicMock(spec=["info", "warning", "error"])).get_analysis_models({})

        config = MagicMock()
        config.models_dir = tmp_path / "models"
        config.models_dir.mkdir()
        config.face_landmarker_url = "http://fake.url/landmarker.task"
        config.face_landmarker_sha256 = None
        config.yolo12l_seg_url = "http://fake.url/yolo12l-seg.onnx"
        config.model_face_analyzer_det_size = [640, 640]
        config.retry_max_attempts = 1
        config.retry_backoff_seconds = [1]
        config.user_agent = "test"
        (config.models_dir / "landmarker.task").touch()
        (config.models_dir / "yolo12l-seg.onnx").touch()

        ref_img = tmp_path / "ref.jpg"
        ref_img.write_bytes(b"img")
        face_low = MagicMock(det_score=0.4, normed_embedding=np.array([1.0, 0.0]))
        face_high = MagicMock(det_score=0.95, normed_embedding=np.array([0.0, 1.0]))
        mock_fa = MagicMock()
        mock_fa.get.return_value = [face_low, face_high]

        registry = ModelRegistry(logger=MagicMock(), config=config)
        params_dict = {
            "output_folder": str(tmp_path),
            "video_path": "test.mp4",
            "compute_face_sim": True,
            "face_ref_img_path": str(ref_img),
            "subject_detector_model": "YOLO12l-Seg",
        }

        with (
            patch("core.io_utils.download_model"),
            patch("cv2.imread", return_value=np.zeros((10, 10, 3), dtype=np.uint8)),
            patch.object(registry, "get_face_analyzer", return_value=mock_fa),
            patch("core.managers.face.get_face_landmarker", return_value="mock_lm"),
            patch.object(registry, "get_subject_detector", return_value="mock_det"),
        ):
            res = registry.get_analysis_models(params_dict)
            assert np.allclose(res["ref_emb"], np.array([0.0, 1.0]))
            assert res["face_landmarker"] == "mock_lm"
            assert res["subject_detector"] == "mock_det"

        # Missing reference image raises FileNotFoundError
        with (
            patch.object(registry, "get_face_analyzer", return_value=mock_fa),
            pytest.raises(FileNotFoundError, match="Reference face image not found"),
        ):
            registry.get_analysis_models(
                {
                    "output_folder": str(tmp_path),
                    "video_path": "test.mp4",
                    "compute_face_sim": True,
                    "face_ref_img_path": str(tmp_path / "missing.jpg"),
                }
            )
