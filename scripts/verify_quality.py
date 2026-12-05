import csv
import datetime
import json
import sqlite3
import statistics
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class QualityReport:
    """Structured quality verification report for an analysis output directory."""

    status: str = "PASS"
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def fail(self, msg: str) -> None:
        """Records a failure error and marks the report as FAIL."""
        self.status = "FAIL"
        self.errors.append(msg)
        print(f"❌ {msg}")

    def warn(self, msg: str) -> None:
        """Records a non-fatal warning."""
        self.warnings.append(msg)
        print(f"⚠️ {msg}")


def _check_mask_quality(report: QualityReport, mask_meta_path: Path) -> None:
    """Validates mask yield rate and consecutive frame drops from mask metadata."""
    try:
        with open(mask_meta_path) as f:
            data = json.load(f)

        total_frames = len(data)
        if total_frames == 0:
            report.fail("No frames in mask metadata")
            return

        valid_masks = sum(1 for v in data.values() if not v.get("mask_empty", True))
        yield_rate = (valid_masks / total_frames) * 100

        report.metrics["mask_yield"] = f"{yield_rate:.1f}%"
        print(f"📊 Mask Yield: {yield_rate:.1f}% ({valid_masks}/{total_frames})")

        # Threshold: Fail if < 30% yield (adjustable)
        if yield_rate < 30:
            report.fail(f"Mask yield too low ({yield_rate:.1f}% < 30%)")

        # Check for consecutive failures (Tracking Loss)
        frames = sorted(data.keys())
        consecutive_failures = 0
        max_consecutive = 0

        for frame in frames:
            if data[frame].get("mask_empty", True):
                consecutive_failures += 1
            else:
                max_consecutive = max(max_consecutive, consecutive_failures)
                consecutive_failures = 0

        max_consecutive = max(max_consecutive, consecutive_failures)
        report.metrics["max_consecutive_drops"] = max_consecutive

        if max_consecutive >= 5:
            report.warn(f"Tracking lost for {max_consecutive} consecutive frames")

    except Exception as e:
        report.fail(f"Failed to parse mask metadata: {e}")


def _log_history(report: QualityReport, output_dir: Path) -> None:
    """Appends the verification summary row to tests/integration/HISTORY.csv."""
    try:
        history_path = Path("tests/integration/HISTORY.csv")
        history_path.parent.mkdir(parents=True, exist_ok=True)

        file_exists = history_path.exists()

        with open(history_path, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(
                    ["Timestamp", "Output Dir", "Status", "Mask Yield", "Avg NIQE", "Avg Face Sim", "Errors"]
                )

            timestamp = datetime.datetime.now().isoformat()
            writer.writerow(
                [
                    timestamp,
                    str(output_dir),
                    report.status,
                    report.metrics.get("mask_yield", "N/A"),
                    report.metrics.get("avg_niqe", "N/A"),
                    report.metrics.get("avg_face_sim", "N/A"),
                    "; ".join(report.errors),
                ]
            )
            print(f"📝 Logged results to {history_path}")
    except Exception as e:
        print(f"⚠️ Failed to log history: {e}")


def _check_db_metrics(report: QualityReport, db_path: Path) -> None:
    """Checks frame quality and face similarity metrics in metadata.db."""
    try:
        with sqlite3.connect(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT metrics, face_sim FROM metadata")
            rows = cursor.fetchall()

        if not rows:
            report.fail("Database is empty")
            return

        quality_scores: list[float] = []
        face_sims: list[float] = []

        for metrics_json, face_sim in rows:
            if face_sim is not None:
                face_sims.append(face_sim)

            if metrics_json:
                try:
                    metrics = json.loads(metrics_json)
                    if "metrics" in metrics and isinstance(metrics["metrics"], dict):
                        metrics = metrics["metrics"]

                    score = metrics.get("niqe_score") or metrics.get("quality_score") or metrics.get("sharpness_score")
                    if score is not None:
                        quality_scores.append(float(score))
                except json.JSONDecodeError:
                    pass

        if not quality_scores:
            report.fail("All metric scores are missing")
        else:
            avg_quality = statistics.mean(quality_scores)
            report.metrics["avg_niqe"] = round(avg_quality, 2)
            print(f"📊 Avg NIQE: {avg_quality:.2f} (Lower is better)")

        if face_sims:
            avg_sim = statistics.mean(face_sims)
            report.metrics["avg_face_sim"] = round(avg_sim, 2)
            print(f"📊 Avg Face Sim: {avg_sim:.2f}")

    except Exception as e:
        report.fail(f"Database check failed: {e}")


def verify(output_dir: Path) -> dict[str, Any]:
    """Verifies mask yield and database metrics for an output directory.

    Args:
        output_dir: Path to the pipeline output directory.

    Returns:
        Report dictionary with status, warnings, errors, and metrics.
    """
    report = QualityReport()
    print(f"🔍 Analyzing results in {output_dir}...")

    mask_meta_path = output_dir / "mask_metadata.json"
    db_path = output_dir / "metadata.db"

    if not mask_meta_path.exists():
        report.fail("mask_metadata.json missing")
        return asdict(report)

    if not db_path.exists():
        report.fail("metadata.db missing")
        return asdict(report)

    _check_mask_quality(report, mask_meta_path)
    _check_db_metrics(report, db_path)
    _log_history(report, output_dir)

    return asdict(report)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python verify_quality.py <output_dir>")
        sys.exit(1)

    result = verify(Path(sys.argv[1]))

    if result["status"] == "FAIL":
        sys.exit(1)
    sys.exit(0)
