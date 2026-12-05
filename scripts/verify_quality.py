import csv
import datetime
import json
import sqlite3
import statistics
import sys
from pathlib import Path
from typing import Any, Dict


def _fail(report: Dict[str, Any], msg: str) -> None:
    report["status"] = "FAIL"
    report["errors"].append(msg)
    print(f"❌ {msg}")


def _warn(report: Dict[str, Any], msg: str) -> None:
    report["warnings"].append(msg)
    print(f"⚠️ {msg}")


def _check_mask_quality(report: Dict[str, Any], mask_meta_path: Path) -> None:
    try:
        with open(mask_meta_path) as f:
            data = json.load(f)

        total_frames = len(data)
        if total_frames == 0:
            _fail(report, "No frames in mask metadata")
            return

        valid_masks = sum(1 for v in data.values() if not v.get("mask_empty", True))
        yield_rate = (valid_masks / total_frames) * 100

        report["metrics"]["mask_yield"] = f"{yield_rate:.1f}%"
        print(f"📊 Mask Yield: {yield_rate:.1f}% ({valid_masks}/{total_frames})")

        # Threshold: Fail if < 30% yield (adjustable)
        if yield_rate < 30:
            _fail(report, f"Mask yield too low ({yield_rate:.1f}% < 30%)")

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
        report["metrics"]["max_consecutive_drops"] = max_consecutive

        if max_consecutive >= 5:
            _warn(report, f"Tracking lost for {max_consecutive} consecutive frames")

    except Exception as e:
        _fail(report, f"Failed to parse mask metadata: {str(e)}")


def _log_history(report: Dict[str, Any], output_dir: Path) -> None:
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
                    report["status"],
                    report["metrics"].get("mask_yield", "N/A"),
                    report["metrics"].get("avg_niqe", "N/A"),
                    report["metrics"].get("avg_face_sim", "N/A"),
                    "; ".join(report["errors"]),
                ]
            )
            print(f"📝 Logged results to {history_path}")
    except Exception as e:
        print(f"⚠️ Failed to log history: {e}")


def _check_db_metrics(report: Dict[str, Any], db_path: Path, output_dir: Path) -> None:
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # Get metrics (JSON string) and face_sim
        cursor.execute("SELECT metrics, face_sim FROM metadata")
        rows = cursor.fetchall()

        if not rows:
            _fail(report, "Database is empty")
            conn.close()
            return

        niqe_scores = []
        face_sims = []

        for metrics_json, face_sim in rows:
            if face_sim is not None:
                face_sims.append(face_sim)

            if metrics_json:
                try:
                    metrics = json.loads(metrics_json)
                    # Handle nested metrics (if stored as {"metrics": {...}})
                    if "metrics" in metrics and isinstance(metrics["metrics"], dict):
                        metrics = metrics["metrics"]

                    # Check for niqe_score or quality_score or sharpness
                    score = metrics.get("niqe_score") or metrics.get("quality_score") or metrics.get("sharpness_score")
                    if score is not None:
                        niqe_scores.append(float(score))
                except json.JSONDecodeError:
                    pass

        if not niqe_scores:
            _fail(report, "All metric scores are missing")
        else:
            avg_niqe = statistics.mean(niqe_scores)
            report["metrics"]["avg_niqe"] = round(avg_niqe, 2)
            print(f"📊 Avg NIQE: {avg_niqe:.2f} (Lower is better)")

        if face_sims:
            avg_sim = statistics.mean(face_sims)
            report["metrics"]["avg_face_sim"] = round(avg_sim, 2)
            print(f"📊 Avg Face Sim: {avg_sim:.2f}")

        conn.close()

        # Log to history
        _log_history(report, output_dir)

    except Exception as e:
        _fail(report, f"Database check failed: {str(e)}")


def verify(output_dir: Path) -> Dict[str, Any]:
    report: Dict[str, Any] = {"status": "PASS", "warnings": [], "errors": [], "metrics": {}}
    print(f"🔍 Analyzing results in {output_dir}...")

    mask_meta_path = output_dir / "mask_metadata.json"
    db_path = output_dir / "metadata.db"

    if not mask_meta_path.exists():
        _fail(report, "mask_metadata.json missing")
        return report

    if not db_path.exists():
        _fail(report, "metadata.db missing")
        return report

    _check_mask_quality(report, mask_meta_path)
    _check_db_metrics(report, db_path, output_dir)

    return report


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python verify_quality.py <output_dir>")
        sys.exit(1)

    report = verify(Path(sys.argv[1]))

    if report["status"] == "FAIL":
        sys.exit(1)
    sys.exit(0)
