import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import task_ai

DATA_PATH = ROOT / "Data_Preparation/data/meetings_clean.csv"
OUTPUT_DIR = ROOT / "tests/dataset_evaluation"
RESULTS_PATH = OUTPUT_DIR / "results.json"
SUMMARY_PATH = OUTPUT_DIR / "summary.json"


def normalize(value):
    return " ".join(str(value or "").lower().split())


def read_reference(value):
    """Read reference tasks without inventing category labels."""
    items = json.loads(value)

    if not isinstance(items, list):
        raise ValueError("Reference actions must be a JSON list.")

    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("task"), str):
            raise ValueError("Each reference action must contain task text.")

    return items


def save_json(path, value):
    """Save atomically after each meeting."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(DATA_PATH, keep_default_na=False)
    required = {
        "example_id",
        "split",
        "meeting_text",
        "reference_action_items",
    }

    if not required.issubset(data.columns):
        raise ValueError(f"Missing columns: {required - set(data.columns)}")

    test_data = data[
        data["split"].astype(str).str.strip().str.lower() == "test"
    ]

    if test_data.empty:
        raise ValueError("No test meetings found.")

    # Changing the AI code/model creates new checkpoint keys.
    settings = (
        Path(task_ai.__file__).read_bytes()
        + str(getattr(task_ai, "MODEL", "")).encode()
        + os.getenv("TASK_AI_MODEL", "").encode()
        + os.getenv("TASK_AI_OLLAMA_URL", "").encode()
    )
    model_signature = hashlib.sha256(settings).hexdigest()

    saved = {}
    if RESULTS_PATH.exists():
        saved = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    current_results = []

    for number, (_, row) in enumerate(test_data.iterrows(), start=1):
        example_id = str(row["example_id"])
        text = str(row["meeting_text"])
        reference_text = str(row["reference_action_items"])

        key = hashlib.sha256(
            (
                model_signature
                + example_id
                + text
                + reference_text
            ).encode("utf-8")
        ).hexdigest()

        previous = saved.get(key)

        if previous and previous.get("status") == "success":
            print(f"[{number}/{len(test_data)}] Saved: {example_id}", flush=True)
            current_results.append(previous)
            continue

        print(f"[{number}/{len(test_data)}] Testing: {example_id}", flush=True)

        result = {
            "example_id": example_id,
            "input": text,
            "status": "error",
        }

        try:
            expected = read_reference(reference_text)
            result["expected"] = expected

            predicted = task_ai.extract_tasks(text)
            result["predicted"] = predicted

            if not isinstance(predicted, list):
                raise ValueError("AI output must be a list of tasks.")

            for item in predicted:
                if not isinstance(item, dict) or not isinstance(item.get("task"), str):
                    raise ValueError("Each predicted task must contain task text.")

            expected_set = {normalize(item["task"]) for item in expected}
            predicted_set = {normalize(item["task"]) for item in predicted}

            result.update({
                "status": "success",
                "correct_task_texts": len(expected_set & predicted_set),
                "expected_unique_tasks": len(expected_set),
                "predicted_unique_tasks": len(predicted_set),
                "missing_task_texts": sorted(expected_set - predicted_set),
                "extra_task_texts": sorted(predicted_set - expected_set),
            })

            print(
                f"  Exact task-text matches: "
                f"{result['correct_task_texts']}/{len(expected_set)}",
                flush=True,
            )

        except Exception as error:
            result["error"] = str(error)
            print(f"  ERROR: {error}", flush=True)

        saved[key] = result
        save_json(RESULTS_PATH, saved)
        current_results.append(result)

    completed = [
        item for item in current_results
        if item["status"] == "success"
    ]

    correct = sum(item["correct_task_texts"] for item in completed)
    expected_count = sum(item["expected_unique_tasks"] for item in completed)
    predicted_count = sum(item["predicted_unique_tasks"] for item in completed)

    precision = correct / predicted_count if predicted_count else 0.0
    recall = correct / expected_count if expected_count else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    summary = {
        "test_meetings": len(test_data),
        "completed_meetings": len(completed),
        "failed_meetings": len(test_data) - len(completed),
        "method": "Exact task-text matching after lowercase and whitespace normalization.",
        "metric_scope": "Successfully processed meetings only; unique tasks within each meeting.",
        "categories_evaluated": False,
        "deadlines_evaluated": False,
        "correct_task_texts": correct,
        "expected_unique_tasks": expected_count,
        "predicted_unique_tasks": predicted_count,
        "task_text_precision": precision,
        "task_text_recall": recall,
        "task_text_f1": f1,
        "limitation": "Equivalent tasks with different wording count as mismatches.",
    }

    save_json(SUMMARY_PATH, summary)

    review_rows = []
    for item in current_results:
        review_rows.append({
            "example_id": item["example_id"],
            "status": item["status"],
            "expected": json.dumps(item.get("expected"), ensure_ascii=False),
            "predicted": json.dumps(item.get("predicted"), ensure_ascii=False),
            "error": item.get("error", ""),
            "manual_review_notes": "",
        })

    pd.DataFrame(review_rows).to_csv(
        OUTPUT_DIR / "review.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n===== DATASET EVALUATION =====")
    print(f"Completed: {len(completed)}/{len(test_data)}")
    print(f"Failed: {summary['failed_meetings']}")
    print(f"Task-text precision: {precision:.2%}")
    print(f"Task-text recall: {recall:.2%}")
    print(f"Task-text F1: {f1:.2%}")
    print(f"Results folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()