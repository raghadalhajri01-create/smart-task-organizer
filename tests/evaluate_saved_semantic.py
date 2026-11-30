import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "tests/dataset_evaluation"
SOURCE = FOLDER / "results.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def task_texts(items):
    texts = []
    seen = set()

    for item in items:
        text = str(item.get("task", "")).strip()
        key = " ".join(text.lower().split())

        if key and key not in seen:
            texts.append(text)
            seen.add(key)

    return texts


def main():
    records = json.loads(SOURCE.read_text(encoding="utf-8"))

    # Keep the most recently appended record for each meeting.
    latest = {}
    for record in records.values():
        latest[record["example_id"]] = record

    successful = [
        record for record in latest.values()
        if record.get("status") == "success"
    ]

    if not successful:
        raise ValueError("No completed results found.")

    print("Loading similarity model...", flush=True)
    model = SentenceTransformer(MODEL_NAME)

    details = []
    pair_rows = []
    total_similarity = 0.0
    total_slots = 0
    empty_pairs = 0

    for number, record in enumerate(successful, start=1):
        expected = task_texts(record["expected"])
        predicted = task_texts(record["predicted"])

        matches = []
        used_expected = set()
        used_predicted = set()
        similarity_sum = 0.0

        if expected and predicted:
            expected_vectors = model.encode(
                expected,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            predicted_vectors = model.encode(
                predicted,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )

            similarities = np.clip(
                expected_vectors @ predicted_vectors.T,
                0.0,
                1.0,
            )

            rows, columns = linear_sum_assignment(
                similarities,
                maximize=True,
            )

            for row, column in zip(rows, columns):
                score = float(similarities[row, column])
                similarity_sum += score
                used_expected.add(int(row))
                used_predicted.add(int(column))

                pair = {
                    "expected_task": expected[row],
                    "predicted_task": predicted[column],
                    "cosine_similarity": round(score, 4),
                }
                matches.append(pair)
                pair_rows.append({
                    "example_id": record["example_id"],
                    **pair,
                })

        # Unpaired tasks contribute zero to this descriptive score.
        slots = max(len(expected), len(predicted))
        score = similarity_sum / slots if slots else None

        if slots:
            total_similarity += similarity_sum
            total_slots += slots
        else:
            empty_pairs += 1

        details.append({
            "example_id": record["example_id"],
            "expected_count": len(expected),
            "predicted_count": len(predicted),
            "descriptive_similarity": score,
            "pairs": matches,
            "unpaired_expected": [
                text for i, text in enumerate(expected)
                if i not in used_expected
            ],
            "unpaired_predicted": [
                text for i, text in enumerate(predicted)
                if i not in used_predicted
            ],
        })

        displayed = f"{score:.3f}" if score is not None else "both empty"
        print(
            f"[{number}/{len(successful)}] "
            f"{record['example_id']}: {displayed}",
            flush=True,
        )

    overall = (
        total_similarity / total_slots
        if total_slots else None
    )

    summary = {
        "model": MODEL_NAME,
        "meetings_available": len(latest),
        "meetings_scored": len(successful),
        "failed_meetings": len(latest) - len(successful),
        "both_empty_meetings": empty_pairs,
        "descriptive_similarity": overall,
        "method": (
            "Maximum-weight one-to-one task matching using "
            "cosine similarity. Negative similarities are clipped "
            "to zero. Unpaired tasks contribute zero. The overall "
            "score is weighted by max(reference count, prediction count)."
        ),
        "limitations": [
            "This is a descriptive similarity score, not accuracy.",
            "High similarity does not prove factual correctness.",
            "Dates and categories are not evaluated.",
            "Merged or split actions affect one-to-one matching.",
            "Reference actions may contain information absent from input.",
            "Only saved successful results are scored.",
        ],
    }

    for filename, value in [
        ("semantic_details.json", details),
        ("semantic_summary.json", summary),
    ]:
        (FOLDER / filename).write_text(
            json.dumps(value, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    with (FOLDER / "semantic_pairs.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "example_id",
                "expected_task",
                "predicted_task",
                "cosine_similarity",
            ],
        )
        writer.writeheader()
        writer.writerows(pair_rows)

    print("\n===== SEMANTIC COMPARISON =====")
    print(f"Meetings scored: {len(successful)}")
    if overall is not None:
        print(f"Descriptive similarity: {overall:.3f}")
    print("This score is NOT accuracy.")
    print("Saved in:", FOLDER)


if __name__ == "__main__":
    main()