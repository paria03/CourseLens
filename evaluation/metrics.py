"""Score and summarize exact-ID hits in the retriever's ranking order."""

import math


TOP_K = 3


def predict(retriever, questions):
    predictions = []
    for question in questions:
        matches = retriever.search(question["question"], top_k=TOP_K)[:TOP_K]
        chunk_ids = [match["chunk_id"] for match in matches]
        scores = [match["score"] for match in matches]
        if any(not math.isfinite(score) for score in scores):
            raise ValueError(f"Question {question['question_id']!r} has a non-finite similarity score.")
        gold_id = question["correct_chunk_id"]
        predictions.append({
            **question,
            "retrieved_chunk_ids": chunk_ids,
            "similarity_scores": scores,
            "top1_hit": int(chunk_ids[:1] == [gold_id]),
            "top3_hit": int(gold_id in chunk_ids),
        })
    return predictions


def summarize(predictions):
    """Report counts and accuracy fractions for each group with questions."""
    groups = {"all": predictions}
    for prediction in predictions:
        wording = f"type:{prediction['question_type']}"
        document = f"document:{prediction['document']}"
        groups.setdefault(wording, []).append(prediction)
        groups.setdefault(document, []).append(prediction)

    metrics = {}
    for name, group in groups.items():
        total = len(group)
        top1_hits = sum(row["top1_hit"] for row in group)
        top3_hits = sum(row["top3_hit"] for row in group)
        metrics[name] = {
            "n_questions": total,
            "top1_hits": top1_hits,
            "top3_hits": top3_hits,
            "top1_accuracy": top1_hits / total,
            "top3_accuracy": top3_hits / total,
        }
    return metrics
