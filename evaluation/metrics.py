from typing import List, Dict, Any
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

def compute_exact_match(predictions: List[str], references: List[str]) -> float:
    """Computes exact string match accuracy."""
    if not predictions or len(predictions) != len(references):
        return 0.0
    matches = sum(1 for p, r in zip(predictions, references) if p.strip() == r.strip())
    return matches / len(predictions)

def compute_bleu_score(predictions: List[str], references: List[str]) -> float:
    """Computes corpus BLEU score with smoothing."""
    if not predictions:
        return 0.0
    smooth = SmoothingFunction().method1
    total_score = 0.0
    for pred, ref in zip(predictions, references):
        ref_tokens = [list(ref.strip())]  # Character level for transliteration / word level for translation
        pred_tokens = list(pred.strip())
        score = sentence_bleu(ref_tokens, pred_tokens, smoothing_function=smooth)
        total_score += score
    return total_score / len(predictions)

def compute_character_error_rate(predictions: List[str], references: List[str]) -> float:
    """Computes Character Error Rate (CER) using Levenshtein distance."""
    def levenshtein(s1: str, s2: str) -> int:
        if len(s1) < len(s2):
            return levenshtein(s2, s1)
        if len(s2) == 0:
            return len(s1)
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        return previous_row[-1]

    total_dist = 0
    total_len = 0
    for pred, ref in zip(predictions, references):
        dist = levenshtein(pred.strip(), ref.strip())
        total_dist += dist
        total_len += max(len(ref.strip()), 1)

    return total_dist / total_len if total_len > 0 else 0.0

def evaluate_predictions(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """Runs all metric calculations and returns a summary dict."""
    return {
        "exact_match_acc": round(compute_exact_match(predictions, references), 4),
        "bleu_score": round(compute_bleu_score(predictions, references), 4),
        "character_error_rate": round(compute_character_error_rate(predictions, references), 4)
    }
