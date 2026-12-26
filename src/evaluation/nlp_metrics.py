"""Modul Evaluasi Metrik NLP: BLEU (1-4), ROUGE-L, Distinct-1/2, dan BERTScore (NusaBERT-large).
Implementasi deterministik sesuai Proposal Bab II 2.7 dan Bab III 3.3.7.
"""

import math
import re
from collections import Counter
from typing import List, Dict, Tuple

DEFAULT_BERTSCORE_MODEL = "LazarusNLP/NusaBERT-large"


def tokenize_id(text: str) -> List[str]:
    """Tokenisasi teks Bahasa Indonesia sederhana dan bersih."""
    text_clean = re.sub(r"[^\w\s]", " ", text.lower())
    return [tok for tok in text_clean.split() if tok]


def get_ngrams(tokens: List[str], n: int) -> List[Tuple[str, ...]]:
    """Menghasilkan list tuple n-gram dari kumpulan token."""
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def compute_bleu(candidate: str, reference: str, max_n: int = 4) -> Dict[str, float]:
    """Menghitung skor BLEU-1 sampai BLEU-4 dengan Brevity Penalty (BP)."""
    cand_tokens = tokenize_id(candidate)
    ref_tokens = tokenize_id(reference)

    c_len = len(cand_tokens)
    r_len = len(ref_tokens)

    if c_len == 0 or r_len == 0:
        return {f"bleu_{i}": 0.0 for i in range(1, max_n + 1)}

    bp = 1.0 if c_len > r_len else math.exp(1 - (r_len / c_len))

    precisions = []
    for n in range(1, max_n + 1):
        cand_ngrams = Counter(get_ngrams(cand_tokens, n))
        ref_ngrams = Counter(get_ngrams(ref_tokens, n))
        total_cand = sum(cand_ngrams.values())
        if total_cand == 0:
            precisions.append(0.0)
            continue
        clipped_matches = sum(
            min(count, ref_ngrams.get(ngram, 0)) for ngram, count in cand_ngrams.items()
        )
        precisions.append(clipped_matches / total_cand)

    scores = {}
    for n in range(1, max_n + 1):
        active_p = precisions[:n]
        if any(p == 0.0 for p in active_p):
            scores[f"bleu_{n}"] = 0.0
        else:
            geom_mean = math.exp(sum(math.log(p) for p in active_p) / n)
            scores[f"bleu_{n}"] = round(bp * geom_mean, 4)
    return scores


def compute_rouge_l(candidate: str, reference: str) -> Dict[str, float]:
    """Menghitung skor ROUGE-L berbasis Longest Common Subsequence (LCS)."""
    cand_tokens = tokenize_id(candidate)
    ref_tokens = tokenize_id(reference)

    m = len(cand_tokens)
    n = len(ref_tokens)
    if m == 0 or n == 0:
        return {"rouge_l_precision": 0.0, "rouge_l_recall": 0.0, "rouge_l_f1": 0.0}

    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if cand_tokens[i - 1] == ref_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs_len = dp[m][n]
    precision = lcs_len / m
    recall = lcs_len / n
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "rouge_l_precision": round(precision, 4),
        "rouge_l_recall": round(recall, 4),
        "rouge_l_f1": round(f1, 4),
    }


def compute_distinct(corpus_texts: List[str]) -> Dict[str, float]:
    """Menghitung metrik keberagaman leksikal Distinct-1 dan Distinct-2."""
    all_unigrams = []
    all_bigrams = []
    for text in corpus_texts:
        tokens = tokenize_id(text)
        all_unigrams.extend(tokens)
        all_bigrams.extend(get_ngrams(tokens, 2))

    total_uni = len(all_unigrams)
    total_bi = len(all_bigrams)
    distinct_1 = (len(set(all_unigrams)) / total_uni) if total_uni > 0 else 0.0
    distinct_2 = (len(set(all_bigrams)) / total_bi) if total_bi > 0 else 0.0
    return {
        "distinct_1": round(distinct_1, 4),
        "distinct_2": round(distinct_2, 4),
        "total_tokens": total_uni,
    }


def compute_bertscore(
    candidates: List[str],
    references: List[str],
    model_type: str = DEFAULT_BERTSCORE_MODEL,
    batch_size: int = 16,
    device: str = "cpu",
) -> Dict[str, float]:
    """Menghitung rata-rata BERTScore (P/R/F1) memakai backbone Indonesia (NusaBERT-large)."""
    if len(candidates) != len(references) or not candidates:
        raise ValueError("Daftar candidates dan references harus sama panjang dan tidak kosong.")
    from bert_score import BERTScorer

    scorer = BERTScorer(
        model_type=model_type,
        num_layers=17 if "nusabert-large" in model_type.lower() else None,
        batch_size=batch_size,
        device=device,
    )
    # NusaBERT-large membiarkan tokenizer.model_max_length = 1e30 -> memicu OverflowError di tokenizers Rust
    max_pos = int(getattr(scorer._model.config, "max_position_embeddings", 512))
    if getattr(scorer._tokenizer, "model_max_length", max_pos) > max_pos:
        scorer._tokenizer.model_max_length = max_pos

    P, R, F1 = scorer.score(candidates, references, batch_size=batch_size, verbose=False)
    return {
        "bertscore_precision": round(float(P.mean().item()), 4),
        "bertscore_recall": round(float(R.mean().item()), 4),
        "bertscore_f1": round(float(F1.mean().item()), 4),
        "model_type": model_type,
    }
