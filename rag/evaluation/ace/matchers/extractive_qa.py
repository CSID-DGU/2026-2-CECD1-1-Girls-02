"""Candidate 1: Korean extractive QA (MRC) matcher, Transformers ``AutoModelForQuestionAnswering``.

Inference follows the standard SQuAD v2 post-processing (Hugging Face ``run_qa`` /
``postprocess_qa_predictions``): long passages are split into overlapping windows
(``doc_stride``) instead of being cut, the best span is searched over all windows, the null score
is the CLS ``start+end`` logit and the minimum over windows is kept.

``verified_no_answer`` must be set only for checkpoints whose card documents no-answer training
and evaluation (SQuAD v2 ``NoAns``).  Otherwise the matcher reports the best span score only:
``answerability_score`` = best span score with a warning, ``no_answer_score`` = None, and the raw
CLS score goes to ``extra`` for diagnostics.  A low span score is not read as a no-answer probability.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np

from rag.evaluation.ace.matchers.base import MatcherOutput


@dataclass(frozen=True)
class QACheckpoint:
    model_id: str
    revision: str
    subfolder: str = ""
    verified_no_answer: bool = False
    license: str = ""
    training_data: str = ""
    note: str = ""


CHECKPOINTS = {
    "mrc-klue-hogeeny": QACheckpoint(
        "HoGeeny/klue-qa-model", "ff37f084b8319e1336cb6b129df8deeb40de15e2", "checkpoint-2407",
        verified_no_answer=False, license="cc-by-sa-4.0 (base klue/bert-base)", training_data="KLUE-MRC (card); 1 epoch",
        note="card has no EM/F1 and no statement on unanswerable handling; only eval_loss in trainer_state"),
    "mrc-xlmr-squad2": QACheckpoint(
        "deepset/xlm-roberta-base-squad2", "a5fab9908c8d856e8c583fd41ba6d92444e46477",
        verified_no_answer=True, license="cc-by-4.0 (base xlm-roberta-base, MIT)", training_data="SQuAD 2.0 (English; incl. unanswerable)",
        note="card reports SQuAD2 dev EM 73.9 / F1 77.1; Korean is zero-shot cross-lingual (no Korean eval in card)"),
}


class ExtractiveQAMatcher:
    def __init__(self, key: str, *, device: str = "cpu", max_length: int = 384, doc_stride: int = 128,
                 max_answer_tokens: int = 64, n_best: int = 20, top_spans: int = 3) -> None:
        self.key, self.ckpt, self.name = key, CHECKPOINTS[key], key
        self.device, self.max_length, self.doc_stride = device, max_length, doc_stride
        self.max_answer_tokens, self.n_best, self.top_spans = max_answer_tokens, n_best, top_spans
        self.model: Any = None
        self.tokenizer: Any = None

    def load(self) -> dict[str, Any]:
        if self.model is None:
            import torch
            from transformers import AutoModelForQuestionAnswering, AutoTokenizer

            t0 = perf_counter()
            from huggingface_hub import snapshot_download

            # pinned revision, resolved from the local HF cache only (no network at benchmark time)
            root = Path(snapshot_download(self.ckpt.model_id, revision=self.ckpt.revision, local_files_only=True))
            path = str(root / self.ckpt.subfolder) if self.ckpt.subfolder else str(root)
            self.tokenizer = AutoTokenizer.from_pretrained(path)
            self.model = AutoModelForQuestionAnswering.from_pretrained(path).to(self.device).eval()
            self._torch = torch
            self.match_batch("확인", [{"chunk_id": "warmup", "text": "확인용 문장입니다."}])
            self.load_s = perf_counter() - t0
        params = sum(p.numel() for p in self.model.parameters())
        return {"model_id": self.ckpt.model_id, "revision": self.ckpt.revision, "subfolder": self.ckpt.subfolder,
                "device": self.device, "parameters": params, "fp32_mb": round(params * 4 / 2**20, 1),
                "cold_load_s": round(self.load_s, 3), "verified_no_answer": self.ckpt.verified_no_answer,
                "license": self.ckpt.license, "training_data": self.ckpt.training_data, "note": self.ckpt.note,
                "max_length": self.max_length, "doc_stride": self.doc_stride}

    def _encode(self, query: str, texts: Sequence[str]):
        if self.tokenizer.padding_side != "right":
            raise RuntimeError("question-first encoding assumes right padding")
        return self.tokenizer([query] * len(texts), list(texts), truncation="only_second", max_length=self.max_length,
                              stride=self.doc_stride, return_overflowing_tokens=True, return_offsets_mapping=True,
                              padding="longest", return_tensors="pt")

    def match_batch(self, query: str, chunks: Sequence[Mapping[str, Any]]) -> list[MatcherOutput]:
        torch = self._torch
        t0 = perf_counter()
        texts = [c["text"] for c in chunks]
        enc = self._encode(query, texts)
        mapping = enc.pop("overflow_to_sample_mapping").tolist()
        offsets = enc.pop("offset_mapping").tolist()
        seq_ids = [enc.sequence_ids(i) for i in range(len(mapping))]
        with torch.no_grad():
            out = self.model(**{k: v.to(self.device) for k, v in enc.items()})
        starts, ends = out.start_logits.cpu().numpy(), out.end_logits.cpu().numpy()
        per = (perf_counter() - t0) * 1000 / max(len(chunks), 1)
        results = []
        for ci, chunk in enumerate(chunks):
            feats = [f for f, s in enumerate(mapping) if s == ci]
            null = min(float(starts[f][0] + ends[f][0]) for f in feats)
            spans = []
            for f in feats:
                ctx = [i for i, s in enumerate(seq_ids[f]) if s == 1]
                lo, hi = ctx[0], ctx[-1]
                s_idx = np.argsort(starts[f][lo:hi + 1])[::-1][: self.n_best] + lo
                e_idx = np.argsort(ends[f][lo:hi + 1])[::-1][: self.n_best] + lo
                for s in s_idx:
                    for e in e_idx:
                        if e < s or e - s + 1 > self.max_answer_tokens:
                            continue
                        a, b = offsets[f][s][0], offsets[f][e][1]
                        while a < b and chunk["text"][a].isspace():  # sentencepiece offsets may include the leading space
                            a += 1
                        spans.append({"start": a, "end": b, "score": float(starts[f][s] + ends[f][e]), "window": feats.index(f)})
            spans.sort(key=lambda x: -x["score"])
            uniq, seen = [], set()
            for s in spans:
                if (s["start"], s["end"]) not in seen:
                    seen.add((s["start"], s["end"]))
                    s["text"] = chunk["text"][s["start"]:s["end"]]
                    s["in_source"] = bool(s["text"]) and chunk["text"].find(s["text"]) >= 0
                    uniq.append(s)
                if len(uniq) >= self.top_spans:
                    break
            best = uniq[0]["score"] if uniq else None
            warnings = []
            if len(feats) > 1:
                warnings.append(f"passage split into {len(feats)} windows (stride {self.doc_stride}); no text cut")
            if uniq and not uniq[0]["in_source"]:
                warnings.append("best span not found verbatim in source text")
            extra = {"best_span_score": best, "cls_null_score": null, "windows": len(feats)}
            if self.ckpt.verified_no_answer:
                answerability, no_answer = (None if best is None else best - null), null
            else:
                answerability, no_answer = best, None
                warnings.append("no-answer training not verified: answerability_score is the raw best span score")
            results.append(MatcherOutput(chunk["chunk_id"], self.name, relevance_score=None,
                                         answerability_score=answerability, no_answer_score=no_answer,
                                         candidate_spans=uniq, latency_ms=per, warnings=warnings, extra=extra))
        return results
