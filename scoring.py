"""
NextHire AI — Scoring Engine  (v2)
====================================
Evaluates a candidate's interview answer across EIGHT dimensions and
returns a fully structured evaluation dict that includes:

  • Per-dimension scores (0–100)
  • STAR-framework breakdown  (for behavioural / HR answers)
  • Mode-aware weighted overall score
  • Constructive written feedback  (LLM-generated)
  • A model improved-answer suggestion  (LLM-generated)
  • Heuristic narrative fallback when the model is unavailable

Supported interview modes
--------------------------
  technical   | behavioural | hr | internship | resume | company

Scoring strategy — dual pass
------------------------------
1. Heuristic pass  — instant rule-based signals (always runs)
2. LLM pass        — Granite scores every dimension + writes feedback
                     (runs when credentials are present; skipped gracefully)

Final score = weighted average of the 8 dimensions.
Weights are mode-specific (see MODE_WEIGHTS below).
"""

from __future__ import annotations

import re
import json
from typing import Any

# IBM watsonx.ai — uses ibm_compat.py (pure-requests shim, Python 3.9 compatible)
from ibm_compat import Credentials, ModelInference, GenParams

import config
from utils import log, extract_json_block, truncate, clamp, average, score_to_grade


# ─────────────────────────────────────────────────────────────────────────────
# Scoring dimensions
# ─────────────────────────────────────────────────────────────────────────────
# Eight dimensions cover the full spectrum of interview evaluation:
#
#   correctness       — factual / technical accuracy of the answer
#   clarity           — logical structure, sentence flow, organisation
#   communication     — vocabulary, tone, professional register
#   confidence        — assertive language vs. excessive hedging
#   relevance         — answer directly addresses the question asked
#   depth             — examples, trade-offs, edge-cases, specifics
#   star_score        — STAR structure (Situation/Task/Action/Result)
#   problem_solving   — step-by-step reasoning, solution approach
#
ALL_DIMENSIONS = [
    "correctness",
    "clarity",
    "communication",
    "confidence",
    "relevance",
    "depth",
    "star_score",
    "problem_solving",
]

# ─────────────────────────────────────────────────────────────────────────────
# Mode-aware dimension weights  (must sum to 1.0 per mode)
# ─────────────────────────────────────────────────────────────────────────────
# Different interview types care about different qualities:
#   technical   → correctness and problem_solving dominate
#   behavioural → STAR structure and depth matter most
#   hr          → communication and confidence are key
#   internship  → clarity and communication weighted higher (early career)
#   resume      → correctness (claims vs. answers) + depth
#   company     → relevance (fit for company culture/stack) + correctness

MODE_WEIGHTS: dict[str, dict[str, float]] = {
    "technical": {
        "correctness":    0.30,
        "clarity":        0.10,
        "communication":  0.10,
        "confidence":     0.05,
        "relevance":      0.05,
        "depth":          0.15,
        "star_score":     0.00,
        "problem_solving":0.25,
    },
    "behavioural": {
        "correctness":    0.05,
        "clarity":        0.10,
        "communication":  0.15,
        "confidence":     0.10,
        "relevance":      0.10,
        "depth":          0.20,
        "star_score":     0.25,
        "problem_solving":0.05,
    },
    "hr": {
        "correctness":    0.05,
        "clarity":        0.15,
        "communication":  0.30,
        "confidence":     0.20,
        "relevance":      0.15,
        "depth":          0.10,
        "star_score":     0.00,
        "problem_solving":0.05,
    },
    "internship": {
        "correctness":    0.20,
        "clarity":        0.20,
        "communication":  0.20,
        "confidence":     0.10,
        "relevance":      0.10,
        "depth":          0.10,
        "star_score":     0.05,
        "problem_solving":0.05,
    },
    "resume": {
        "correctness":    0.25,
        "clarity":        0.10,
        "communication":  0.15,
        "confidence":     0.10,
        "relevance":      0.15,
        "depth":          0.20,
        "star_score":     0.00,
        "problem_solving":0.05,
    },
    "company": {
        "correctness":    0.20,
        "clarity":        0.10,
        "communication":  0.15,
        "confidence":     0.10,
        "relevance":      0.25,
        "depth":          0.10,
        "star_score":     0.05,
        "problem_solving":0.05,
    },
    # Fallback for unknown modes
    "mixed": {
        "correctness":    0.20,
        "clarity":        0.15,
        "communication":  0.15,
        "confidence":     0.10,
        "relevance":      0.10,
        "depth":          0.15,
        "star_score":     0.05,
        "problem_solving":0.10,
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# Heuristic signal banks
# ─────────────────────────────────────────────────────────────────────────────

_CONFIDENCE_POS = [
    "i designed", "i built", "i led", "i implemented", "i created",
    "i managed", "i developed", "i achieved", "i solved", "i delivered",
    "in my experience", "i am confident", "certainly", "definitely",
    "the solution is", "the approach is", "i know that", "i have",
]
_CONFIDENCE_NEG = [
    "i think maybe", "i'm not sure", "not sure", "i don't know",
    "i guess", "i suppose", "perhaps", "might be", "could be maybe",
    "i'm unsure", "i'm not certain", "i believe maybe", "sort of",
    "kind of", "i'm not really sure",
]
_FILLER_PATTERNS = [
    r"\bum\b", r"\buh\b", r"\byou know\b", r"\blike\b",
    r"\bbasically\b", r"\bliterally\b", r"\bactually\b",
    r"\bkind of\b", r"\bsort of\b",
]
_DEPTH_INDICATORS = [
    "for example", "such as", "specifically", "in practice", "instance",
    "trade-off", "trade off", "however", "on the other hand",
    "alternatively", "complexity", "o(n", "big-o", "worst case",
    "edge case", "consider", "because", "therefore", "as a result",
    "the reason", "this means", "which allows", "leading to",
]
# STAR component markers
_STAR_SITUATION = ["when i", "in my previous", "at my last", "during my",
                   "while working", "in that situation", "the situation",
                   "the context", "we were facing", "the project was"]
_STAR_TASK      = ["my task was", "my responsibility", "i was responsible",
                   "i needed to", "i had to", "the goal was", "we needed",
                   "my role was", "i was assigned"]
_STAR_ACTION    = ["i decided", "i took", "i started", "i created",
                   "i collaborated", "i proposed", "i implemented",
                   "i worked with", "the steps i took", "i reached out",
                   "i analyzed", "i developed", "i coordinated"]
_STAR_RESULT    = ["as a result", "the outcome was", "we achieved",
                   "this resulted", "we improved", "the impact was",
                   "which led to", "we reduced", "the result was",
                   "we increased", "successfully", "we delivered",
                   "i learned", "i received"]


# ─────────────────────────────────────────────────────────────────────────────
# ScoreEngine
# ─────────────────────────────────────────────────────────────────────────────

class ScoreEngine:
    """
    Evaluate a candidate's interview answer.

    Public method
    -------------
    evaluate(answer, history, interview_config) → dict

    Return shape::

        {
            "overall_score":    float,          # 0–100, mode-weighted
            "grade":            str,            # A+/A/B/C/D/F
            "dimension_scores": {               # all 8 dimensions, 0–100
                "correctness": float,
                "clarity": float,
                "communication": float,
                "confidence": float,
                "relevance": float,
                "depth": float,
                "star_score": float,
                "problem_solving": float,
            },
            "star_breakdown": {                 # STAR component presence
                "situation": bool,
                "task": bool,
                "action": bool,
                "result": bool,
                "star_completeness_pct": float, # 0/25/50/75/100
            },
            "feedback":         str,            # LLM-written constructive feedback
            "improved_answer":  str,            # LLM-generated model answer
            "strengths":        str,            # 1-sentence positive
            "improvement_tip":  str,            # 1-sentence actionable tip
            "word_count":       int,
            "mode":             str,            # interview mode used for weights
        }
    """

    def __init__(self) -> None:
        self._model: ModelInference | None = None
        self._init_model()

    # ── Initialisation ──────────────────────────────────────────────────────

    def _init_model(self) -> None:
        """
        Connect to watsonx.ai for the LLM scoring, feedback, and improved-answer
        passes.  Fails silently so the engine works in heuristic-only mode.
        """
        if not config.IBM_API_KEY or not config.IBM_PROJECT_ID:
            log.debug("ScoreEngine: no credentials — heuristic-only mode.")
            return
        try:
            credentials = Credentials(
                url=config.IBM_WATSONX_URL,
                api_key=config.IBM_API_KEY,
            )
            # Low temperature for deterministic, consistent scoring
            self._model = ModelInference(
                model_id=config.GRANITE_MODEL_ID,
                credentials=credentials,
                project_id=config.IBM_PROJECT_ID,
                params={
                    GenParams.MAX_NEW_TOKENS:     512,
                    GenParams.TEMPERATURE:        0.2,
                    GenParams.TOP_P:              0.9,
                    GenParams.REPETITION_PENALTY: 1.05,
                    GenParams.STOP_SEQUENCES:     ["Human:", "---"],
                },
            )
            log.info("ScoreEngine: connected to watsonx.ai (%s).", config.GRANITE_MODEL_ID)
        except Exception as exc:
            log.warning("ScoreEngine: init failed (%s) — heuristic-only.", exc)
            self._model = None

    # ── Public API ──────────────────────────────────────────────────────────

    def evaluate(
        self,
        answer: str,
        history: list[dict],
        interview_config: dict,
    ) -> dict:
        """
        Full evaluation pipeline for one candidate answer.

        Steps:
          1. Extract the question that was just answered from history.
          2. Run heuristic pass (always).
          3. Run LLM scoring pass (when model available).
          4. Merge scores (heuristic 1× + LLM 2×).
          5. Compute STAR breakdown.
          6. Compute mode-weighted overall score.
          7. Generate LLM feedback + improved answer (or heuristic fallbacks).
          8. Return fully populated dict.
        """
        mode     = interview_config.get("interview_type", "mixed").lower()
        question = self._extract_last_question(history)
        role     = interview_config.get("job_role", "Software Engineer")
        level    = interview_config.get("experience_level", "fresher")

        # ── Pass 1: heuristic ────────────────────────────────────────────────
        h_scores = self._heuristic_scores(answer, question, mode)

        # ── Pass 2: LLM scoring ───────────────────────────────────────────────
        llm_scores = self._llm_scores(answer, question, role, level, mode)

        # ── Merge ─────────────────────────────────────────────────────────────
        if llm_scores:
            merged: dict[str, float] = {}
            for dim in ALL_DIMENSIONS:
                h = h_scores.get(dim, 50.0)
                l = llm_scores.get(dim, 50.0)
                merged[dim] = clamp((h + 2.0 * l) / 3.0)
        else:
            merged = {k: clamp(v) for k, v in h_scores.items()}

        # ── STAR breakdown ────────────────────────────────────────────────────
        star = self._star_breakdown(answer)
        merged["star_score"] = star["star_completeness_pct"]

        # ── Weighted overall ──────────────────────────────────────────────────
        weights    = MODE_WEIGHTS.get(mode, MODE_WEIGHTS["mixed"])
        overall    = clamp(sum(merged.get(d, 0.0) * weights.get(d, 0.0)
                               for d in ALL_DIMENSIONS))
        grade      = score_to_grade(overall)

        # ── Feedback + improved answer ────────────────────────────────────────
        feedback, improved = self._generate_feedback_and_improved(
            answer, question, role, level, mode, merged
        )

        # ── Narrative fallback ────────────────────────────────────────────────
        strength, tip = self._heuristic_narrative(merged, mode)

        log.debug(
            "ScoreEngine.evaluate — mode: %s | overall: %.1f | grade: %s",
            mode, overall, grade,
        )

        return {
            "overall_score":    round(overall, 1),
            "grade":            grade,
            "dimension_scores": {k: round(v, 1) for k, v in merged.items()},
            "star_breakdown":   star,
            "feedback":         feedback,
            "improved_answer":  improved,
            "strengths":        strength,
            "improvement_tip":  tip,
            "word_count":       len(answer.split()),
            "mode":             mode,
        }

    # ── Heuristic scoring ────────────────────────────────────────────────────

    def _heuristic_scores(
        self,
        answer: str,
        question: str,
        mode: str,
    ) -> dict[str, float]:
        """
        Fast rule-based scoring — runs in microseconds, always available.
        Returns scores for all 8 dimensions.
        """
        lower = answer.lower()
        wc    = len(answer.split())

        # ── Clarity (structure and length) ───────────────────────────────────
        if wc < 10:
            clarity = 15.0
        elif wc < 30:
            clarity = 42.0
        elif wc <= 220:
            clarity = 65.0 + min(22.0, (wc - 30) * 0.13)
        else:
            clarity = max(60.0, 87.0 - (wc - 220) * 0.04)

        # Penalise excessive filler words
        filler = sum(len(re.findall(p, lower)) for p in _FILLER_PATTERNS)
        clarity = max(0.0, clarity - filler * 4)

        # Reward explicit structuring words
        struct_hits = len(re.findall(
            r"\b(first(?:ly)?|second(?:ly)?|third(?:ly)?|finally|"
            r"in conclusion|to summarise|step \d|to start|next|then)\b",
            lower,
        ))
        clarity = clamp(clarity + struct_hits * 3)

        # ── Communication (register and vocabulary) ───────────────────────────
        # Count domain-relevant multi-syllable words as a vocabulary proxy
        complex_words = len([w for w in answer.split() if len(w) > 8])
        communication = clamp(52.0 + min(25.0, complex_words * 2.5) - filler * 2)

        # ── Confidence ───────────────────────────────────────────────────────
        pos = sum(1 for p in _CONFIDENCE_POS if p in lower)
        neg = sum(1 for n in _CONFIDENCE_NEG if n in lower)
        confidence = clamp(55.0 + pos * 7 - neg * 12)

        # ── Relevance (token overlap) ─────────────────────────────────────────
        relevance = self._relevance_score(answer, question)

        # ── Depth ────────────────────────────────────────────────────────────
        depth_hits = sum(1 for d in _DEPTH_INDICATORS if d in lower)
        depth = clamp(38.0 + depth_hits * 7 + min(18.0, wc * 0.09))

        # ── Problem solving (logical structure) ──────────────────────────────
        has_steps = bool(re.search(
            r"(first|second|1\.|2\.|•|step \d|initially|then i|after that)", lower
        ))
        problem_solving = clamp(50.0 + (18.0 if has_steps else 0.0) + depth_hits * 4)

        # ── Correctness (heuristic — LLM will refine) ────────────────────────
        correctness = clamp(48.0 + depth_hits * 6 + (12.0 if wc >= 60 else 0.0))

        # ── STAR (quick heuristic — will be overwritten by star_breakdown) ───
        star_hits = (
            any(s in lower for s in _STAR_SITUATION) * 25 +
            any(s in lower for s in _STAR_TASK)      * 25 +
            any(s in lower for s in _STAR_ACTION)    * 25 +
            any(s in lower for s in _STAR_RESULT)    * 25
        )
        star_score = float(star_hits)

        return {
            "correctness":    correctness,
            "clarity":        clarity,
            "communication":  communication,
            "confidence":     confidence,
            "relevance":      relevance,
            "depth":          depth,
            "star_score":     star_score,
            "problem_solving":problem_solving,
        }

    def _relevance_score(self, answer: str, question: str) -> float:
        """Token-overlap relevance (0–100), stop-words removed."""
        if not question:
            return 58.0
        STOP = {"a","an","the","is","it","to","of","in","you","i","and",
                "or","what","how","why","when","can","do","be","your","my",
                "me","we","us","this","that","are","was","were","have","has"}
        q_toks = {w for w in re.findall(r"\w+", question.lower()) if w not in STOP}
        a_toks = {w for w in re.findall(r"\w+", answer.lower())   if w not in STOP}
        if not q_toks:
            return 58.0
        overlap = len(q_toks & a_toks) / len(q_toks)
        return clamp(38.0 + overlap * 62.0)

    # ── STAR breakdown ────────────────────────────────────────────────────────

    def _star_breakdown(self, answer: str) -> dict:
        """
        Detect the presence of each STAR component in the answer.
        Returns a dict with boolean flags and a completeness percentage.
        """
        lower    = answer.lower()
        situation = any(s in lower for s in _STAR_SITUATION)
        task      = any(s in lower for s in _STAR_TASK)
        action    = any(s in lower for s in _STAR_ACTION)
        result    = any(s in lower for s in _STAR_RESULT)
        pct       = float(sum([situation, task, action, result]) * 25)
        return {
            "situation":             situation,
            "task":                  task,
            "action":                action,
            "result":                result,
            "star_completeness_pct": pct,
        }

    # ── LLM scoring pass ─────────────────────────────────────────────────────

    def _llm_scores(
        self,
        answer: str,
        question: str,
        role: str,
        level: str,
        mode: str,
    ) -> dict[str, float] | None:
        """
        Ask Granite to score all 8 dimensions as JSON integers (0–100).
        Returns None on any error so heuristic scores are used alone.
        """
        if not self._model:
            return None

        mode_hint = {
            "technical":  "Focus on technical correctness and problem-solving quality.",
            "behavioural":"Focus on STAR structure, depth of examples, and outcome clarity.",
            "hr":         "Focus on communication quality, confidence, and professional tone.",
            "internship": "Be lenient — candidate is early-career. Reward clarity and effort.",
            "resume":     "Verify consistency — does the answer match typical resume claims?",
            "company":    "Focus on cultural fit signals, company-specific relevance, and alignment.",
        }.get(mode, "Evaluate all dimensions equally.")

        prompt = (
            f"You are a professional interview evaluator.\n"
            f"Candidate profile: {level} applying for {role}.\n"
            f"Interview mode: {mode}. {mode_hint}\n\n"
            f"Question asked:\n{truncate(question, 300)}\n\n"
            f"Candidate's answer:\n{truncate(answer, 700)}\n\n"
            f"Score each dimension 0–100 (integers only):\n"
            f"  correctness     — factual or technical accuracy\n"
            f"  clarity         — structure, flow, organisation\n"
            f"  communication   — vocabulary, tone, professional register\n"
            f"  confidence      — assertive vs. hedging language\n"
            f"  relevance       — directly addresses the question\n"
            f"  depth           — examples, specifics, trade-offs\n"
            f"  star_score      — STAR method usage (0 if not applicable)\n"
            f"  problem_solving — logical step-by-step reasoning\n\n"
            f"Output ONLY a single JSON object with exactly these 8 keys.\n"
            f"Example: {{\"correctness\": 72, \"clarity\": 68, "
            f"\"communication\": 75, \"confidence\": 60, "
            f"\"relevance\": 80, \"depth\": 55, "
            f"\"star_score\": 50, \"problem_solving\": 65}}"
        )

        try:
            raw    = self._model.generate_text(prompt=prompt)
            parsed = extract_json_block(raw or "")
            if parsed and all(k in parsed for k in ALL_DIMENSIONS):
                return {k: clamp(float(parsed[k])) for k in ALL_DIMENSIONS}
            log.debug("ScoreEngine LLM: partial JSON (%s)", list((parsed or {}).keys()))
        except Exception as exc:
            log.debug("ScoreEngine LLM pass error: %s", exc)
        return None

    # ── LLM feedback + improved answer ───────────────────────────────────────

    def _generate_feedback_and_improved(
        self,
        answer: str,
        question: str,
        role: str,
        level: str,
        mode: str,
        scores: dict[str, float],
    ) -> tuple[str, str]:
        """
        Call Granite to produce:
          1. Constructive multi-sentence feedback on the answer.
          2. A model improved-answer that the candidate can learn from.

        Falls back to heuristic text when the model is unavailable.
        """
        if not self._model:
            return self._heuristic_feedback(scores, mode), self._heuristic_improved(question, mode)

        # Identify the two lowest-scoring dimensions to anchor feedback
        sorted_dims = sorted(scores.items(), key=lambda x: x[1])
        weak_dims   = [d for d, _ in sorted_dims[:2]]
        strong_dims = [d for d, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:2]]

        star_hint = ""
        if mode in ("behavioural", "hr") and scores.get("star_score", 0) < 75:
            star_hint = (
                "Note: the answer lacks clear STAR structure "
                "(Situation / Task / Action / Result). "
                "Mention this in feedback.\n"
            )

        prompt = (
            f"You are a professional interview coach evaluating a {level} "
            f"candidate for a {role} role.\n"
            f"Interview mode: {mode}.\n"
            f"{star_hint}\n"
            f"Question that was asked:\n{truncate(question, 300)}\n\n"
            f"Candidate's answer:\n{truncate(answer, 600)}\n\n"
            f"Strong dimensions: {', '.join(strong_dims)}\n"
            f"Weak dimensions:   {', '.join(weak_dims)}\n\n"
            f"Task — respond with ONLY a valid JSON object containing these two keys:\n"
            f"  \"feedback\"       : 3–5 sentences of specific, constructive feedback.\n"
            f"                      Start with one positive observation, then address "
            f"the weak dimensions. Be actionable and encouraging.\n"
            f"  \"improved_answer\": A model answer (80–150 words) that demonstrates\n"
            f"                      how a strong candidate would answer the same question.\n"
            f"                      {'Use clear STAR structure.' if mode in ('behavioural','hr') else ''}\n\n"
            f"Output ONLY the JSON object, nothing else.\n"
            f"Example format:\n"
            f"{{\"feedback\": \"...\", \"improved_answer\": \"...\"}}"
        )

        try:
            raw    = self._model.generate_text(prompt=prompt)
            parsed = extract_json_block(raw or "")
            if parsed and "feedback" in parsed and "improved_answer" in parsed:
                fb  = str(parsed["feedback"]).strip()
                imp = str(parsed["improved_answer"]).strip()
                if fb and imp:
                    return fb, imp
            log.debug("ScoreEngine feedback: incomplete JSON, using fallback.")
        except Exception as exc:
            log.debug("ScoreEngine feedback LLM error: %s", exc)

        return self._heuristic_feedback(scores, mode), self._heuristic_improved(question, mode)

    # ── Heuristic fallbacks ───────────────────────────────────────────────────

    @staticmethod
    def _heuristic_feedback(scores: dict[str, float], mode: str) -> str:
        """Generate rule-based feedback text when LLM is unavailable."""
        sorted_dims = sorted(scores.items(), key=lambda x: x[1])
        worst,  ws  = sorted_dims[0]
        second, _   = sorted_dims[1]
        best,   bs  = sorted(scores.items(), key=lambda x: x[1], reverse=True)[0]

        positive_map = {
            "correctness":    "Your answer was factually accurate.",
            "clarity":        "Your answer was well structured and easy to follow.",
            "communication":  "You communicated your points in a professional tone.",
            "confidence":     "You came across as confident and self-assured.",
            "relevance":      "Your answer was highly relevant to the question.",
            "depth":          "You provided good depth with examples and specifics.",
            "star_score":     "Your answer followed a clear STAR structure.",
            "problem_solving":"You demonstrated a logical, step-by-step approach.",
        }
        tip_map = {
            "correctness":    "Try to include more precise technical details or facts to strengthen correctness.",
            "clarity":        "Use a clear structure: 'First… then… finally…' to improve flow.",
            "communication":  "Work on professional vocabulary and avoid filler words.",
            "confidence":     "Replace phrases like 'I think maybe' with direct statements.",
            "relevance":      "Make sure to directly address the question before expanding.",
            "depth":          "Add a specific real-world example to add depth to your answer.",
            "star_score":     "Structure your answer using STAR: Situation, Task, Action, Result.",
            "problem_solving":"Walk through your reasoning step by step to show your thinking process.",
        }
        pos   = positive_map.get(best, "Good effort on your answer.")
        tip1  = tip_map.get(worst, "Practise answering more questions to improve.")
        tip2  = tip_map.get(second, "")
        star_note = ""
        if mode in ("behavioural", "hr") and scores.get("star_score", 100) < 50:
            star_note = (" For behavioural questions, always structure your answer using "
                         "STAR: Situation, Task, Action, Result.")
        return f"{pos} {tip1} {tip2}{star_note}".strip()

    @staticmethod
    def _heuristic_improved(question: str, mode: str) -> str:
        """Return a generic improved-answer template when LLM is unavailable."""
        templates = {
            "behavioural": (
                "In my previous role, [describe the situation briefly — 1 sentence]. "
                "My task was to [specific responsibility]. "
                "I took action by [concrete steps I followed]. "
                "As a result, [measurable outcome or learning]. "
                "This experience taught me [key takeaway]."
            ),
            "hr": (
                "I am excited about this role because it aligns with my career goal of "
                "[specific goal]. I bring [2–3 relevant strengths]. "
                "I am particularly drawn to [something specific about the company/role]. "
                "I believe I can contribute [concrete value] within [timeframe]."
            ),
            "technical": (
                "The answer to this question involves [core concept]. "
                "For example, [concrete illustration]. "
                "The key trade-offs to consider are [trade-off A] versus [trade-off B]. "
                "In practice, I would [specific implementation approach], because [reason]."
            ),
            "internship": (
                "From my academic experience, [relevant coursework or project]. "
                "I applied this by [specific task]. "
                "I learned that [key insight]. "
                "I would approach this professionally by [clear plan of action]."
            ),
        }
        return templates.get(mode, templates["technical"])

    @staticmethod
    def _heuristic_narrative(
        scores: dict[str, float],
        mode: str,
    ) -> tuple[str, str]:
        """Return (strength_sentence, improvement_tip) rule-based strings."""
        sorted_dims = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        best, _     = sorted_dims[0]
        worst, _    = sorted(scores.items(), key=lambda x: x[1])[0]

        strength_map = {
            "correctness":    "Your answer demonstrated solid technical knowledge.",
            "clarity":        "Your answer was clearly structured and easy to follow.",
            "communication":  "You communicated with a professional and clear tone.",
            "confidence":     "You answered with confidence and conviction.",
            "relevance":      "Your answer was highly relevant to the question asked.",
            "depth":          "You showed good depth by including examples and specifics.",
            "star_score":     "Your answer followed the STAR method effectively.",
            "problem_solving":"Your problem-solving approach was logical and structured.",
        }
        tip_map = {
            "correctness":    "Include more precise technical facts or definitions.",
            "clarity":        "Use 'First…, Then…, Finally…' to structure your answer.",
            "communication":  "Avoid filler words; use professional vocabulary.",
            "confidence":     "Replace hedging phrases with direct, assertive statements.",
            "relevance":      "Start by directly answering the question before elaborating.",
            "depth":          "Add a concrete real-world example to deepen your answer.",
            "star_score":     "Use STAR structure: Situation → Task → Action → Result.",
            "problem_solving":"Walk through your reasoning step by step.",
        }
        return (
            strength_map.get(best, "Good effort on your answer."),
            tip_map.get(worst, "Keep practising for stronger answers."),
        )

    # ── History helper ────────────────────────────────────────────────────────

    @staticmethod
    def _extract_last_question(history: list[dict]) -> str:
        """Return the most recent assistant message (the question just asked)."""
        for msg in reversed(history):
            if msg.get("role") == "assistant":
                return msg.get("content", "")
        return ""
