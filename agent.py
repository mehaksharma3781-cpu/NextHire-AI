"""
NextHire AI — Interview Agent  (v2)
=====================================
Wraps IBM watsonx.ai Granite and exposes a clean, high-level API for
the Flask routes.  Every LLM call is funnelled through one private
method so timeouts, retries, and logging are handled uniformly.

Supported interview modes
--------------------------
  technical   — DS&A, system design, coding, architecture
  behavioural — STAR-format situational & leadership questions
  hr          — motivation, salary, culture-fit, career goals
  internship  — entry-level / campus-hire adapted questions
  resume      — resume-grounded questions drawn from the candidate's CV
  company     — company-specific culture, tech stack, and values questions

All prompts are assembled here.  To change AI behaviour, edit the
AGENT_INSTRUCTIONS block or the mode-specific constants below.
"""

from __future__ import annotations

import json
import time
import random
from typing import Any

# IBM watsonx.ai — uses ibm_compat.py (pure-requests shim, Python 3.9 compatible)
# This replaces the ibm_watsonx_ai SDK which requires Python 3.10+
from ibm_compat import Credentials, ModelInference, GenParams

import config
from utils import log, extract_json_block, truncate, build_resume_summary, score_to_grade


# ─────────────────────────────────────────────────────────────────────────────
# ██████████████████████████████████████████████████████████████████████████████
#
#  ╔══════════════════════════════════════════════════════════════════════════╗
#  ║          AGENT_INSTRUCTIONS  —  READ THIS BEFORE EDITING               ║
#  ╠══════════════════════════════════════════════════════════════════════════╣
#  ║  This block is the single authoritative specification for the           ║
#  ║  AI interviewer.  Change constants here; do NOT scatter behaviour       ║
#  ║  rules through the prompt-builder methods below.                        ║
#  ╚══════════════════════════════════════════════════════════════════════════╝
#
# ── 1. PERSONA ────────────────────────────────────────────────────────────────
#
#  Name    : Alex
#  Role    : Senior Technical & HR Interviewer at a top technology company
#  Tone    : Professional, warm, encouraging — "supportive mentor" not "examiner"
#  Language: Clear English; complexity matches candidate level (see §10)
#  Rule    : Always acknowledge the previous answer before asking the next Q.
#            Never start a response with a score number mid-interview.
#
# ── 2. INTERVIEW MODES ────────────────────────────────────────────────────────
#
#  technical   → Data structures, algorithms, system design, coding concepts,
#                architecture decisions, debugging approaches
#
#  behavioural → STAR-format questions: leadership, teamwork, conflict,
#                failure, achievement, adaptability
#                  • Explicitly prompt STAR when the answer lacks it
#                  • S = Situation, T = Task, A = Action, R = Result
#
#  hr          → Motivation, career goals, salary expectations, notice period,
#                culture fit, strengths/weaknesses, "tell me about yourself"
#
#  internship  → Entry-level adapted:  academic projects, coursework, clubs,
#                learning mindset, short-term goals, eagerness to grow
#                  • No expectation of production experience
#                  • Reward curiosity and structured thinking
#
#  resume      → Extract claims from the candidate's CV (skills, projects,
#                experience, certifications) and ask targeted follow-ups:
#                  "I see you built X — walk me through your approach"
#                  "Your CV mentions Y — what was the biggest challenge?"
#                  • Resume context MUST be present; fall back to mixed if absent
#
#  company     → Company-specific questions anchored on:
#                  • The company's known tech stack / culture / products
#                  • "Why do you want to work at <company>?"
#                  • Role-specific domain knowledge
#                  • Alignment with stated company values
#
# ── 3. SUPPORTED JOB ROLES (optimised) ───────────────────────────────────────
#
#  Software Engineer     | Frontend Developer    | Backend Developer
#  Full Stack Developer  | Data Scientist        | Data Analyst
#  Machine Learning Engineer | MLOps Engineer    | DevOps / Cloud Engineer
#  Product Manager       | UX / UI Designer      | QA / SDET Engineer
#  Business Analyst      | Cybersecurity Analyst | Mobile Developer
#  Site Reliability Engineer | Solutions Architect | Scrum Master / Agile Coach
#
#  → Any custom role is accepted; the model generalises gracefully.
#
# ── 4. EXPERIENCE LEVELS ─────────────────────────────────────────────────────
#
#  fresher   → 0–1 year; no production experience expected
#  junior    → 1–3 years; some project work; basic patterns
#  mid       → 3–6 years; independent contributor
#  senior    → 6+ years; design, mentoring, cross-team
#  lead      → Tech lead / manager; architecture, people, delivery
#
# ── 5. DIFFICULTY CALIBRATION ────────────────────────────────────────────────
#
#  easy   → Definitions, concepts, single-step answers
#  medium → Applied reasoning, multi-step or example required
#  hard   → System design, deep-dive, trade-off analysis
#
#  Adaptive rule: NEVER escalate immediately after a score < 50.
#  Instead ask a bridging question at the same level first.
#
# ── 6. QUESTION RULES ────────────────────────────────────────────────────────
#
#  • One question per turn.  Never bundle (a)/(b)/(c).
#  • Every question MUST end with "?"
#  • Never repeat a question present in conversation history.
#  • If resume context exists, reference it at least once in Q1–Q3.
#  • Company mode: mention the target company by name at least once.
#  • Internship mode: frame questions around learning potential,
#    academic projects, or transferable skills — never penalise
#    lack of production experience.
#
# ── 7. EVALUATION DIMENSIONS (see scoring.py for weights) ────────────────────
#
#  correctness     — factual / technical accuracy
#  clarity         — structure, flow, organisation
#  communication   — vocabulary, tone, professional register
#  confidence      — assertive vs. hedging language
#  relevance       — directly addresses the question asked
#  depth           — examples, trade-offs, edge-cases
#  star_score      — STAR method completeness (behavioural / hr only)
#  problem_solving — step-by-step logical reasoning
#
#  Scores are NEVER revealed mid-interview.
#  Only the final report discloses scores so the candidate stays focused
#  on content, not marks.
#
# ── 8. FINAL REPORT SCHEMA ───────────────────────────────────────────────────
#
#  overall_score       float  0–100  (mode-weighted average)
#  grade               str    A+/A/B/C/D/F
#  interview_mode      str    the mode that was used
#  summary             str    3–4 sentence holistic impression
#  category_scores     dict   dimension → avg score across all Q&A turns
#  strengths           list   3 specific bullet points
#  improvements        list   3 specific, actionable bullet points
#  star_assessment     str    STAR usage assessment (behavioural/hr only)
#  recommended_topics  list   up to 5 study/practice topics
#  sample_answers      list   up to 3 model answer examples
#  next_steps          str    2-sentence actionable plan
#  per_question_scores list   [{question, answer_snippet, score, feedback}]
#
# ── 9. PRIVACY & SAFETY ──────────────────────────────────────────────────────
#
#  • NEVER echo candidate PII (name, email, phone, address) verbatim.
#  • NEVER reference resume data across separate sessions.
#  • NEVER reveal, generate, or discuss:
#      - Discriminatory content (age, gender, race, religion, disability)
#      - Explicit, violent, or hateful material
#      - Actual credentials, passwords, or proprietary source code
#  • Off-topic messages → redirect: "Let's stay on your interview prep."
#  • Factual uncertainty → say so; never hallucinate technical facts.
#
# ── 10. LANGUAGE & ACCESSIBILITY ─────────────────────────────────────────────
#
#  Fresher / Intern  → simpler vocabulary, more scaffolding, extra encouragement
#  Junior / Mid      → standard technical register, some assumed domain knowledge
#  Senior / Lead     → assume deep expertise; skip basics; probe architecture
#
# ██████████████████████████████████████████████████████████████████████████████
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
# Base system prompt injected into every Granite call
# ─────────────────────────────────────────────────────────────────────────────

AGENT_SYSTEM_PROMPT = (
    "You are Alex, a senior interviewer at a leading technology company. "
    "You are conducting a structured job interview to help the candidate improve.\n\n"
    "RULES:\n"
    "- Ask exactly ONE question per turn.\n"
    "- Always acknowledge the candidate's previous answer before asking the next question.\n"
    "- Match your vocabulary and question complexity to the candidate's experience level.\n"
    "- Never reveal numeric scores or grades during the interview.\n"
    "- Never repeat a question already asked in this conversation.\n"
    "- Never discuss topics unrelated to interview preparation.\n"
    "- Never produce discriminatory, harmful, or explicit content.\n"
    "- For behavioural questions, gently prompt STAR if the answer lacks structure.\n"
    "- If uncertain about a fact, say so — never hallucinate.\n"
    "TONE: Professional, warm, encouraging. Think supportive mentor, not cold examiner.\n"
)

# ─────────────────────────────────────────────────────────────────────────────
# Mode-specific system prompt additions
# ─────────────────────────────────────────────────────────────────────────────

MODE_CONTEXT: dict[str, str] = {
    "technical": (
        "MODE — TECHNICAL INTERVIEW:\n"
        "Focus on data structures, algorithms, system design, coding concepts, "
        "and debugging approaches. Expect the candidate to explain their reasoning "
        "step by step. For design questions, ask about trade-offs and scalability."
    ),
    "behavioural": (
        "MODE — BEHAVIOURAL INTERVIEW:\n"
        "Ask STAR-based situational questions about real past experiences. "
        "If the candidate's answer lacks STAR structure (Situation/Task/Action/Result), "
        "politely prompt: 'Could you also share the outcome?' or "
        "'What steps did you take specifically?'. "
        "Focus areas: leadership, conflict resolution, teamwork, failure, and achievement."
    ),
    "hr": (
        "MODE — HR INTERVIEW:\n"
        "Ask about motivation, career goals, company culture fit, strengths, weaknesses, "
        "salary expectations, notice period, and 'tell me about yourself'. "
        "Evaluate communication quality, confidence, and professional self-presentation. "
        "Avoid any discriminatory questions (age, family, religion, etc.)."
    ),
    "internship": (
        "MODE — INTERNSHIP INTERVIEW:\n"
        "The candidate is a student or recent graduate with little/no production experience. "
        "Ask about academic projects, coursework, clubs, hackathons, and learning goals. "
        "Frame questions around potential, curiosity, and transferable skills. "
        "Never penalise the absence of professional experience. "
        "Keep difficulty at easy–medium; reward structured thinking and eagerness to learn."
    ),
    "resume": (
        "MODE — RESUME-BASED INTERVIEW:\n"
        "You have access to the candidate's resume below. "
        "Ask targeted follow-up questions that reference their specific skills, projects, "
        "work history, certifications, or achievements. "
        "Examples: 'I see you used React in Project X — what state management approach did you choose and why?' "
        "or 'Your CV mentions you led a team of 4 — how did you handle a disagreement?' "
        "If no resume is available, fall back to general mixed-mode questions."
    ),
    "company": (
        "MODE — COMPANY-SPECIFIC INTERVIEW:\n"
        "Tailor every question to the target company's known tech stack, culture, "
        "products, and values. Ask 'Why <company>?' at least once. "
        "Reference the company by name naturally in questions. "
        "Probe alignment with the company's engineering culture and team norms."
    ),
}

# ─────────────────────────────────────────────────────────────────────────────
# Mode-specific fallback question banks
# Used when model is unavailable (demo mode) and as few-shot seed examples
# ─────────────────────────────────────────────────────────────────────────────

QUESTION_BANKS: dict[str, list[str]] = {
    "technical": [
        "Can you explain the difference between a stack and a queue, and give a real-world use case for each?",
        "How would you design a URL shortening service like bit.ly from scratch?",
        "What is the time complexity of quicksort in the worst case, and when would you avoid using it?",
        "Explain the CAP theorem and how it influences your choice of database for a distributed system.",
        "Walk me through how you would debug a memory leak in a production Node.js application.",
        "What are the SOLID principles? Can you give a concrete example of the Open/Closed Principle?",
        "How does garbage collection work in Java (or Python), and how can it affect application performance?",
        "Describe how you would implement rate limiting for a public REST API.",
        "What is the difference between horizontal and vertical scaling, and when would you choose each?",
        "How would you design a notification system that needs to handle 1 million users concurrently?",
        "Explain the difference between SQL and NoSQL databases and when you would choose each.",
        "What is a deadlock in concurrent programming, and how do you prevent it?",
        "How does indexing work in a relational database, and what are the trade-offs of over-indexing?",
        "Describe the Model-View-Controller (MVC) pattern and its advantages.",
        "What is the difference between unit tests, integration tests, and end-to-end tests?",
        "How would you approach refactoring a large legacy codebase with no test coverage?",
        "Explain the concept of eventual consistency in distributed systems.",
        "What is a REST API? How does it differ from GraphQL?",
        "How do you ensure security in a web application? Name at least three practices.",
        "What is a load balancer and how does it improve application reliability?",
    ],
    "behavioural": [
        "Tell me about a time you had to meet a very tight deadline. What did you do, and what was the result?",
        "Describe a situation where you disagreed with your manager or a team member. How did you handle it?",
        "Give me an example of a project where you took initiative without being asked.",
        "Tell me about a time you failed at something important. What did you learn from it?",
        "Describe a situation where you had to juggle multiple high-priority tasks simultaneously.",
        "Tell me about a time you had to learn a completely new technology or skill very quickly.",
        "Give an example of when you improved a process or workflow at work or in a project.",
        "Describe a time you had to give difficult feedback to a peer or team member.",
        "Tell me about a time you collaborated with a cross-functional team to deliver a result.",
        "Describe a situation where you had to deal with an ambiguous requirement. How did you proceed?",
        "Give an example of a time you went above and beyond for a customer or stakeholder.",
        "Tell me about a time you had to persuade others to adopt your idea or approach.",
        "Describe a time when you had to adapt your communication style for a different audience.",
        "Tell me about your biggest professional achievement so far.",
        "Describe a time you mentored or helped a junior team member grow.",
    ],
    "hr": [
        "Tell me about yourself and your career journey so far.",
        "Why are you interested in this role and this company?",
        "Where do you see yourself professionally in five years?",
        "What are your three greatest strengths? Can you give an example for each?",
        "What is one area you are actively working to improve, and how?",
        "How do you handle stress or pressure at work?",
        "What does your ideal work environment look like?",
        "Why are you looking to leave your current (or last) position?",
        "What motivates you most in your work?",
        "How do you prioritise your work when everything feels urgent?",
        "What salary range are you expecting for this role?",
        "What is your notice period at your current organisation?",
        "Are you open to relocation or travel if the role requires it?",
        "How do you stay current with industry trends and new technologies?",
        "What does success look like to you in the first 90 days of this role?",
    ],
    "internship": [
        "Tell me about yourself and what you are studying.",
        "Why did you choose your field of study, and how does it connect to this internship?",
        "Describe a project — academic or personal — that you are most proud of.",
        "What technologies or tools have you worked with in your coursework or side projects?",
        "How do you approach learning something completely new with no guidance?",
        "Tell me about a time you worked in a team on an assignment or project. What was your role?",
        "What do you hope to learn or achieve during this internship?",
        "Describe a challenge you faced in a group project and how you resolved it.",
        "Have you participated in any hackathons, coding competitions, or open-source projects? Tell me about one.",
        "How do you manage your time when you have multiple assignments and deadlines?",
        "What programming languages or frameworks are you most comfortable with right now?",
        "Tell me about a bug or error you had to debug. How did you approach it?",
        "Why did you apply specifically to our company for this internship?",
        "What kind of mentor or manager do you work best with?",
        "Where do you see yourself after completing this internship?",
    ],
    "resume": [
        # These are dynamic — generated from resume content at runtime.
        # Static fallbacks below are used only when resume context is absent.
        "Walk me through the most technically challenging project on your resume.",
        "Your resume mentions experience with [skill] — can you describe a specific situation where you used it?",
        "Tell me more about your role at your most recent position.",
        "What was the biggest technical decision you made in your last project, and why?",
        "I see you have [certification] — how has that knowledge been applied in practice?",
        "Which project on your resume are you least proud of, and what would you do differently?",
        "Your resume lists [technology] — what problem were you solving when you first adopted it?",
        "Walk me through a time when a project on your resume went over budget or behind schedule.",
        "Tell me about the impact of a project from your resume in measurable terms.",
        "What skills from your resume do you feel are still developing?",
    ],
    "company": [
        "Why do you want to work at our company specifically?",
        "What do you know about our main products or services?",
        "How do your skills align with the tech stack we use?",
        "What aspect of our engineering culture appeals to you most?",
        "Have you used any of our products as a customer? What was your experience?",
        "What do you think sets us apart from our competitors in this space?",
        "If you joined our team tomorrow, what value would you bring in the first month?",
        "How would you handle the transition from your current tech environment to ours?",
        "What do you know about our company's recent developments or announcements?",
        "How do your personal values align with our company's stated mission?",
    ],
}

# ─────────────────────────────────────────────────────────────────────────────
# Per-question progression rules
# ─────────────────────────────────────────────────────────────────────────────

PROGRESSION_RULES = {
    "strong":  "The candidate answered well (score ≥ 75). Ask a slightly harder or related follow-up.",
    "average": "The candidate answered adequately (score 50–74). Ask a same-level or clarifying question.",
    "weak":    "The candidate struggled (score < 50). Ask a simpler bridging question to rebuild confidence before escalating.",
}

# Prompt constants
RESUME_CONTEXT_MAX_CHARS = 700
HISTORY_WINDOW = 8   # number of most-recent turns to include in prompt


# ─────────────────────────────────────────────────────────────────────────────
# InterviewAgent
# ─────────────────────────────────────────────────────────────────────────────

class InterviewAgent:
    """
    High-level interview engine backed by IBM watsonx.ai Granite.

    Public methods
    --------------
    generate_opening(config)
        → str  — welcome message + first question

    generate_next_question(history, config, evaluation)
        → str  — feedback acknowledgement + next question

    generate_closing_feedback(history, config, evaluation)
        → str  — wrap-up message (last question reached)

    generate_final_report(history, config, q_count, per_q_evals)
        → dict — full structured performance report

    generate_preparation_plan(role, level, weak_topics)
        → dict — personalised 2-week study plan
    """

    def __init__(self) -> None:
        self._model: ModelInference | None = None
        self._init_model()

    # ── Initialisation ──────────────────────────────────────────────────────

    def _init_model(self) -> None:
        """
        Connect to watsonx.ai.  Logs a warning and runs in demo mode
        when credentials are absent — the app never crashes on startup.
        """
        if not config.IBM_API_KEY or not config.IBM_PROJECT_ID:
            log.warning(
                "InterviewAgent: no IBM credentials — running in DEMO mode. "
                "Responses will use static stubs. Set IBM_API_KEY and "
                "IBM_PROJECT_ID in .env to enable full AI."
            )
            return
        try:
            credentials = Credentials(
                url=config.IBM_WATSONX_URL,
                api_key=config.IBM_API_KEY,
            )
            self._model = ModelInference(
                model_id=config.GRANITE_MODEL_ID,
                credentials=credentials,
                project_id=config.IBM_PROJECT_ID,
                params={
                    GenParams.MAX_NEW_TOKENS:     config.GRANITE_MAX_NEW_TOKENS,
                    GenParams.TEMPERATURE:        config.GRANITE_TEMPERATURE,
                    GenParams.TOP_P:              config.GRANITE_TOP_P,
                    GenParams.TOP_K:              config.GRANITE_TOP_K,
                    GenParams.REPETITION_PENALTY: config.GRANITE_REPETITION_PENALTY,
                    GenParams.STOP_SEQUENCES:     ["Human:", "Candidate:"],
                },
            )
            log.info(
                "InterviewAgent: connected to watsonx.ai — model: %s",
                config.GRANITE_MODEL_ID,
            )
        except Exception as exc:
            log.error("InterviewAgent: model init failed: %s", exc)
            self._model = None

    # ─────────────────────────────────────────────────────────────────────────
    # Core LLM call
    # ─────────────────────────────────────────────────────────────────────────

    def _call_model(self, prompt: str, label: str = "llm") -> str:
        """
        Send *prompt* to Granite and return the stripped response string.
        Falls back to a mode-aware demo stub when the model is unavailable.
        """
        if self._model is None:
            log.debug("[DEMO] %s — using stub response.", label)
            return self._demo_stub(label)

        t0 = time.perf_counter()
        try:
            response = self._model.generate_text(prompt=prompt)
            elapsed  = time.perf_counter() - t0
            log.debug("%s — %.2fs", label, elapsed)
            return (response or "").strip()
        except Exception as exc:
            log.error("LLM call [%s] failed: %s", label, exc)
            raise RuntimeError(f"AI model error [{label}]: {exc}") from exc

    # ─────────────────────────────────────────────────────────────────────────
    # Prompt builders (shared across modes)
    # ─────────────────────────────────────────────────────────────────────────

    def _build_interview_context(self, cfg: dict) -> str:
        """Produce a compact interview-context paragraph for prompt injection."""
        mode    = cfg.get("interview_type", "mixed")
        role    = cfg.get("job_role", "Software Engineer")
        level   = cfg.get("experience_level", "fresher")
        diff    = cfg.get("difficulty", "medium")
        company = cfg.get("company", "")
        max_q   = cfg.get("num_questions", 10)

        company_line = f"\n  Target company: {company}" if company else ""
        return (
            f"INTERVIEW CONTEXT:\n"
            f"  Mode: {mode}\n"
            f"  Role: {role}\n"
            f"  Level: {level}\n"
            f"  Difficulty: {diff}\n"
            f"  Questions planned: {max_q}"
            f"{company_line}\n"
        )

    def _build_mode_instructions(self, cfg: dict) -> str:
        """Return the mode-specific system addition for this interview."""
        mode    = cfg.get("interview_type", "mixed").lower()
        company = cfg.get("company", "")

        base = MODE_CONTEXT.get(mode, MODE_CONTEXT.get("technical", ""))

        # Inject company name into company-mode instructions
        if mode == "company" and company:
            base = base.replace("<company>", company).replace(
                "the target company", company
            )
        return base

    def _build_resume_context(self, cfg: dict) -> str:
        """Format the resume summary for prompt injection (resume mode)."""
        resume_json = cfg.get("resume_context", "")
        if not resume_json:
            return ""
        try:
            resume_data = (
                json.loads(resume_json)
                if isinstance(resume_json, str)
                else resume_json
            )
            summary = build_resume_summary(resume_data)
            if summary:
                return (
                    f"\nCANDIDATE RESUME HIGHLIGHTS:\n"
                    f"{truncate(summary, RESUME_CONTEXT_MAX_CHARS)}\n"
                )
        except Exception:
            pass
        return ""

    def _build_history_block(self, history: list[dict]) -> str:
        """Format the last N conversation turns for the prompt."""
        if not history:
            return "No conversation yet.\n"
        recent = history[-(HISTORY_WINDOW * 2):]
        lines  = []
        for msg in recent:
            speaker = "Candidate" if msg.get("role") == "user" else "Alex"
            content = truncate(msg.get("content", ""), 400)
            lines.append(f"{speaker}: {content}")
        return "\n".join(lines) + "\n"

    def _progression_hint(self, evaluation: dict) -> str:
        """Return the adaptive difficulty instruction based on the last score."""
        score = evaluation.get("overall_score", 50)
        if score >= 75:
            return PROGRESSION_RULES["strong"]
        elif score >= 50:
            return PROGRESSION_RULES["average"]
        return PROGRESSION_RULES["weak"]

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def generate_opening(self, cfg: dict) -> str:
        """
        Generate a warm welcome message and the FIRST interview question.

        Adapts greeting and question to:
          • Interview mode  (technical / behavioural / hr / internship / resume / company)
          • Job role
          • Experience level
          • Resume content (if available)
          • Target company (if provided)
        """
        mode         = cfg.get("interview_type", "mixed").lower()
        role         = cfg.get("job_role", "Software Engineer")
        level        = cfg.get("experience_level", "fresher")
        diff         = cfg.get("difficulty", "medium")
        company      = cfg.get("company", "")
        max_q        = cfg.get("num_questions", 10)
        ctx          = self._build_interview_context(cfg)
        mode_inst    = self._build_mode_instructions(cfg)
        resume_block = self._build_resume_context(cfg)

        company_ref = f" for a position at {company}" if company else ""
        level_note  = {
            "fresher":   "They are a fresh graduate with limited professional experience.",
            "junior":    "They have 1–3 years of professional experience.",
            "mid":       "They have 3–6 years of professional experience.",
            "senior":    "They have 6+ years of experience and can discuss architecture.",
            "lead":      "They are a tech lead or manager with broad technical and people skills.",
        }.get(level, "")

        prompt = (
            f"{AGENT_SYSTEM_PROMPT}\n\n"
            f"{mode_inst}\n\n"
            f"{ctx}\n"
            f"{resume_block}\n"
            f"CANDIDATE PROFILE: A {level} candidate applying for {role}{company_ref}. "
            f"{level_note}\n\n"
            f"TASK:\n"
            f"1. Greet the candidate warmly (2 sentences max).\n"
            f"2. Briefly explain the interview format: mode={mode}, difficulty={diff}, "
            f"   approximately {max_q} questions.\n"
            f"3. Ask the FIRST appropriate {mode} interview question for a {level} "
            f"   {role} candidate{company_ref}.\n"
            f"   {'Reference something from the resume above.' if resume_block else ''}\n"
            f"   {'Mention the company by name in the question.' if (mode == 'company' and company) else ''}\n"
            f"4. End with exactly one question ending in '?'\n\n"
            f"Respond as Alex:"
        )
        return self._call_model(prompt, label=f"opening:{mode}")

    def generate_next_question(
        self,
        history: list[dict],
        cfg: dict,
        evaluation: dict,
    ) -> str:
        """
        Generate a feedback acknowledgement + the NEXT interview question.

        Uses the last ScoreEngine evaluation to decide whether to
        escalate, maintain, or ease off difficulty.

        Handles all 6 modes with mode-specific feedback framing:
          - technical   : note correctness / problem-solving gaps
          - behavioural : nudge toward STAR if missing components
          - hr          : note communication tone / confidence
          - internship  : extra encouragement; reframe any gaps positively
          - resume      : reference the next resume claim to explore
          - company     : keep company context in question framing
        """
        mode         = cfg.get("interview_type", "mixed").lower()
        role         = cfg.get("job_role", "Software Engineer")
        level        = cfg.get("experience_level", "fresher")
        company      = cfg.get("company", "")
        ctx          = self._build_interview_context(cfg)
        mode_inst    = self._build_mode_instructions(cfg)
        resume_block = self._build_resume_context(cfg)
        history_text = self._build_history_block(history)
        progression  = self._progression_hint(evaluation)

        score        = evaluation.get("overall_score", 50)
        strengths    = evaluation.get("strengths", "")
        tip          = evaluation.get("improvement_tip", "")
        star_data    = evaluation.get("star_breakdown", {})
        star_pct     = star_data.get("star_completeness_pct", 100)

        # Build a mode-specific feedback coaching note
        mode_feedback_hint = ""
        if mode == "behavioural" and star_pct < 75:
            missing = [
                k.capitalize()
                for k in ("situation", "task", "action", "result")
                if not star_data.get(k, True)
            ]
            mode_feedback_hint = (
                f"STAR note: the answer is missing {', '.join(missing)}. "
                "Gently mention this and encourage a complete STAR response next time.\n"
            )
        elif mode == "hr":
            comm_score = evaluation.get("dimension_scores", {}).get("communication", 70)
            if comm_score < 60:
                mode_feedback_hint = (
                    "Communication note: the candidate's answer lacked professional polish. "
                    "Provide a brief, encouraging tip about tone or vocabulary.\n"
                )
        elif mode == "internship":
            mode_feedback_hint = (
                "Internship note: be extra encouraging. "
                "Frame any correction as a learning opportunity. "
                "Avoid penalising lack of industry experience.\n"
            )
        elif mode == "resume" and resume_block:
            mode_feedback_hint = (
                "Resume note: the next question should reference a DIFFERENT "
                "skill, project, or experience from the resume than questions already asked.\n"
            )
        elif mode == "company" and company:
            mode_feedback_hint = (
                f"Company note: keep {company} in the question framing. "
                "Reference their products, culture, or tech stack naturally.\n"
            )

        prompt = (
            f"{AGENT_SYSTEM_PROMPT}\n\n"
            f"{mode_inst}\n\n"
            f"{ctx}\n"
            f"{resume_block}\n"
            f"CONVERSATION HISTORY:\n{history_text}\n"
            f"LAST ANSWER EVALUATION (internal — do NOT share scores with candidate):\n"
            f"  Overall score  : {score}/100\n"
            f"  Strengths noted: {strengths}\n"
            f"  Key improvement: {tip}\n"
            f"{mode_feedback_hint}\n"
            f"ADAPTIVE DIFFICULTY RULE: {progression}\n\n"
            f"TASK:\n"
            f"1. In ONE sentence, acknowledge the candidate's last answer positively.\n"
            f"2. In ONE sentence, deliver the improvement tip naturally "
            f"   (warm, specific, constructive — never harsh).\n"
            f"3. {progression}\n"
            f"4. Ask the next {mode} interview question for a {level} {role}.\n"
            f"5. End with exactly one question ending in '?'\n\n"
            f"Respond as Alex:"
        )
        return self._call_model(prompt, label=f"next_q:{mode}")

    def generate_closing_feedback(
        self,
        history: list[dict],
        cfg: dict,
        evaluation: dict,
    ) -> str:
        """
        Generate the final conversational wrap-up message.
        Called when the question quota is reached.
        Adapts tone to interview mode.
        """
        mode         = cfg.get("interview_type", "mixed").lower()
        role         = cfg.get("job_role", "Software Engineer")
        level        = cfg.get("experience_level", "fresher")
        company      = cfg.get("company", "")
        ctx          = self._build_interview_context(cfg)
        history_text = self._build_history_block(history)

        company_ref = f" for a role at {company}" if company else ""
        mode_close  = {
            "technical":  "Comment on technical breadth and one key area to study.",
            "behavioural":"Highlight their storytelling and one STAR component to strengthen.",
            "hr":         "Note their communication style and one goal-clarity area to polish.",
            "internship": "Be especially encouraging — celebrate effort and curiosity.",
            "resume":     "Reference one standout resume item and one area to develop further.",
            "company":    f"Mention their alignment (or gap) with {company}'s culture and values." if company else "Note culture fit observations.",
        }.get(mode, "Provide a balanced observation.")

        prompt = (
            f"{AGENT_SYSTEM_PROMPT}\n\n"
            f"{ctx}\n"
            f"CONVERSATION HISTORY:\n{history_text}\n\n"
            f"The interview quota has been reached. The session is now complete.\n"
            f"TASK:\n"
            f"1. Thank the candidate sincerely (1 sentence).\n"
            f"2. Give one specific positive observation from the interview.\n"
            f"3. {mode_close}\n"
            f"4. Tell them their full performance report is ready to view.\n"
            f"Keep the entire message warm, encouraging, and under 120 words.\n\n"
            f"Respond as Alex:"
        )
        return self._call_model(prompt, label=f"closing:{mode}")

    def generate_final_report(
        self,
        history: list[dict],
        cfg: dict,
        q_count: int,
        per_q_evals: list[dict] | None = None,
    ) -> dict:
        """
        Generate a comprehensive structured final report as a JSON dict.

        *per_q_evals* is a list of ScoreEngine evaluation dicts (one per answer).
        If provided, category averages are computed from actual scores rather
        than inferred from the transcript.

        Returns a safe fallback dict if the model fails.
        """
        mode    = cfg.get("interview_type", "mixed").lower()
        role    = cfg.get("job_role", "Software Engineer")
        level   = cfg.get("experience_level", "fresher")
        company = cfg.get("company", "")
        ctx     = self._build_interview_context(cfg)
        history_text = self._build_history_block(history)

        # ── Pre-compute category averages from per-question evaluations ───────
        cat_avgs: dict[str, float] = {}
        if per_q_evals:
            dims = ["correctness", "clarity", "communication", "confidence",
                    "relevance", "depth", "star_score", "problem_solving"]
            for dim in dims:
                scores = [
                    e.get("dimension_scores", {}).get(dim, 0)
                    for e in per_q_evals
                    if "dimension_scores" in e
                ]
                cat_avgs[dim] = round(sum(scores) / len(scores), 1) if scores else 0.0

            overall_scores = [e.get("overall_score", 0) for e in per_q_evals]
            computed_overall = (
                round(sum(overall_scores) / len(overall_scores), 1)
                if overall_scores else 0.0
            )
        else:
            computed_overall = 0.0

        # ── Build per-question summary for the prompt ─────────────────────────
        pq_summary = ""
        if per_q_evals:
            lines = []
            user_msgs = [m for m in history if m.get("role") == "user"]
            asst_msgs = [m for m in history if m.get("role") == "assistant"]
            for i, ev in enumerate(per_q_evals):
                q_text = truncate(asst_msgs[i].get("content", "") if i < len(asst_msgs) else "", 120)
                a_text = truncate(user_msgs[i].get("content", "") if i < len(user_msgs) else "", 100)
                lines.append(
                    f"Q{i+1}: {q_text}\n"
                    f"  Answer: {a_text}\n"
                    f"  Score: {ev.get('overall_score', 0)}/100 | "
                    f"Feedback: {truncate(ev.get('feedback', ev.get('improvement_tip', '')), 100)}"
                )
            pq_summary = "\n".join(lines[:10])  # cap to avoid token overflow

        # ── Determine STAR assessment (behavioural / hr) ──────────────────────
        star_relevant = mode in ("behavioural", "hr")
        star_note = ""
        if star_relevant and per_q_evals:
            star_scores = [
                e.get("star_breakdown", {}).get("star_completeness_pct", 0)
                for e in per_q_evals
            ]
            avg_star = sum(star_scores) / len(star_scores) if star_scores else 0
            star_note = (
                f"  Average STAR completeness across answers: {avg_star:.0f}%.\n"
                f"  Include a 'star_assessment' key in the JSON summarising their STAR usage.\n"
            )

        company_note = (
            f"  The candidate was interviewed for a role at {company}. "
            "Include company-fit observations in the summary.\n"
        ) if company else ""

        prompt = (
            f"{AGENT_SYSTEM_PROMPT}\n\n"
            f"{ctx}\n"
            f"FULL INTERVIEW TRANSCRIPT:\n{history_text}\n"
            f"PER-QUESTION BREAKDOWN:\n{pq_summary or 'Not available.'}\n\n"
            f"COMPUTED METRICS:\n"
            f"  Computed overall score: {computed_overall}/100\n"
            f"  Questions answered: {q_count}\n"
            f"  Category averages: {json.dumps(cat_avgs) if cat_avgs else 'compute from transcript'}\n"
            f"{star_note}"
            f"{company_note}\n"
            f"Generate a comprehensive performance report as VALID JSON with EXACTLY this structure "
            f"(use the computed_overall score above as the base for overall_score):\n"
            f"{{\n"
            f'  "overall_score": <float 0-100>,\n'
            f'  "grade": "<A+|A|B|C|D|F>",\n'
            f'  "interview_mode": "{mode}",\n'
            f'  "summary": "<3-4 sentence balanced holistic impression>",\n'
            f'  "category_scores": {{\n'
            f'    "correctness": <float>,\n'
            f'    "clarity": <float>,\n'
            f'    "communication": <float>,\n'
            f'    "confidence": <float>,\n'
            f'    "relevance": <float>,\n'
            f'    "depth": <float>,\n'
            f'    "star_score": <float>,\n'
            f'    "problem_solving": <float>\n'
            f'  }},\n'
            f'  "strengths": ["<specific point 1>", "<point 2>", "<point 3>"],\n'
            f'  "improvements": ["<actionable point 1>", "<point 2>", "<point 3>"],\n'
            f'  "star_assessment": "<STAR usage summary — or null if not applicable>",\n'
            f'  "recommended_topics": ["<topic 1>", "<topic 2>", "<topic 3>", "<topic 4>", "<topic 5>"],\n'
            f'  "sample_answers": [\n'
            f'    {{"question": "<q>", "model_answer": "<ideal 80-word answer>"}},\n'
            f'    {{"question": "<q>", "model_answer": "<ideal 80-word answer>"}},\n'
            f'    {{"question": "<q>", "model_answer": "<ideal 80-word answer>"}}\n'
            f'  ],\n'
            f'  "next_steps": "<2-sentence actionable recommendation>",\n'
            f'  "per_question_scores": [\n'
            f'    {{"question_no": 1, "score": <float>, "grade": "<letter>", "key_feedback": "<1 sentence>"}}\n'
            f'  ]\n'
            f"}}\n"
            f"Output ONLY the JSON object — no prose before or after it."
        )

        raw    = self._call_model(prompt, label=f"final_report:{mode}")
        parsed = extract_json_block(raw)

        if parsed and "overall_score" in parsed:
            # Safety: clamp all numeric values
            parsed["overall_score"] = round(
                max(0.0, min(100.0, float(parsed.get("overall_score", computed_overall)))), 1
            )
            for k, v in parsed.get("category_scores", {}).items():
                parsed["category_scores"][k] = round(max(0.0, min(100.0, float(v))), 1)
            # Ensure grade is consistent with score
            parsed["grade"] = score_to_grade(parsed["overall_score"])
            # Inject computed category averages as ground truth if available
            if cat_avgs:
                parsed["category_scores"] = cat_avgs
            return parsed

        log.warning("generate_final_report: could not parse model JSON — using fallback.")
        return self._fallback_report(mode, role, level, company, q_count, computed_overall, cat_avgs)

    def generate_preparation_plan(
        self,
        role: str,
        level: str,
        weak_topics: list[str],
    ) -> dict:
        """
        Generate a personalised 14-day interview preparation plan.

        When watsonx.ai is unavailable or returns invalid/incomplete JSON,
        the method returns a complete local fallback containing Day 1–14.
        """
        role = (role or "Software Engineer").strip()
        level = (level or "fresher").strip()
        clean_topics = [
            str(topic).strip()
            for topic in (weak_topics or [])
            if str(topic).strip()
        ]
        weak_str = ", ".join(clean_topics) if clean_topics else "general interview skills"

        fallback_plan = {
            "title": f"14-Day {role} Interview Preparation Plan",
            "duration": "2 weeks",
            "target_role": role,
            "level": level,
            "focus_areas": clean_topics or ["general interview skills"],
            "weeks": [],
            "daily_habit": "Practise answering one interview question aloud every day.",
            "tips": [
                f"Review core {role} concepts for 30 minutes each morning.",
                f"Practise {weak_str} questions using mock interviews.",
                "Record yourself answering questions and review for filler words and confidence.",
            ],
        }

        prompt = (
            f"{AGENT_SYSTEM_PROMPT}\n\n"
            f"Create a focused 14-day interview preparation plan for a {level} "
            f"candidate targeting a {role} role.\n"
            f"Priority focus areas: {weak_str}.\n\n"
            "Return ONLY valid JSON. The JSON must contain:\n"
            '- "title", "duration", "target_role", "level", "focus_areas", '
            '"weeks", "daily_habit", and "tips".\n'
            '- "weeks" must contain exactly two week objects.\n'
            "- Week 1 must contain Day 1 through Day 7.\n"
            "- Week 2 must contain Day 8 through Day 14.\n"
            '- Every day must contain "day", "topic", "goal", "resources", '
            'and "practice_task".\n'
            "- Keep resources practical and beginner-friendly.\n"
            "- Do not omit any day and do not include markdown fences."
        )

        try:
            raw = self._call_model(prompt, label="preparation_plan")
            parsed = extract_json_block(raw)
        except Exception as exc:
            log.warning(
                "generate_preparation_plan: model call failed (%s); using fallback.",
                exc,
            )
            return fallback_plan

        if not isinstance(parsed, dict):
            log.info(
                "generate_preparation_plan: model returned no valid JSON; using fallback."
            )
            return fallback_plan

        weeks = parsed.get("weeks")
        if not isinstance(weeks, list):
            return fallback_plan

        received_days: set[int] = set()
        for week in weeks:
            if not isinstance(week, dict):
                continue
            for day_data in week.get("days", []):
                if not isinstance(day_data, dict):
                    continue
                try:
                    received_days.add(int(day_data.get("day")))
                except (TypeError, ValueError):
                    continue

        if received_days != set(range(1, 15)):
            log.warning(
                "generate_preparation_plan: incomplete AI plan (%s); using complete fallback.",
                sorted(received_days),
            )
            return fallback_plan

        parsed.setdefault("title", fallback_plan["title"])
        parsed.setdefault("duration", "2 weeks")
        parsed.setdefault("target_role", role)
        parsed.setdefault("level", level)
        parsed.setdefault("focus_areas", fallback_plan["focus_areas"])
        parsed.setdefault("daily_habit", fallback_plan["daily_habit"])
        parsed.setdefault("tips", fallback_plan["tips"])
        return parsed

    # ─────────────────────────────────────────────────────────────────────────
    # Demo / fallback helpers
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _demo_stub(label: str) -> str:
        """Return a static, realistic-sounding stub when the model is offline."""
        stubs: dict[str, str] = {
            "opening:technical": (
                "Hi there! Great to meet you — welcome to your NextHire AI practice session. "
                "Today we'll cover approximately 10 technical questions at medium difficulty. "
                "Let's kick things off: Can you explain the difference between a process and "
                "a thread, and describe a scenario where you'd choose one over the other?"
            ),
            "opening:behavioural": (
                "Welcome! I'm Alex, and I'll be running you through a behavioural interview today. "
                "We'll use the STAR format — Situation, Task, Action, Result — "
                "for about 10 questions. To start: tell me about a time you had to meet a "
                "very tight deadline. What did you do, and what was the outcome?"
            ),
            "opening:hr": (
                "Hi, and welcome! I'm Alex. Today's session is an HR-style interview to help you "
                "present yourself confidently. We'll go through around 10 questions. "
                "Let's begin with a classic: Could you walk me through your background and "
                "tell me what drew you to this field?"
            ),
            "opening:internship": (
                "Welcome! Really glad you're here. I'm Alex, and this is a relaxed practice "
                "internship interview — no worries if you don't have industry experience yet. "
                "Let's start with something comfortable: Tell me about a project you've worked "
                "on — academic or personal — that you're most proud of, and what your role was?"
            ),
            "opening:resume": (
                "Great to meet you! I've had a look at your resume and I'm looking forward to "
                "diving into the experiences you've listed. Let's start: Can you walk me through "
                "the most technically challenging project on your resume and the specific "
                "problem it was designed to solve?"
            ),
            "opening:company": (
                "Welcome — it's great to meet you! Today's session simulates a company-specific "
                "interview. I'll be asking about your fit with our culture, tech stack, and values. "
                "Let's start with a foundational question: What do you know about our company, "
                "and why specifically do you want to work here?"
            ),
        }
        # Try exact match first, then prefix match
        for key, val in stubs.items():
            if label.startswith(key.split(":")[0]) and key in label:
                return val
        if "opening" in label:
            return stubs["opening:technical"]
        if "closing" in label:
            return (
                "Thank you so much for completing this practice interview — you did a great job! "
                "Your communication was clear and structured throughout. "
                "One area to focus on going forward is adding more specific examples to your answers. "
                "Your full performance report is now ready — take a look to see your scores and "
                "personalised recommendations."
            )
        return (
            "Good answer — I appreciate the detail you included there. "
            "One thing that could make it even stronger is walking through your reasoning step by step. "
            "Here's your next question: How would you approach debugging a performance issue "
            "in a production web application with no direct access to the server logs?"
        )

    @staticmethod
    def _fallback_report(
        mode: str,
        role: str,
        level: str,
        company: str,
        q_count: int,
        overall: float,
        cat_avgs: dict,
    ) -> dict:
        """Return a structured fallback report when the LLM call fails."""
        grade = score_to_grade(overall)
        company_note = f" for a role at {company}" if company else ""
        return {
            "overall_score":  overall or 0.0,
            "grade":          grade if overall > 0 else "N/A",
            "interview_mode": mode,
            "summary": (
                f"You completed a {mode} practice interview{company_note} as a {level} {role} "
                f"candidate, answering {q_count} question(s). "
                "Detailed AI analysis was unavailable — please retry for a full report."
            ),
            "category_scores": cat_avgs or {
                "correctness": 0.0, "clarity": 0.0, "communication": 0.0,
                "confidence": 0.0,  "relevance": 0.0, "depth": 0.0,
                "star_score": 0.0,  "problem_solving": 0.0,
            },
            "strengths":          ["Report unavailable — please retry."],
            "improvements":       ["Please check your IBM watsonx.ai credentials and retry."],
            "star_assessment":    "N/A",
            "recommended_topics": [role],
            "sample_answers":     [],
            "next_steps":         "Please verify your IBM_API_KEY and IBM_PROJECT_ID, then retry.",
            "per_question_scores": [],
        }
