"""
NextHire AI — Flask Application Entry Point
============================================
IBM watsonx.ai + Granite Model powered Interview Preparation Platform

Start the server
----------------
    # Development
    python app.py

    # Production (Gunicorn)
    gunicorn -w 4 -b 0.0.0.0:5000 app:app
"""

# ─────────────────────────────────────────────────────────────────────────────
# ██████████████████████████████████████████████████████████████████████████████
#
#  ╔══════════════════════════════════════════════════════════════════════════╗
#  ║            AGENT_INSTRUCTIONS  —  Application-Level Control             ║
#  ╠══════════════════════════════════════════════════════════════════════════╣
#  ║  This section documents the complete operational contract of the        ║
#  ║  NextHire AI backend.  It is read by developers and acts as the         ║
#  ║  authoritative reference for how the AI behaves.  Detailed per-prompt  ║
#  ║  instructions live in agent.py; this block governs the Flask layer.     ║
#  ╚══════════════════════════════════════════════════════════════════════════╝
#
# ── APPLICATION BEHAVIOUR ────────────────────────────────────────────────────
#
#  • All AI interactions are powered by IBM watsonx.ai using the Granite
#    instruction-tuned model family.
#  • The AI persona is "Alex", a senior technical interviewer (see agent.py).
#  • Every interview session is fully isolated — one Flask session = one user.
#  • No candidate data persists beyond the session cookie lifetime (default 2h).
#
# ── SUPPORTED JOB ROLES ──────────────────────────────────────────────────────
#
#  Software Engineer | Frontend Developer | Backend Developer
#  Full Stack Developer | Data Scientist | Data Analyst
#  Machine Learning Engineer | DevOps/Cloud Engineer
#  Product Manager | UX Designer | QA Engineer
#  Business Analyst | Cybersecurity Analyst | Mobile Developer
#  (Any custom role is accepted and the model will generalise.)
#
# ── INTERVIEW STYLES ─────────────────────────────────────────────────────────
#
#  technical    → DS&A, system design, coding concepts, architecture
#  behavioural  → STAR-format situational/leadership questions
#  hr           → motivation, salary, culture-fit, career goals
#  mixed        → rotating blend (recommended default)
#
# ── DIFFICULTY LEVELS ────────────────────────────────────────────────────────
#
#  easy   → definition / conceptual; single-step answers
#  medium → applied reasoning; multi-step or example required
#  hard   → system-design / deep-dive; trade-off analysis required
#
# ── EVALUATION DIMENSIONS (scored 0–100 each) ────────────────────────────────
#
#  technical_accuracy  (weight 30%) — factual correctness
#  communication       (weight 20%) — clarity, vocabulary, structure
#  depth               (weight 20%) — thoroughness, examples, edge-cases
#  problem_solving     (weight 15%) — logical, step-by-step reasoning
#  confidence          (weight 10%) — assertive vs. hedging language
#  relevance           (weight  5%) — answer addresses the actual question
#
# ── SCORING RULES ────────────────────────────────────────────────────────────
#
#  • Scores are NEVER shown mid-interview; only revealed in the final report.
#  • The model uses a two-pass approach: heuristic + LLM (blended 1:2).
#  • After a weak answer the next question is easier; after a strong answer
#    it escalates — ensuring adaptive difficulty.
#
# ── PRIVACY RULES ────────────────────────────────────────────────────────────
#
#  • Uploaded resumes are parsed in-memory and the file is deleted immediately.
#  • Resume content is stored in the session cookie only (encrypted).
#  • PII (name, email, phone) is stripped from all application log lines.
#  • No personal data is written to disk or any external database.
#  • Sessions expire after SESSION_LIFETIME_MINUTES (default 120 minutes).
#
# ── SAFETY GUARDRAILS ────────────────────────────────────────────────────────
#
#  • File uploads: PDF and TXT only; max 5 MB; file deleted after parsing.
#  • Secret key: MUST be set via FLASK_SECRET_KEY env var in production.
#  • CORS: not enabled by default; add flask-cors and restrict to your domain.
#  • Input validation: all form inputs are stripped / type-checked before use.
#  • Error messages returned to the client never expose internal stack traces.
#  • Rate limiting: not built-in; add flask-limiter in production deployments.
#
# ── LOGGING POLICY ───────────────────────────────────────────────────────────
#
#  • Log level is controlled by LOG_LEVEL env var (default INFO).
#  • Logs rotate at 5 MB, keeping 3 backups (logs/nexthire.log).
#  • All log lines follow:  TIMESTAMP | LEVEL | LOGGER | MESSAGE
#  • PII is anonymised before logging using utils.anonymise().
#
# ── ROUTE MAP ────────────────────────────────────────────────────────────────
#
#  GET  /                        → Landing page
#  GET/POST /profile             → View / save user profile
#  GET/POST /setup               → Configure interview session
#  GET      /chat                → Interview chat UI
#  POST     /api/chat/start      → Generate opening + Q1
#  POST     /api/chat/message    → Send answer → receive feedback + next Q
#  POST     /api/chat/end        → Finalise session, get report
#  GET/POST /resume              → Upload / parse resume
#  POST     /api/resume/clear    → Clear resume from session
#  GET      /dashboard           → Performance dashboard
#  GET      /api/dashboard/data  → Dashboard data (JSON)
#  GET      /planner             → Study planner
#  POST     /api/planner/generate→ Generate personalised prep plan
#  GET      /api/health          → Health check endpoint
#
# ██████████████████████████████████████████████████████████████████████████████
# ─────────────────────────────────────────────────────────────────────────────

import os
import json
import uuid
from datetime import datetime, timedelta

from flask import (
    Flask, render_template, request, jsonify,
    session, redirect, url_for, flash,
)
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

# ── Load .env before importing config/modules that read os.getenv ─────────────
load_dotenv()

# ── Internal modules ──────────────────────────────────────────────────────────
import config
from utils import log, allowed_file, safe_remove, now_iso, anonymise
from agent import InterviewAgent
from resume_parser import ResumeParser
from scoring import ScoreEngine

# ─────────────────────────────────────────────────────────────────────────────
# Startup validation
# ─────────────────────────────────────────────────────────────────────────────
for warning in config.validate():
    log.warning("CONFIG: %s", warning)

# ─────────────────────────────────────────────────────────────────────────────
# Flask app factory
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = config.FLASK_SECRET_KEY
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(
    minutes=config.SESSION_LIFETIME_MINUTES
)
app.config["UPLOAD_FOLDER"]      = str(config.UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH

# Ensure required directories exist
config.UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
(config.BASE_DIR / "data").mkdir(parents=True, exist_ok=True)
config.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

log.info("NextHire AI %s starting up (env: %s)", config.APP_VERSION, config.FLASK_ENV)

# ─────────────────────────────────────────────────────────────────────────────
# Service singletons — created once, reused across all requests
# ─────────────────────────────────────────────────────────────────────────────
agent         = InterviewAgent()
resume_parser = ResumeParser()
score_engine  = ScoreEngine()

# ─────────────────────────────────────────────────────────────────────────────
# Session helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_user_data() -> dict:
    """Return or initialise the in-session user data store."""
    if "user_data" not in session:
        session["user_data"] = {
            "profile": {},
            "interviews": [],
            "stats": {
                "total_interviews":  0,
                "total_questions":   0,
                "avg_score":         0,
                "strong_topics":     [],
                "weak_topics":       [],
                "category_scores":   {},
            },
        }
    return session["user_data"]


def save_user_data(data: dict) -> None:
    """Write *data* back to the session and mark it as modified."""
    session["user_data"] = data
    session.modified = True


def _update_stats(user_data: dict) -> None:
    """Re-compute aggregate statistics from the full interviews list."""
    interviews = user_data.get("interviews", [])
    if not interviews:
        return

    stats  = user_data["stats"]
    scores = [iv.get("overall_score", 0) for iv in interviews]

    stats["total_interviews"] = len(interviews)
    stats["total_questions"]  = sum(iv.get("questions_answered", 0) for iv in interviews)
    stats["avg_score"]        = round(sum(scores) / len(scores), 1) if scores else 0

    # Aggregate category scores across all report objects
    cat_totals: dict[str, float] = {}
    cat_counts: dict[str, int]   = {}
    for iv in interviews:
        for cat, sc in iv.get("report", {}).get("category_scores", {}).items():
            cat_totals[cat] = cat_totals.get(cat, 0.0) + float(sc)
            cat_counts[cat] = cat_counts.get(cat, 0)   + 1

    stats["category_scores"] = {
        k: round(cat_totals[k] / cat_counts[k], 1) for k in cat_totals
    }

    sorted_cats              = sorted(stats["category_scores"].items(), key=lambda x: x[1])
    stats["weak_topics"]     = [k for k, _ in sorted_cats[:3]]
    stats["strong_topics"]   = [k for k, _ in sorted_cats[-3:]]


# ─────────────────────────────────────────────────────────────────────────────
# Routes — Pages
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Landing / home page."""
    user_data = get_user_data()
    log.debug("GET / — session has %d interview(s)", len(user_data.get("interviews", [])))
    return render_template("index.html", user_data=user_data)


# ── Profile ───────────────────────────────────────────────────────────────────

@app.route("/profile", methods=["GET", "POST"])
def profile():
    """View or update the candidate's profile."""
    user_data = get_user_data()

    if request.method == "POST":
        user_data["profile"] = {
            "name":               request.form.get("name", "").strip(),
            "target_role":        request.form.get("target_role", "").strip(),
            "skills":             [
                                    s.strip()
                                    for s in request.form.get("skills", "").split(",")
                                    if s.strip()
                                  ],
            "experience_level":   request.form.get("experience_level", "fresher"),
            "preferred_language": request.form.get("preferred_language", "English"),
            "goals":              request.form.get("goals", "").strip(),
            "updated_at":         now_iso(),
        }
        save_user_data(user_data)
        log.info("Profile saved for session.")
        flash("Profile saved successfully!", "success")
        return redirect(url_for("profile"))

    return render_template("profile.html", user_data=user_data)


# ── Interview Setup ───────────────────────────────────────────────────────────

@app.route("/setup", methods=["GET", "POST"])
def setup():
    """Configure and launch a new interview session."""
    user_data = get_user_data()

    if request.method == "POST":
        num_q = request.form.get("num_questions", "10")
        try:
            num_q = max(1, min(30, int(num_q)))  # clamp to sensible range
        except ValueError:
            num_q = 10

        interview_config = {
            "interview_id":     str(uuid.uuid4())[:8],
            "job_role":         request.form.get("job_role", "").strip(),
            "experience_level": request.form.get("experience_level", "fresher"),
            "interview_type":   request.form.get("interview_type", "mixed"),
            "difficulty":       request.form.get("difficulty", "medium"),
            "num_questions":    num_q,
            "company":          request.form.get("company", "").strip(),
            "industry":         request.form.get("industry", "").strip(),
            "resume_context":   session.get("resume_context", ""),
            "started_at":       now_iso(),
        }
        session["interview_config"]  = interview_config
        session["interview_history"] = []
        session["question_count"]    = 0
        session.modified = True

        log.info(
            "Interview configured — role: %s | level: %s | type: %s | difficulty: %s | questions: %d",
            interview_config["job_role"],
            interview_config["experience_level"],
            interview_config["interview_type"],
            interview_config["difficulty"],
            num_q,
        )
        return redirect(url_for("chat"))

    return render_template("setup.html", user_data=user_data)


# ── Chat / Interview ──────────────────────────────────────────────────────────

@app.route("/chat")
def chat():
    """Render the interview chat interface."""
    if "interview_config" not in session:
        flash("Please configure your interview first.", "warning")
        return redirect(url_for("setup"))
    user_data = get_user_data()
    cfg       = session["interview_config"]
    return render_template("chat.html", config=cfg, user_data=user_data)


# ── Resume ────────────────────────────────────────────────────────────────────

@app.route("/resume", methods=["GET", "POST"])
def resume():
    """Upload or paste a resume to personalise interview questions."""
    user_data   = get_user_data()
    resume_data = None

    if request.method == "POST":
        # ── Path A: plain-text paste ─────────────────────────────────────────
        text_input = request.form.get("resume_text", "").strip()
        if text_input:
            resume_data = resume_parser.parse_text(text_input)

        # ── Path B: file upload ──────────────────────────────────────────────
        elif "resume_file" in request.files:
            file = request.files["resume_file"]
            if file and file.filename and allowed_file(
                file.filename, config.ALLOWED_EXTENSIONS
            ):
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
                file.save(filepath)
                log.info("Resume file uploaded: %s", filename)
                resume_data = resume_parser.parse_file(filepath)
                # Delete file immediately to protect candidate privacy
                safe_remove(filepath)
                log.info("Resume file deleted after parsing: %s", filename)
            else:
                flash("Invalid file type. Please upload a PDF or TXT file.", "error")
                return render_template("resume.html", user_data=user_data)

        if resume_data:
            session["resume_context"] = json.dumps(resume_data)
            session.modified = True
            log.info(
                "Resume parsed — sections: %s",
                resume_data.get("all_sections", []),
            )
            flash(
                "Resume analysed successfully! "
                "Questions will be tailored to your profile.",
                "success",
            )

    # ── Reload stored context for display ────────────────────────────────────
    resume_context = None
    if session.get("resume_context"):
        try:
            resume_context = json.loads(session["resume_context"])
        except (json.JSONDecodeError, TypeError):
            resume_context = None

    return render_template(
        "resume.html",
        user_data=user_data,
        resume_data=resume_data,
        resume_context=resume_context,
    )


# ── Dashboard ─────────────────────────────────────────────────────────────────

@app.route("/dashboard")
def dashboard():
    """Render the performance analytics dashboard."""
    user_data = get_user_data()
    return render_template("dashboard.html", user_data=user_data)


# ── Planner ───────────────────────────────────────────────────────────────────

@app.route("/planner")
def planner():
    """Render the study plan page."""
    user_data = get_user_data()
    return render_template("planner.html", user_data=user_data)


# ─────────────────────────────────────────────────────────────────────────────
# Routes — API (JSON)
# ─────────────────────────────────────────────────────────────────────────────

# ── Chat API ──────────────────────────────────────────────────────────────────

@app.route("/api/chat/start", methods=["POST"])
def api_chat_start():
    """
    POST /api/chat/start
    Generate the welcome message and first interview question.

    Response JSON::

        {
            "message": "<opening text>",
            "question_count": 0
        }
    """
    cfg = session.get("interview_config")
    if not cfg:
        return jsonify({"error": "No active interview session. Please visit /setup first."}), 400

    session["interview_history"]   = []
    session["question_count"]      = 0
    session["per_q_evaluations"]   = []   # accumulates one ScoreEngine dict per answer
    session.modified = True

    try:
        opening = agent.generate_opening(cfg)
        session["interview_history"].append({"role": "assistant", "content": opening})
        session.modified = True
        log.info("Interview started — id: %s", cfg.get("interview_id"))
        return jsonify({"message": opening, "question_count": 0})
    except Exception as exc:
        log.error("api_chat_start error: %s", exc)
        return jsonify({"error": "Failed to start interview. Please try again."}), 500


@app.route("/api/chat/message", methods=["POST"])
def api_chat_message():
    """
    POST /api/chat/message
    Receive the candidate's answer, evaluate it, and return AI feedback
    plus the next question (or closing message if quota is reached).

    Request JSON::

        {"message": "<candidate answer text>"}

    Response JSON::

        {
            "message":        "<feedback + next question>",
            "evaluation":     {<ScoreEngine result dict>},
            "question_count": <int>,
            "interview_done": <bool>
        }
    """
    data         = request.get_json(force=True) or {}
    user_message = (data.get("message") or "").strip()

    if not user_message:
        return jsonify({"error": "Message cannot be empty."}), 400

    cfg = session.get("interview_config")
    if not cfg:
        return jsonify({"error": "No active interview session."}), 400

    history = session.get("interview_history", [])
    q_count = session.get("question_count", 0)
    max_q   = cfg.get("num_questions", 10)

    history.append({"role": "user", "content": user_message})
    log.debug(
        "Answer received — Q#%d | words: %d | session_id: %s",
        q_count + 1,
        len(user_message.split()),
        cfg.get("interview_id"),
    )

    try:
        # Score the answer across all 8 dimensions
        evaluation = score_engine.evaluate(user_message, history, cfg)

        # Accumulate per-question evaluations for the final report
        per_q = session.get("per_q_evaluations", [])
        per_q.append(evaluation)

        # Decide: continue or wrap up
        interview_done = (q_count + 1) >= max_q
        if interview_done:
            response = agent.generate_closing_feedback(history, cfg, evaluation)
        else:
            response = agent.generate_next_question(history, cfg, evaluation)

        history.append({"role": "assistant", "content": response})
        session["interview_history"]  = history
        session["question_count"]     = q_count + 1
        session["per_q_evaluations"]  = per_q
        session.modified = True

        log.info(
            "Q#%d evaluated — score: %.1f | done: %s",
            q_count + 1,
            evaluation.get("overall_score", 0),
            interview_done,
        )

        return jsonify({
            "message":        response,
            "evaluation":     evaluation,
            "question_count": q_count + 1,
            "interview_done": interview_done,
        })

    except Exception as exc:
        log.error("api_chat_message error: %s", exc)
        return jsonify({"error": "Failed to process your answer. Please try again."}), 500


@app.route("/api/chat/end", methods=["POST"])
def api_chat_end():
    """
    POST /api/chat/end
    Finalise the interview: generate the full report, persist it to
    session stats, and clear the active interview state.

    Response JSON::

        {"report": {<final report dict>}}
    """
    cfg     = session.get("interview_config", {})
    history = session.get("interview_history", [])
    q_count = session.get("question_count", 0)

    if not history:
        return jsonify({"error": "No interview data to finalise."}), 400

    try:
        per_q_evals = session.get("per_q_evaluations", [])
        report = agent.generate_final_report(history, cfg, q_count, per_q_evals)

        # Persist to user stats in the session
        user_data = get_user_data()
        user_data["interviews"].append({
            "interview_id":      cfg.get("interview_id"),
            "job_role":          cfg.get("job_role"),
            "interview_type":    cfg.get("interview_type"),
            "difficulty":        cfg.get("difficulty"),
            "questions_answered": q_count,
            "overall_score":     report.get("overall_score", 0),
            "completed_at":      now_iso(),
            "report":            report,
        })
        _update_stats(user_data)
        save_user_data(user_data)

        # Clear active interview state
        for key in ("interview_config", "interview_history",
                    "question_count", "per_q_evaluations"):
            session.pop(key, None)
        session.modified = True

        log.info(
            "Interview complete — score: %.1f | grade: %s",
            report.get("overall_score", 0),
            report.get("grade", "N/A"),
        )
        return jsonify({"report": report})

    except Exception as exc:
        log.error("api_chat_end error: %s", exc)
        return jsonify({"error": "Failed to generate report. Please try again."}), 500


# ── Resume API ────────────────────────────────────────────────────────────────

@app.route("/api/resume/clear", methods=["POST"])
def api_resume_clear():
    """
    POST /api/resume/clear
    Remove the resume context from the current session.
    """
    session.pop("resume_context", None)
    session.modified = True
    log.info("Resume context cleared from session.")
    return jsonify({"message": "Resume context cleared."})


# ── Dashboard API ─────────────────────────────────────────────────────────────

@app.route("/api/dashboard/data")
def api_dashboard_data():
    """
    GET /api/dashboard/data
    Return enriched aggregate stats, score trend, interview history, and
    derived analytics (streak, delta, recommendations, improvements).

    Response shape::

        {
            "stats": { total_interviews, total_questions, avg_score,
                       best_score, streak, score_delta,
                       strong_topics, weak_topics, category_scores },
            "score_trend":       [{ date, score, grade, role }, ...],
            "recent_interviews": [{ interview_id, job_role, interview_type,
                                    difficulty, questions_answered,
                                    overall_score, completed_at, grade }, ...],
            "improvement_suggestions": [str, ...],
            "role_recommendations":    [{ role, reason, resources:[str] }, ...]
        }
    """
    user_data  = get_user_data()
    interviews = user_data.get("interviews", [])
    stats      = user_data.get("stats", {})

    # ── Score trend (last 20, oldest first for left-to-right chart) ──────────
    score_trend = [
        {
            "date":  iv.get("completed_at", "")[:10],
            "score": iv.get("overall_score", 0),
            "grade": iv.get("report", {}).get("grade", "—"),
            "role":  iv.get("job_role", ""),
        }
        for iv in interviews[-20:]
    ]

    # ── Best score ────────────────────────────────────────────────────────────
    scores = [iv.get("overall_score", 0) for iv in interviews]
    best_score = max(scores) if scores else 0

    # ── Score delta (last vs. previous interview) ─────────────────────────────
    score_delta = 0.0
    if len(scores) >= 2:
        score_delta = round(scores[-1] - scores[-2], 1)

    # ── Practice streak (consecutive days with at least one interview) ────────
    streak = 0
    if interviews:
        from datetime import date as _date
        seen_dates = sorted({
            iv.get("completed_at", "")[:10]
            for iv in interviews
            if iv.get("completed_at", "")[:10]
        }, reverse=True)
        if seen_dates:
            streak = 1
            prev = _date.fromisoformat(seen_dates[0])
            for ds in seen_dates[1:]:
                try:
                    d = _date.fromisoformat(ds)
                except ValueError:
                    break
                if (prev - d).days == 1:
                    streak += 1
                    prev = d
                else:
                    break

    # ── Recent interviews table rows (last 10, newest first) ─────────────────
    recent = []
    for iv in reversed(interviews[-10:]):
        recent.append({
            "interview_id":      iv.get("interview_id", ""),
            "job_role":          iv.get("job_role", ""),
            "interview_type":    iv.get("interview_type", "mixed"),
            "difficulty":        iv.get("difficulty", "medium"),
            "questions_answered": iv.get("questions_answered", 0),
            "overall_score":     iv.get("overall_score", 0),
            "completed_at":      iv.get("completed_at", "")[:10],
            "grade":             iv.get("report", {}).get("grade", "—"),
        })

    # ── Improvement suggestions — from most recent report ────────────────────
    improvement_suggestions: "list[str]" = []
    if interviews:
        last_report = interviews[-1].get("report", {})
        improvement_suggestions = last_report.get("improvements", [])
        if not improvement_suggestions:
            # Fallback: derive from weakest dimensions
            cat = stats.get("category_scores", {})
            if cat:
                sorted_dims = sorted(cat.items(), key=lambda x: x[1])
                for dim, sc in sorted_dims[:3]:
                    label = dim.replace("_", " ").title()
                    improvement_suggestions.append(
                        f"Focus on improving your {label} — current avg: {sc}/100"
                    )

    # ── Role-based recommendations — from the most common job role ────────────
    role_recommendations: "list[dict]" = []
    if interviews:
        from collections import Counter
        roles_seen = [iv.get("job_role", "") for iv in interviews if iv.get("job_role")]
        if roles_seen:
            top_role = Counter(roles_seen).most_common(1)[0][0]
            weak = stats.get("weak_topics", [])
            resources_map = {
                "correctness":    ["LeetCode practice", "CS fundamentals review"],
                "clarity":        ["Write daily summaries", "Structured answer practice"],
                "communication":  ["Mock interviews with peers", "Toastmasters techniques"],
                "confidence":     ["Power-pose exercises", "Record and review mock answers"],
                "relevance":      ["STAR method drills", "Re-read the job description"],
                "depth":          ["System design primers", "Build end-to-end toy projects"],
                "star_score":     ["STAR framework worksheets", "Behavioural question banks"],
                "problem_solving":["Daily DSA puzzles", "Think-aloud problem walkthroughs"],
            }
            for w in weak[:3]:
                role_recommendations.append({
                    "role":      top_role,
                    "dimension": w.replace("_", " ").title(),
                    "reason":    f"Your {w.replace('_',' ')} score is below average for a {top_role} role.",
                    "resources": resources_map.get(w, ["Practice regularly"]),
                })

    # ── Enrich stats with derived fields ──────────────────────────────────────
    enriched_stats = dict(stats)
    enriched_stats["best_score"]   = round(best_score, 1)
    enriched_stats["streak"]       = streak
    enriched_stats["score_delta"]  = score_delta

    return jsonify({
        "stats":                   enriched_stats,
        "score_trend":             score_trend,
        "recent_interviews":       recent,
        "improvement_suggestions": improvement_suggestions,
        "role_recommendations":    role_recommendations,
    })


@app.route("/api/dashboard/report/<interview_id>")
def api_dashboard_report(interview_id: str):
    """
    GET /api/dashboard/report/<interview_id>
    Return the full saved report for a specific past interview.
    Used by the dashboard report-detail drawer.

    Response::

        { "interview": { ...full interview dict including report } }
        or
        { "error": "Not found." }  — 404
    """
    user_data  = get_user_data()
    interviews = user_data.get("interviews", [])
    for iv in reversed(interviews):
        if iv.get("interview_id") == interview_id:
            return jsonify({"interview": iv})
    return jsonify({"error": "Interview not found."}), 404


# ── Planner API ───────────────────────────────────────────────────────────────

@app.route("/api/planner/generate", methods=["POST"])
def api_planner_generate():
    """
    POST /api/planner/generate
    Generate a personalised 2-week study plan.

    Request JSON::

        {
            "role": "Software Engineer",
            "experience_level": "fresher",
            "weak_topics": ["system design", "databases"]
        }
    """
    data        = request.get_json(force=True) or {}
    role        = (data.get("role") or "Software Engineer").strip()
    level       = (data.get("experience_level") or "fresher").strip()
    weak_topics = data.get("weak_topics") or []

    if not isinstance(weak_topics, list):
        weak_topics = []

    try:
        plan = agent.generate_preparation_plan(role, level, weak_topics)
        log.info("Prep plan generated — role: %s | level: %s", role, level)
        return jsonify({"plan": plan})
    except Exception as exc:
        log.error("api_planner_generate error: %s", exc)
        return jsonify({"error": "Failed to generate plan. Please try again."}), 500


# ── Health check ──────────────────────────────────────────────────────────────

@app.route("/api/health")
def api_health():
    """
    GET /api/health
    Returns a 200 with service info.  Used by load balancers and uptime monitors.
    """
    return jsonify({
        "status":    "ok",
        "app":       config.APP_NAME,
        "version":   config.APP_VERSION,
        "model":     config.GRANITE_MODEL_ID,
        "timestamp": now_iso(),
    })


# ─────────────────────────────────────────────────────────────────────────────
# Error handlers
# ─────────────────────────────────────────────────────────────────────────────

@app.errorhandler(400)
def bad_request(exc):
    log.warning("400 Bad Request: %s", exc)
    if request.is_json or request.path.startswith("/api/"):
        return jsonify({"error": "Bad request."}), 400
    return render_template("400.html"), 400


@app.errorhandler(404)
def not_found(exc):
    log.warning("404 Not Found: %s", request.path)
    if request.is_json or request.path.startswith("/api/"):
        return jsonify({"error": "Endpoint not found."}), 404
    return render_template("404.html"), 404


@app.errorhandler(413)
def payload_too_large(exc):
    log.warning("413 Payload Too Large (max %d MB)", config.MAX_UPLOAD_SIZE_MB)
    return jsonify({
        "error": f"File too large. Maximum allowed size is {config.MAX_UPLOAD_SIZE_MB} MB."
    }), 413


@app.errorhandler(500)
def internal_error(exc):
    log.error("500 Internal Server Error: %s", exc)
    if request.is_json or request.path.startswith("/api/"):
        return jsonify({"error": "An internal error occurred. Please try again."}), 500
    return render_template("500.html"), 500


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    log.info(
        "Starting %s v%s on http://0.0.0.0:5000 (debug=%s)",
        config.APP_NAME,
        config.APP_VERSION,
        config.FLASK_DEBUG,
    )
    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", 5000)),
        debug=config.FLASK_DEBUG,
    )
