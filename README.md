# NextHire AI 🎯

> **AI-powered interview preparation platform** built with **Python Flask** and **IBM watsonx.ai Granite models**.  
> Practice real interviews, get scored across 8 dimensions, and receive actionable feedback — all in your browser.

---

## Table of Contents

1. [Features](#features)
2. [Architecture](#architecture)
3. [Quick Start (Local)](#quick-start-local)
4. [Environment Variables](#environment-variables)
5. [IBM watsonx.ai Setup](#ibm-watsonxai-setup)
6. [Running the Application](#running-the-application)
7. [API Reference](#api-reference)
8. [Project Structure](#project-structure)
9. [Deploy to IBM Cloud](#deploy-to-ibm-cloud)
10. [Production Checklist](#production-checklist)
11. [Troubleshooting](#troubleshooting)

---

## Features

| Feature | Description |
|---|---|
| **6 Interview Modes** | Technical · Behavioural · HR · Internship · Resume-based · Company-specific |
| **Adaptive Difficulty** | Score ≥75 → escalates; score <50 → bridging question |
| **8-Dimension Scoring** | Correctness · Clarity · Communication · Confidence · Relevance · Depth · STAR · Problem-solving |
| **Real-time Feedback** | Instant constructive feedback + model improved answer per question |
| **Resume Parsing** | Upload PDF/TXT → extract skills, education, experience → personalised questions |
| **Performance Dashboard** | Score trend chart · Radar chart · Dimension bars · Strong/weak topics |
| **Interview Reports** | Full structured report with STAR assessment, per-question breakdown, next steps |
| **Export to PDF** | Client-side jsPDF export — dashboard summary or individual report |
| **Study Planner** | AI-generated 2-week personalised preparation plan |
| **Demo Mode** | Runs fully without IBM credentials using static stub responses |
| **Privacy-first** | Session-only storage · Resume deleted after parsing · No database |

---

## Architecture

```
Browser  ←→  Flask (app.py)  ←→  InterviewAgent (agent.py)  ←→  IBM watsonx.ai
                     ↓                       ↓
               ScoreEngine (scoring.py)  ibm_compat.py (REST shim)
                     ↓
              ResumeParser (resume_parser.py)
```

**Key design decisions:**
- **No database** — all state lives in Flask session cookies (encrypted, 2-hour lifetime)
- **ibm_compat.py** — a pure-`requests` HTTP shim that calls the watsonx.ai REST API directly, compatible with Python 3.9 without any IBM SDK binary dependencies
- **Demo mode** — when `IBM_API_KEY` / `IBM_PROJECT_ID` are absent, every AI call returns a realistic static stub so the app starts and runs without credentials

---

## Quick Start (Local)

### Prerequisites

- Python **3.9+** (tested on 3.9.7)
- pip
- An IBM Cloud account with watsonx.ai access *(optional — demo mode works without)*

### 1. Clone / download the project

```bash
git clone <your-repo-url>
cd NextHire_AI
```

### 2. Create and activate a virtual environment *(recommended)*

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
# Copy the example file
cp .env.example .env

# Edit .env — fill in your IBM credentials (or leave blank for demo mode)
notepad .env          # Windows
nano .env             # macOS / Linux
```

**Minimum required for demo mode** (no IBM credentials needed):

```env
FLASK_SECRET_KEY=any-random-string-here
```

**For full AI mode**, set `IBM_API_KEY` and `IBM_PROJECT_ID` — see [IBM watsonx.ai Setup](#ibm-watsonxai-setup).

### 5. Run the application

```bash
python app.py
```

Open your browser at **http://127.0.0.1:5000**

---

## Environment Variables

All variables are read from `.env` (loaded by `python-dotenv` at startup).

| Variable | Default | Required | Description |
|---|---|---|---|
| `IBM_API_KEY` | *(empty)* | For AI mode | IBM Cloud IAM API key |
| `IBM_PROJECT_ID` | *(empty)* | For AI mode | watsonx.ai project ID |
| `IBM_WATSONX_URL` | `https://us-south.ml.cloud.ibm.com` | No | Regional endpoint |
| `GRANITE_MODEL_ID` | `ibm/granite-3-3-8b-instruct` | No | Granite model to use |
| `GRANITE_MAX_NEW_TOKENS` | `1024` | No | Max tokens per generation |
| `GRANITE_TEMPERATURE` | `0.7` | No | Sampling temperature |
| `FLASK_SECRET_KEY` | *(random)* | **Yes (prod)** | Session signing key |
| `FLASK_ENV` | `development` | No | `development` or `production` |
| `FLASK_DEBUG` | `True` | No | Enable debug mode |
| `MAX_UPLOAD_SIZE_MB` | `5` | No | Max resume file size |
| `SESSION_LIFETIME_MINUTES` | `120` | No | Session expiry |
| `LOG_LEVEL` | `INFO` | No | `DEBUG`, `INFO`, `WARNING`, `ERROR` |

---

## IBM watsonx.ai Setup

### Step 1 — Create an IBM Cloud account

1. Go to [https://cloud.ibm.com](https://cloud.ibm.com) and sign up (free tier available)
2. Verify your email

### Step 2 — Create an API key

1. Go to **Manage → Access (IAM) → API keys**  
   Direct link: [https://cloud.ibm.com/iam/apikeys](https://cloud.ibm.com/iam/apikeys)
2. Click **Create an IBM Cloud API key**
3. Give it a name (e.g. `nexthire-ai-key`)
4. Copy the key — it is shown **only once**
5. Paste it as `IBM_API_KEY` in your `.env` file

### Step 3 — Create a watsonx.ai project

1. Go to [https://dataplatform.cloud.ibm.com/wx/home](https://dataplatform.cloud.ibm.com/wx/home)
2. Click **New project → Create an empty project**
3. Enter a name (e.g. `NextHire AI`)
4. Associate a **Watson Machine Learning** service instance  
   *(Create one for free under Lite plan if you don't have one)*
5. Click **Create**
6. Open your project → **Manage tab** → copy the **Project ID** (a UUID like `xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`)
7. Paste it as `IBM_PROJECT_ID` in your `.env` file

### Step 4 — Verify the endpoint region

The default endpoint `https://us-south.ml.cloud.ibm.com` works for most accounts.  
If your project is in a different region, update `IBM_WATSONX_URL`:

| Region | Endpoint |
|---|---|
| US South (Dallas) | `https://us-south.ml.cloud.ibm.com` |
| EU Frankfurt | `https://eu-de.ml.cloud.ibm.com` |
| EU London | `https://eu-gb.ml.cloud.ibm.com` |
| Tokyo | `https://jp-tok.ml.cloud.ibm.com` |
| Sydney | `https://au-syd.ml.cloud.ibm.com` |

### Step 5 — Verify the Granite model ID

The default `ibm/granite-3-3-8b-instruct` is available on all IBM Cloud regions.  
To use a different Granite model, update `GRANITE_MODEL_ID` in `.env`.

Available models (as of 2025):
- `ibm/granite-3-3-8b-instruct` *(recommended)*
- `ibm/granite-13b-instruct-v2`
- `ibm/granite-3-8b-instruct`

---

## Running the Application

### Development

```bash
python app.py
```

Server starts at `http://127.0.0.1:5000` with hot-reload enabled.

### Production (Gunicorn)

```bash
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

**Flags:**
- `-w 4` — 4 worker processes (use `2 × CPU + 1`)
- `-b 0.0.0.0:5000` — bind to all interfaces on port 5000
- `app:app` — `<module>:<flask_app_variable>`

### Behind nginx (recommended for production)

```nginx
server {
    listen 80;
    server_name yourdomain.com;

    location / {
        proxy_pass         http://127.0.0.1:5000;
        proxy_set_header   Host $host;
        proxy_set_header   X-Real-IP $remote_addr;
        proxy_set_header   X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_read_timeout 120s;
    }

    location /static/ {
        alias /path/to/NextHire_AI/static/;
        expires 30d;
    }
}
```

---

## API Reference

All JSON API endpoints are prefixed with `/api/`.

### Health check

```
GET /api/health
```
Returns `{ "status": "ok", "app": "NextHire AI", "version": "1.0.0", "model": "...", "timestamp": "..." }`

### Chat endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/chat/start` | Start interview, get opening message + Q1 |
| `POST` | `/api/chat/message` | Send an answer, receive feedback + next Q |
| `POST` | `/api/chat/end` | Finish interview, get full report |

**`POST /api/chat/start`** — no body required; uses active session config  
Response: `{ "message": "...", "question_count": 0 }`

**`POST /api/chat/message`**  
Request: `{ "message": "<candidate answer>" }`  
Response: `{ "message": "...", "evaluation": { overall_score, grade, dimension_scores, star_breakdown, feedback, improved_answer }, "question_count": N, "interview_done": false }`

**`POST /api/chat/end`**  
Response: `{ "report": { overall_score, grade, interview_mode, summary, category_scores, strengths, improvements, star_assessment, recommended_topics, sample_answers, next_steps, per_question_scores } }`

### Dashboard endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/dashboard/data` | Aggregate stats, score trend, history, recommendations |
| `GET` | `/api/dashboard/report/<id>` | Full report for a specific past interview |

### Planner

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/planner/generate` | Generate personalised 2-week study plan |

Request: `{ "role": "Software Engineer", "experience_level": "fresher", "weak_topics": ["clarity"] }`

### Resume

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/resume/clear` | Remove resume context from session |

---

## Project Structure

```
NextHire AI/
│
├── app.py                  # Flask app — routes, session helpers, error handlers
├── agent.py                # InterviewAgent — Granite prompts, all 6 modes
├── scoring.py              # ScoreEngine — 8-dim scoring, STAR, feedback
├── resume_parser.py        # ResumeParser — PDF/TXT → structured dict
├── ibm_compat.py           # IBM watsonx.ai REST shim (Python 3.9 compatible)
├── config.py               # Typed env-var constants + startup validation
├── utils.py                # Logger, helpers (anonymise, score_to_grade, etc.)
│
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── .env                    # Your local config (DO NOT commit)
│
├── templates/
│   ├── base.html           # Sidebar, topbar, dark mode, CDN scripts
│   ├── index.html          # Landing / hero page
│   ├── setup.html          # Interview configuration form
│   ├── chat.html           # Live interview chat UI
│   ├── dashboard.html      # Performance dashboard
│   ├── profile.html        # User profile form
│   ├── resume.html         # Resume upload and parsed display
│   ├── planner.html        # AI study planner
│   ├── 400.html            # Bad request error page
│   ├── 404.html            # Not found error page
│   └── 500.html            # Server error page
│
├── static/
│   ├── css/styles.css      # Glassmorphism stylesheet (dark-first, Bootstrap 5)
│   ├── js/main.js          # NH namespace — theme, sidebar, toasts, helpers
│   ├── js/chat.js          # Full chat lifecycle engine
│   └── js/dashboard.js     # Chart.js charts + PDF export
│
├── uploads/                # Temp upload dir (files deleted after parsing)
├── data/                   # Reserved (not used in session-only mode)
└── logs/                   # Rotating log files (logs/nexthire.log)
```

---

## Deploy to IBM Cloud

### Option A — IBM Cloud Code Engine (Recommended)

IBM Code Engine is a fully managed serverless platform — no Kubernetes knowledge required.

#### 1. Prepare your project

```bash
# Ensure you have a .env with real IBM credentials
# Make sure requirements.txt is complete
pip install -r requirements.txt
```

#### 2. Create a Procfile (for Code Engine)

```bash
echo "web: gunicorn -w 2 -b 0.0.0.0:\$PORT app:app" > Procfile
```

#### 3. Install IBM Cloud CLI

```bash
# Windows (PowerShell)
iex (New-Object Net.WebClient).DownloadString('https://clis.cloud.ibm.com/install/powershell')

# macOS / Linux
curl -fsSL https://clis.cloud.ibm.com/install/linux | sh
```

#### 4. Log in and target Code Engine

```bash
ibmcloud login --apikey <YOUR_IBM_API_KEY>
ibmcloud target -r us-south -g Default
ibmcloud plugin install code-engine
ibmcloud ce project create --name nexthire-ai
ibmcloud ce project select --name nexthire-ai
```

#### 5. Deploy as a Code Engine app

```bash
# Build from local source
ibmcloud ce app create \
  --name nexthire-ai \
  --src . \
  --str dockerfile \
  --env IBM_API_KEY=<your-key> \
  --env IBM_PROJECT_ID=<your-project-id> \
  --env IBM_WATSONX_URL=https://us-south.ml.cloud.ibm.com \
  --env FLASK_SECRET_KEY=<your-32-char-secret> \
  --env FLASK_ENV=production \
  --env FLASK_DEBUG=False \
  --min-scale 1 \
  --max-scale 5 \
  --port 5000
```

#### 6. Get the public URL

```bash
ibmcloud ce app get --name nexthire-ai --output url
```

---

### Option B — IBM Cloud Foundry

#### 1. Create manifest.yml

```yaml
applications:
  - name: nexthire-ai
    memory: 512M
    instances: 1
    buildpacks:
      - python_buildpack
    command: gunicorn -w 2 -b 0.0.0.0:$PORT app:app
    env:
      IBM_API_KEY: "<your-api-key>"
      IBM_PROJECT_ID: "<your-project-id>"
      IBM_WATSONX_URL: "https://us-south.ml.cloud.ibm.com"
      FLASK_SECRET_KEY: "<your-secret>"
      FLASK_ENV: "production"
      FLASK_DEBUG: "False"
```

#### 2. Deploy

```bash
ibmcloud cf push
```

---

### Option C — Docker + IBM Kubernetes Service (IKS)

#### Dockerfile

```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Create required directories
RUN mkdir -p uploads logs data

EXPOSE 5000

CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:5000", "--timeout", "120", "app:app"]
```

#### Build and push to IBM Container Registry

```bash
ibmcloud plugin install container-registry
ibmcloud cr login
ibmcloud cr namespace-add nexthire

docker build -t us.icr.io/nexthire/nexthire-ai:latest .
docker push us.icr.io/nexthire/nexthire-ai:latest
```

#### Kubernetes deployment

```yaml
# k8s/deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: nexthire-ai
spec:
  replicas: 2
  selector:
    matchLabels:
      app: nexthire-ai
  template:
    metadata:
      labels:
        app: nexthire-ai
    spec:
      containers:
        - name: nexthire-ai
          image: us.icr.io/nexthire/nexthire-ai:latest
          ports:
            - containerPort: 5000
          env:
            - name: IBM_API_KEY
              valueFrom:
                secretKeyRef:
                  name: nexthire-secrets
                  key: ibm-api-key
            - name: IBM_PROJECT_ID
              valueFrom:
                secretKeyRef:
                  name: nexthire-secrets
                  key: ibm-project-id
            - name: FLASK_SECRET_KEY
              valueFrom:
                secretKeyRef:
                  name: nexthire-secrets
                  key: flask-secret-key
          resources:
            requests:
              memory: "256Mi"
              cpu: "250m"
            limits:
              memory: "512Mi"
              cpu: "500m"
```

```bash
kubectl apply -f k8s/deployment.yaml
```

---

## Production Checklist

- [ ] Set `FLASK_SECRET_KEY` to a strong random value: `python -c "import secrets; print(secrets.token_hex(32))"`
- [ ] Set `FLASK_ENV=production` and `FLASK_DEBUG=False`
- [ ] Set `IBM_API_KEY` and `IBM_PROJECT_ID` (real credentials)
- [ ] Use **Gunicorn** instead of Flask dev server
- [ ] Put a **reverse proxy** (nginx) in front of Gunicorn
- [ ] Enable **HTTPS** — obtain a certificate (Let's Encrypt or IBM Cloud's built-in TLS)
- [ ] Add **rate limiting** — install `flask-limiter` to prevent abuse
- [ ] Add **CORS** restriction — install `flask-cors` and restrict to your domain
- [ ] Mount a **persistent volume** for `logs/` if you need log retention
- [ ] Configure **log rotation** (`LOG_LEVEL=WARNING` in production)
- [ ] Set **session lifetime** appropriately (`SESSION_LIFETIME_MINUTES=60` for prod)
- [ ] Never commit `.env` to version control (it is in `.gitignore`)

---

## Troubleshooting

### `python app.py` — "No module named 'dotenv'"

```bash
pip install python-dotenv
```

### `python app.py` — "No module named 'flask'"

```bash
pip install flask
```

### App starts but AI responses say "demo mode"

Your `IBM_API_KEY` or `IBM_PROJECT_ID` is not set or is blank in `.env`.  
Check: `python -c "import os; from dotenv import load_dotenv; load_dotenv(); print(bool(os.getenv('IBM_API_KEY')))"` → should print `True`.

### AI returns an error: "IAM token fetch failed (400)"

Your `IBM_API_KEY` is invalid or expired. Generate a new one at [https://cloud.ibm.com/iam/apikeys](https://cloud.ibm.com/iam/apikeys).

### AI returns: "generation failed (404)"

Your `IBM_PROJECT_ID` is incorrect, or the model `GRANITE_MODEL_ID` is not available in your region.  
Verify the model exists in your watsonx.ai project's **Foundation models** catalog.

### PDF upload fails — "No text could be extracted"

The PDF is scanned/image-based. Convert it to a text-searchable PDF first, or paste the text directly in the "Paste text" tab on the Resume page.

### Templates throw `UndefinedError`

All templates access `user_data` via Jinja2 attribute access (e.g., `user_data.stats.avg_score`).  
If you see an `UndefinedError`, ensure you are calling `get_user_data()` before `render_template` in your route.

### `gunicorn` not found on Windows

Gunicorn does not run natively on Windows. Use the Flask dev server (`python app.py`) for local development, or run inside WSL / Docker for production testing.

---

## License

MIT — see `LICENSE` file.

---

*Made with ❤️ using IBM watsonx.ai · Granite Models*
