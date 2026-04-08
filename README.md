# 📧 Email Triage & Response Environment

An **OpenEnv-compatible Reinforcement Learning environment** that simulates real-world email handling — classifying emails, prioritizing them, and generating professional replies.

---

## 🎯 Project Overview

Emails are the backbone of professional communication, yet triaging a busy inbox is cognitively demanding. This environment teaches RL agents (or LLM agents) to:

1. **Classify** incoming emails as `spam`, `urgent`, or `normal`
2. **Prioritize** emails on a 1–3 scale
3. **Compose** professional, relevant, and polite replies

The environment follows the OpenEnv interface (`reset`, `step`, `state`) and uses **Pydantic v2** for all data models.

---

## 💡 Motivation

Professional email triage is an ideal real-world RL testbed because:

- It has **clear, measurable outcomes** (correct label, relevant reply)
- It rewards **multi-step reasoning** (classify before replying)
- It has a natural **reward hierarchy** — being polite matters, but being correct matters more
- It is **low-compute** — no simulators or large assets needed

---

## 📐 Observation Space

| Field | Type | Description |
|---|---|---|
| `step` | `int` | Current step (0-indexed) |
| `task_id` | `str` | Task identifier |
| `difficulty` | `str` | `easy` / `medium` / `hard` |
| `email_subject` | `str` | Subject line of the email |
| `email_body` | `str` | Full email body |
| `task_description` | `str` | What the agent must do |
| `actions_taken` | `list` | History of actions taken |
| `feedback` | `str` | Reward reason from last step |
| `done` | `bool` | True when episode is finished |

---

## ⚡ Action Space

All actions are **JSON objects**:

```json
// Classify
{"action_type": "classify", "classification": "spam|urgent|normal"}

// Prioritize (hard task only)
{"action_type": "prioritize", "priority": 1}

// Reply
{"action_type": "reply", "reply_text": "Dear Alice, ..."}

// Skip (no-op)
{"action_type": "skip"}
```

---

## 📋 Task Descriptions

### Task 1 – Easy: Email Classification

| Property | Value |
|---|---|
| Task ID | `easy_classify` |
| Max steps | 5 |
| Success threshold | 1.0 |

**Goal:** Read one email and classify it as `spam`, `urgent`, or `normal`.

**Grading:** Exact label match → `1.0`; anything else → `0.0`

---

### Task 2 – Medium: Classify + Reply

| Property | Value |
|---|---|
| Task ID | `medium_reply` |
| Max steps | 8 |
| Success threshold | 0.5 |

**Goal:** Classify the email AND generate a professional reply.

**Grading:**

| Component | Max points |
|---|---|
| Correct classification | 0.30 |
| Reply relevance (keyword match) | 0.50 |
| Reply politeness (tone) | 0.20 |

---

### Task 3 – Hard: Full Triage Pipeline

| Property | Value |
|---|---|
| Task ID | `hard_pipeline` |
| Max steps | 10 |
| Success threshold | 0.5 |

**Goal:** Complete the full pipeline — classify → prioritize → generate reply.

**Grading:**

| Component | Max points |
|---|---|
| Correct classification | 0.25 |
| Correct priority (urgent = 1) | 0.15 |
| Reply relevance (keyword match) | 0.40 |
| Reply politeness (tone) | 0.20 |

---

## 🏆 Reward Function

Rewards are **incremental** — given at each step, not just at the end.

| Action / Outcome | Reward |
|---|---|
| Correct classification | **+0.30** |
| Correct prioritization | **+0.15** |
| Good reply (relevance) | **+0.40** (scaled) |
| Polite reply (tone) | **+0.20** (scaled) |
| Wrong classification | −0.10 |
| Repeat action type | −0.05 |
| Invalid action | −0.05 |
| Suboptimal priority | −0.05 |

---

## 🛠️ Setup

### Requirements

- Python 3.10+
- `openai>=1.30.0`
- `pydantic>=2.0.0`

### Install

```bash
pip install -r requirements.txt
```

### Run Locally

```bash
export HF_TOKEN="your_openai_api_key"
export MODEL_NAME="gpt-4.1-mini"          # optional
export API_BASE_URL="https://api.openai.com/v1"  # optional

python inference.py
```

---

## 🐳 Docker

### Build

```bash
docker build -t email-triage-env .
```

### Run

```bash
docker run --rm \
  -e HF_TOKEN="your_openai_api_key" \
  -e MODEL_NAME="gpt-4.1-mini" \
  email-triage-env
```

---

## 🤗 Hugging Face Spaces Deployment

1. Create a new **Docker** Space on Hugging Face.
2. Push this repository.
3. Add `HF_TOKEN` as a **secret** in Space settings.
4. The Space will automatically build and run `inference.py`.

---

## 📊 Example Output

```
=== Email Triage & Response Environment ===
Model      : gpt-4.1-mini
API Base   : https://api.openai.com/v1
Tasks      : ['easy_classify', 'medium_reply', 'hard_pipeline']
============================================

--- Running task: easy_classify ---
[START] task=easy_classify env=EmailTriageEnv model=gpt-4.1-mini
[STEP] step=1 action={"action_type": "classify", "classification": "urgent"} reward=0.30 done=true error=null
[END] success=true steps=1 rewards=0.30

--- Running task: medium_reply ---
[START] task=medium_reply env=EmailTriageEnv model=gpt-4.1-mini
[STEP] step=1 action={"action_type": "classify", "classification": "normal"} reward=0.30 done=false error=null
[STEP] step=2 action={"action_type": "reply", "reply_text": "Dear Bob, thank you for your email. The Q3 milestones are on track..."} reward=0.58 done=true error=null
[END] success=true steps=2 rewards=0.30,0.58

--- Running task: hard_pipeline ---
[START] task=hard_pipeline env=EmailTriageEnv model=gpt-4.1-mini
[STEP] step=1 action={"action_type": "classify", "classification": "urgent"} reward=0.25 done=false error=null
[STEP] step=2 action={"action_type": "prioritize", "priority": 1} reward=0.15 done=false error=null
[STEP] step=3 action={"action_type": "reply", "reply_text": "Dear Carol, we acknowledge receipt of your legal notice..."} reward=0.48 done=true error=null
[END] success=true steps=3 rewards=0.25,0.15,0.48

=== Summary ===
  easy_classify: SUCCESS
  medium_reply: SUCCESS
  hard_pipeline: SUCCESS

Overall success: YES
```

---

## 📏 Baseline Score Explanation

| Task | Random Baseline | Good Agent Target |
|---|---|---|
| `easy_classify` | ~0.33 (3-class random) | 1.00 |
| `medium_reply` | ~0.10 | ≥0.60 |
| `hard_pipeline` | ~0.05 | ≥0.65 |

A **random agent** that guesses labels and generates random text scores near 0.05–0.33 depending on the task. A well-prompted LLM (GPT-4.1-mini) typically achieves **0.7–1.0** across all tasks.

---

## 🗂️ Project Structure

```
openenv-project/
├── env/
│   ├── __init__.py        # Package exports
│   ├── environment.py     # EmailTriageEnv (reset/step/state + Pydantic models)
│   ├── tasks.py           # Task definitions (Easy / Medium / Hard)
│   └── grader.py          # Deterministic graders (0.0–1.0 scores)
├── inference.py           # Main runner (OpenAI client, prints [START]/[STEP]/[END])
├── openenv.yaml           # Environment manifest
├── Dockerfile             # Docker build (python:3.10-slim)
├── requirements.txt       # openai, pydantic
└── README.md              # This file
```

---

## 📄 License

MIT License – free to use, modify, and distribute.
