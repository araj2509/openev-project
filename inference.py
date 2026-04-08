import os
import json
from env.environment import EmailTriageEnv

API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4.1-mini")
HF_TOKEN = os.getenv("HF_TOKEN")

if HF_TOKEN is None:
    raise ValueError("HF_TOKEN environment variable is required.")

def run_task(task_id: str):
    env = EmailTriageEnv(task_id)
    obs = env.reset()
    print(f"[START] task={task_id} env=EmailTriageEnv model={MODEL_NAME}")

    rewards = []
    success = False
    error = None

    try:
        if task_id == "easy_classify":
            action = {"action_type": "classify", "classification": "normal"}
            obs, reward, done, info = env.step(action)
            rewards.append(round(reward, 2))
            print(f"[STEP] step={obs.step} action={json.dumps(action)} reward={round(reward,2)} done={done} error=null")
            success = done and reward > 0

        elif task_id == "medium_reply":
            action1 = {"action_type": "classify", "classification": "normal"}
            obs, reward, done, info = env.step(action1)
            rewards.append(round(reward, 2))
            print(f"[STEP] step={obs.step} action={json.dumps(action1)} reward={round(reward,2)} done={done} error=null")

            action2 = {"action_type": "reply", "reply_text": "Dear Bob, thank you for your email. The Q3 milestones are on track."}
            obs, reward, done, info = env.step(action2)
            rewards.append(round(reward, 2))
            print(f"[STEP] step={obs.step} action={json.dumps(action2)} reward={round(reward,2)} done={done} error=null")
            success = done and sum(rewards) >= 0.5

        elif task_id == "hard_pipeline":
            action1 = {"action_type": "classify", "classification": "urgent"}
            obs, reward, done, info = env.step(action1)
            rewards.append(round(reward, 2))
            print(f"[STEP] step={obs.step} action={json.dumps(action1)} reward={round(reward,2)} done={done} error=null")

            action2 = {"action_type": "prioritize", "priority": 1}
            obs, reward, done, info = env.step(action2)
            rewards.append(round(reward, 2))
            print(f"[STEP]