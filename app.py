from fastapi import FastAPI
from env.environment import EmailTriageEnv

app = FastAPI()

env_instance = None

@app.post("/reset")
def reset(task_id: str = "easy_classify"):
    global env_instance
    env_instance = EmailTriageEnv(task_id)
    obs = env_instance.reset()
    return obs

@app.post("/step")
def step(action: dict):
    global env_instance
    obs, reward, done, info = env_instance.step(action)
    return {
        "observation": obs,
        "reward": reward,
        "done": done,
        "info": info
    }

@app.get("/state")
def state():
    return {"status": "running"}