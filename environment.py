from typing import Any, Dict, Tuple
from pydantic import BaseModel
from .tasks import TASKS
from .grader import Grader

class Observation(BaseModel):
    step: int
    task_id: str
    difficulty: str
    email_subject: str
    email_body: str
    task_description: str
    actions_taken: list
    feedback: str
    done: bool

class Action(BaseModel):
    action_type: str
    classification: str | None = None
    priority: int | None = None
    reply_text: str | None = None

class Reward(BaseModel):
    value: float
    reason: str

class EmailTriageEnv:
    def __init__(self, task_id: str):
        if task_id not in TASKS:
            raise ValueError(f"Unknown task_id: {task_id}")
        self.task = TASKS[task_id]
        self.grader = Grader(task_id)
        self.step_count = 0
        self.actions_taken = []
        self.done = False
        self.feedback = ""
        self.rewards = []

    def reset(self) -> Observation:
        self.step_count = 0
        self.actions_taken = []
        self.done = False
        self.feedback = ""
        self.rewards = []
        return Observation(
            step=0,
            task_id=self.task["id"],
            difficulty=self.task["difficulty"],
            email_subject=self.task["email"]["subject"],
            email_body=self.task["email"]["body"],
            task_description=self.task["description"],
            actions_taken=[],
            feedback="",
            done=False
        )

    def step(self, action: Dict[str, Any]) -> Tuple[Observation, float, bool, Dict]:
        self.step_count += 1
        act = Action(**action)
        self.actions_taken.append(act.dict())

        reward_val, feedback, done = self.grader.grade(act, self.actions_taken)
        self.rewards.append(reward_val)
        self.feedback = feedback
        self.done = done

        obs = Observation(
            step=self.step_count,
            task_id=self.task["id"],
            difficulty=self.task["difficulty"],
            email_subject=self.task["email"]["subject"],
            email_body=self.task["email"]["body"],
            task_description=self.task["description"],
            actions_taken=self.actions_taken,
            feedback=feedback,
            done=done
        )
        return obs, reward_val, done, {"info": feedback}

    def state(self) -> Dict[str, Any]:
        return {
            "task_id": self.task["id"],
            "difficulty": self.task["difficulty"],
            "actions_taken": self.actions_taken,
            "rewards": self.rewards,
            "done": self.done
        }
