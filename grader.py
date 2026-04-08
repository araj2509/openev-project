class Grader:
    def __init__(self, task_id: str):
        self.task_id = task_id
        self.classification_done = False
        self.priority_done = False
        self.reply_done = False

    def grade(self, action, actions_taken):
        reward = 0.0
        feedback = ""
        done = False

        if action.action_type == "classify":
            if self.task_id == "easy_classify":
                if action.classification == "normal":
                    reward = 0.30
                    feedback = "Correct classification"
                    done = True
                else:
                    reward = -0.10
                    feedback = "Wrong classification"
                    done = True
            elif self.task_id in ["medium_reply", "hard_pipeline"]:
                if action.classification in ["spam", "urgent", "normal"]:
                    reward = 0.30
                    feedback = "Classification accepted"
                    self.classification_done = True
                else:
                    reward = -0.10
                    feedback = "Invalid classification"

        elif action.action_type == "prioritize":
            if self.task_id == "hard_pipeline":
                if action.priority == 1:
                    reward = 0.15
                    feedback = "Correct priority"
                    self.priority_done = True
                else:
                    reward = -0.05
                    feedback = "Suboptimal priority"
            else:
                reward = -0.05
                feedback = "Priority not required"

        elif action.action_type == "reply":
            text = action.reply_text.lower() if action.reply_text else ""
            relevance = 0.0
            politeness = 0.0

            if "thank" in text or "dear" in text:
                politeness = 0.20
            if "milestones" in text or "notice" in text or "meeting" in text:
                relevance = 0.40

            reward = relevance + politeness
            feedback = f"Reply graded: relevance={relevance}, politeness={politeness}"
            self.reply_done = True
            done = True

        elif action.action_type == "skip":
            reward = -0.05
            feedback = "Skipped action"

        else:
            reward = -0.05
            feedback = "Invalid action"

        if len(actions_taken) > 1 and actions_taken[-1]["action_type"] == actions_taken[-2]["action_type"]:
            reward -= 0.05
            feedback += " (repeat penalty)"

        return reward, feedback, done
