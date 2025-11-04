# agents.py
from transformers import pipeline
import time
import json
import os
from datetime import datetime

INSTRUCTION_TUNED = [
    "flan", "mistral", "zephyr", "t5", "falcon-instruct", "chatglm", "llama", "instruct"
]

LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

class Agent:
    def __init__(self, name, role, model_id, max_new_tokens=400, temperature=0.7):
        self.name = name
        self.role = role
        self.model_id = model_id

        # choose pipeline type based on model id hints
        task_type = "text2text-generation" if any(k in model_id.lower() for k in INSTRUCTION_TUNED) else "text-generation"

        # Create pipeline
        # device_map="auto" will try to use GPU if available; on CPU it falls back fine
        self.generator = pipeline(
            task_type,
            model=model_id,
            device_map="auto",
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            repetition_penalty=1.1,
        )

    def respond(self, task, shared_context):
        """
        Generate the agent output and log metrics.
        Returns a standard dict with timing, quality, confidence, content, success.
        """
        start = time.time()
        success = True
        response_text = ""
        confidence = 0.0

        try:
            prompt = f"""You are {self.role}.
Shared context:
{shared_context}

Question/Task:
{task}

Please answer concisely and clearly."""
            # call generator
            result = self.generator(prompt, do_sample=True)

            # unify outputs for different pipeline types
            if isinstance(result, list) and isinstance(result[0], dict):
                # many pipelines return [{"generated_text": "..."}]
                if "generated_text" in result[0]:
                    response_text = result[0]["generated_text"].strip()
                elif "text" in result[0]:
                    response_text = result[0]["text"].strip()
                else:
                    # fallback: stringify
                    response_text = str(result[0])
            else:
                response_text = str(result)

            # naive confidence heuristic (length & presence of letters)
            confidence = min(len(response_text) / 500, 1.0) if response_text else 0.0

        except Exception as e:
            response_text = f"[Error: {e}]"
            success = False

        duration = round(time.time() - start, 2)
        quality_score = round(confidence * 100, 1)

        # log JSONL line
        log_data = {
            "timestamp": datetime.now().isoformat(),
            "agent": self.name,
            "role": self.role,
            "model": self.model_id,
            "time_sec": duration,
            "success": success,
            "quality": quality_score,
            "confidence": confidence,
        }
        with open(os.path.join(LOG_DIR, f"{self.name}_log.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(log_data) + "\n")

        return {
            "agent": self.name,
            "role": self.role,
            "success": success,
            "time": duration,
            "quality": quality_score,
            "confidence": round(confidence, 2),
            "content": response_text,
        }
