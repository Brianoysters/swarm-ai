# swarm.py
from agents import Agent
import concurrent.futures
import time
import sqlite3
from datetime import datetime
import os

DB_PATH = "memory.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS sessions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        task TEXT,
        model_id TEXT,
        mode TEXT,
        final_context TEXT
    )
    """)
    conn.commit()
    conn.close()

init_db()

class Swarm:
    def __init__(self, model_id, max_new_tokens=400, temperature=0.7):
        self.model_id = model_id
        self.context = "Initial context: Swarm initialized."
        # define agents
        self.agents = [
            Agent("research_agent", "Researcher — gathers data and insights.", model_id, max_new_tokens, temperature),
            Agent("creative_agent", "Creative Strategist — generates new ideas.", model_id, max_new_tokens, temperature),
            Agent("critical_agent", "Critical Analyst — evaluates logic and consistency.", model_id, max_new_tokens, temperature),
            Agent("summarizer_agent", "Summarizer — distills everything into concise output.", model_id, max_new_tokens, temperature),
        ]
        self.results = []
        self.total_time = 0.0

    def run_sequential(self, task):
        """Run agents sequentially (original behavior)."""
        start_all = time.time()
        shared_context = self.context
        results = []
        for agent in self.agents:
            res = agent.respond(task, shared_context)
            results.append(res)
            if res["success"]:
                shared_context += f"\n\n[{agent.name} output]:\n{res['content']}"
        self.context = shared_context
        self.results = results
        self.total_time = round(time.time() - start_all, 2)
        return results

    def run_parallel(self, task, max_workers=None):
        """
        Run agents in parallel using threads. Each agent receives the initial shared context.
        After all complete, we append successful outputs to shared_context in agent order.
        """
        start_all = time.time()
        shared_context = self.context
        results = []

        # Submit agent respond calls to ThreadPoolExecutor
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(agent.respond, task, shared_context): agent for agent in self.agents}
            for fut in concurrent.futures.as_completed(futures):
                try:
                    res = fut.result()
                except Exception as e:
                    agent = futures[fut]
                    res = {
                        "agent": agent.name,
                        "role": agent.role,
                        "success": False,
                        "time": 0.0,
                        "quality": 0.0,
                        "confidence": 0.0,
                        "content": f"[Error in parallel run: {e}]"
                    }
                results.append(res)

        # To maintain deterministic order in final context, sort results by agent order defined earlier
        name_order = [a.name for a in self.agents]
        results_sorted = sorted(results, key=lambda r: name_order.index(r["agent"]) if r["agent"] in name_order else 0)

        for res in results_sorted:
            if res["success"]:
                shared_context += f"\n\n[{res['agent']} output]:\n{res['content']}"

        self.context = shared_context
        self.results = results_sorted
        self.total_time = round(time.time() - start_all, 2)
        return results_sorted

    def run(self, task, mode="sequential", max_workers=None):
        """
        Top-level run. mode: "sequential" or "parallel"
        """
        if mode == "parallel":
            results = self.run_parallel(task, max_workers=max_workers)
        else:
            results = self.run_sequential(task)

        # persist session
        try:
            conn = sqlite3.connect(DB_PATH)
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO sessions (timestamp, task, model_id, mode, final_context) VALUES (?, ?, ?, ?, ?)",
                (datetime.now().isoformat(), task, self.model_id, mode, self.context)
            )
            conn.commit()
            conn.close()
        except Exception:
            # do not crash on DB errors
            pass

        return results

    @staticmethod
    def list_sessions(limit=50):
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT id, timestamp, task, model_id, mode FROM sessions ORDER BY id DESC LIMIT ?", (limit,))
        rows = cur.fetchall()
        conn.close()
        return rows

    @staticmethod
    def load_session(session_id):
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT id, timestamp, task, model_id, mode, final_context FROM sessions WHERE id = ?", (session_id,))
        row = cur.fetchone()
        conn.close()
        if row:
            return {
                "id": row[0],
                "timestamp": row[1],
                "task": row[2],
                "model_id": row[3],
                "mode": row[4],
                "final_context": row[5]
            }
        return None
