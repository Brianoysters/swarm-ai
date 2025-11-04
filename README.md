# Swarm AI — Multi-Agent Reasoning Dashboard

A Streamlit app where multiple intelligent agents (Research, Creative, Critical, and Summarizer) collaborate using **Hugging Face open-source models**.

---

## 🚀 Features
✅ Interactive model selection  
✅ Instruction-tuned model detection  
✅ Real-time reasoning collaboration  
✅ Per-agent logging (time, quality, confidence, success)  
✅ Analytics dashboard (charts + logs)

---

## 🧠 Agents
| Agent | Purpose |
|--------|----------|
| `research_agent` | Gathers relevant facts |
| `creative_agent` | Suggests novel ideas |
| `critical_agent` | Evaluates consistency |
| `summarizer_agent` | Produces a concise summary |

---

## ⚙️ Tech Stack
- Python 3.10+
- Streamlit
- Transformers
- Torch
- Pandas

---

## 🏃 How to Run
```bash
pip install -r requirements.txt
streamlit run app.py

Notes

For development use small instruction-tuned models like google/flan-t5-base.

For higher quality, use Zephyr / Mistral / Falcon instruct models (large downloads).

Parallel execution speeds wall-clock time but be mindful of CPU/GPU memory.