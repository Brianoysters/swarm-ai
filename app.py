# app.py
import streamlit as st
from swarm import Swarm
import pandas as pd
import os
import json

st.set_page_config(page_title="Swarm AI — Multi-Agent Reasoning", layout="wide")

st.title("🤖 Swarm AI — Multi-Agent Reasoning System (Hugging Face Edition)")
st.caption("Multiple AI agents collaborate using open-source Hugging Face models to reason, create, and summarize.")

# Sidebar controls
st.sidebar.header("⚙️ Model & Run Settings")

available_models = {
    "google/flan-t5-base": "Flan-T5 (instruction-tuned, lightweight)",
    "HuggingFaceH4/zephyr-7b-beta": "Zephyr 7B Beta (chat-tuned)",
    "mistralai/Mistral-7B-Instruct-v0.2": "Mistral 7B Instruct (chat-tuned)",
    "tiiuae/falcon-7b-instruct": "Falcon 7B Instruct (instruction-tuned)",
    "sshleifer/tiny-gpt2": "Tiny GPT-2 (testing only)"
}

model_id = st.sidebar.selectbox("Select Model", options=list(available_models.keys()), format_func=lambda x: available_models[x])
if any(k in model_id.lower() for k in ["gpt2", "opt", "bloom"]) and not any(k in model_id.lower() for k in ["instruct", "t5", "flan", "mistral", "zephyr", "falcon"]):
    st.sidebar.warning("⚠️ Not instruction-tuned — may produce poor quality for instructions.")

temperature = st.sidebar.slider("Creativity (Temperature)", 0.0, 1.5, 0.7)
max_tokens = st.sidebar.slider("Max Tokens per Agent", 100, 800, 400)

st.sidebar.markdown("---")
run_mode = st.sidebar.radio("Execution Mode", options=["sequential", "parallel"], index=0)
if run_mode == "parallel":
    max_workers = st.sidebar.slider("Max concurrent agents (threads)", 1, 8, 4)
else:
    max_workers = None

st.sidebar.markdown("---")
st.sidebar.subheader("Saved Sessions")
if st.sidebar.button("Refresh sessions"):
    st.experimental_rerun()
sessions = Swarm.list_sessions(limit=50)
if sessions:
    session_df = pd.DataFrame(sessions, columns=["id", "timestamp", "task", "model_id", "mode"])
    selected = st.sidebar.selectbox("Load previous session (ID)", options=session_df["id"].tolist(), format_func=lambda i: f"{i} — {session_df[session_df['id']==i].iloc[0]['task'][:40]}")
    if st.sidebar.button("Load session context"):
        sess = Swarm.load_session(selected)
        if sess:
            st.session_state["loaded_context"] = sess["final_context"]
            st.success(f"Loaded session {selected}")
else:
    st.sidebar.info("No saved sessions yet. Run a swarm to create sessions.")

# Main input area
default_context = st.session_state.get("loaded_context", "Initial context: Swarm initialized.")
task = st.text_area("### 🧠 Enter your question or task", value="", height=150, placeholder="e.g., Explain avulsion and accretion in land laws")
append_to_loaded = st.checkbox("Append to loaded session context (if any)", value=False)

if st.button("🚀 Run Swarm"):
    if not task.strip():
        st.warning("Please enter a valid question or task.")
    else:
        with st.spinner("Running agents..."):
            swarm = Swarm(model_id, max_new_tokens=max_tokens, temperature=temperature)
            # if user has a loaded context and checked append, start with that context
            if append_to_loaded and st.session_state.get("loaded_context"):
                swarm.context = st.session_state["loaded_context"]
            results = swarm.run(task, mode=run_mode, max_workers=max_workers)

        st.success("✅ Agents completed their reasoning process!")

        # Display agent results
        for r in results:
            st.markdown(f"#### {r['agent']} — {r['role']}")
            st.code(r['content'] or "[No output]")
            st.caption(f"⏱ {r['time']}s | 🎯 Quality {r['quality']}% | 🔮 Confidence {r['confidence']} | ✅ Success: {r['success']}")
            st.markdown("---")

        # Display performance summary
        df = pd.DataFrame(results)
        st.subheader("📊 Performance Summary")
        st.dataframe(df[["agent", "time", "quality", "confidence", "success"]], use_container_width=True)

        # Allow saving final context to a file
        if st.download_button("Download final context", data=swarm.context, file_name="swarm_context.txt"):
            st.info("Downloaded final context")

# Analytics: view logs
st.sidebar.markdown("---")
st.sidebar.subheader("📈 Analytics Dashboard")
if st.sidebar.button("View Performance Logs"):
    log_dir = "logs"
    if not os.path.exists(log_dir):
        st.sidebar.info("No logs found yet (run the app once).")
    else:
        all_logs = []
        for file in os.listdir(log_dir):
            if file.endswith(".jsonl"):
                with open(os.path.join(log_dir, file), "r", encoding="utf-8") as f:
                    for line in f:
                        try:
                            all_logs.append(json.loads(line))
                        except Exception:
                            pass
        if not all_logs:
            st.sidebar.info("No log entries yet.")
        else:
            log_df = pd.DataFrame(all_logs)
            log_df["timestamp"] = pd.to_datetime(log_df["timestamp"])
            st.subheader("📅 Agent Performance Over Time")
            # Chart by avg quality per agent over time (resampled)
            try:
                pivot = log_df.groupby(["timestamp", "agent"])["quality"].mean().unstack()
                st.line_chart(pivot.fillna(method="ffill"))
            except Exception:
                st.write("Not enough data yet for time-series chart.")
            st.subheader("🔎 Recent Log Entries")
            st.dataframe(log_df.sort_values("timestamp", ascending=False).head(50))
