import os
import requests
import streamlit as st
from dotenv import load_dotenv

# Add to the top after imports
st.markdown("""
<style>
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .stChatMessage.user {
        background-color: #f0f2f6;
    }
    .stChatMessage.assistant {
        background-color: #e6f7ff;
    }
</style>
""", unsafe_allow_html=True)

# Add a sidebar with information
with st.sidebar:
    st.header("About")
    st.info("This chatbot answers questions about InfoTech College using documents provided to it.")
    st.header("How to Use")
    st.write("Ask about programs, admissions, fees, deadlines, or any other college information.")


load_dotenv()
USE_API = os.getenv("USE_API", "false").lower() == "true"
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/ask")

if not USE_API:
    from rag_pipeline import answer_question  # local pipeline

st.set_page_config(page_title="InfoTech College Chatbot", page_icon="🤖")
st.title("InfoTech College Chatbot")
st.caption("Ask about programs, admissions, fees, deadlines, etc. Answers are grounded in the provided documents.")


# Chat history
if "history" not in st.session_state:
    st.session_state.history = []

for role, text in st.session_state.history:
    with st.chat_message(role):
        st.markdown(text)

prompt = st.chat_input("Type your question…")
if prompt:
    st.session_state.history.append(("user", prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                if USE_API:
                    try:
                        r = requests.post(API_URL, json={"question": prompt}, timeout=120)
                        r.raise_for_status()
                        data = r.json()
                    except requests.RequestException as e:
                        st.error(f"API Error: {str(e)}")
                        st.stop()
                else:
                    data = answer_question(prompt)

                answer = data.get("answer", "Sorry, I couldn't find that.")
                st.session_state.history.append(("assistant", answer))
                st.markdown(answer)

                # Show sources (collapsible)
                sources = data.get("sources", [])
                if sources:
                    with st.expander("Sources"):
                        for s in sources:
                            page = f" (page {s['page']})" if s.get("page") is not None else ""
                            st.write(f"- {s['source']}{page}")

            except Exception as e:
                st.error(f"An error occurred: {str(e)}")


