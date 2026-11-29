
import streamlit as st
from backend import hospital_chat

st.set_page_config(
    page_title="Live-Long Hospital Chatbot",
    page_icon="🏥"
)

st.title("🏥 Live-Long Hospital AI Chatbot")

st.write("Welcome! Ask me anything about Live-Long Hospital.")

# Store chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Get user question
question = st.chat_input("Type your question here...")

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Finding hospital information..."):
            answer, sources = hospital_chat(question)
            st.write(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
