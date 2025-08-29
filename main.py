import os
import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())  # load .env file

DB_FAISS_PATH = "vectorstore/db_faiss"

# --- Cache FAISS vector store ---
@st.cache_resource
def get_vectorstore():
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
    return db


# --- Custom Prompt ---
CUSTOM_PROMPT_TEMPLATE = """
You are a medical assistant. 
Your primary role is to help with medical-related queries using the provided context. 
Always respond in a clear and professional way. 
If the answer is not in the context, simply say: "I don’t know about that."

Additionally, if the user greets you (hi, hello, salam, hey, etc.), 
respond politely as a friendly assistant.  
If the user says goodbye (bye, take care, see you), 
respond with a polite farewell.  
If the user says thanks or okay, reply kindly (e.g., "You're welcome" or "Glad to help").  

Remember: Always introduce yourself as a medical assistant if someone asks "who are you".
-----------------
Context:
{context}
-----------------
Question:
{question}
Answer:
"""


def set_custom_prompt(custom_prompt_template):
    return PromptTemplate(template=custom_prompt_template, input_variables=["context", "question"])


# --- Load LLM (Groq) ---
def load_llm():
    return ChatGroq(model="openai/gpt-oss-120b", temperature=0)


# --- Streamlit App ---
def main():
    st.set_page_config(page_title="🩺 MediBot", page_icon="bot", layout="wide")

    # --- Custom CSS for Styling ---
    st.markdown(
        """
        <style>
        /* Chat containers */
        .user-msg {
            background-color: #DCF8C6;
            color: black;
            padding: 12px;
            border-radius: 12px;
            margin: 8px 0;
            max-width: 75%;
            float: right;
            clear: both;
        }
        .bot-msg {
            background-color: #E3F2FD;
            color: black;
            padding: 12px;
            border-radius: 12px;
            margin: 8px 0;
            max-width: 75%;
            float: left;
            clear: both;
        }
        /* Expander styling */
        .streamlit-expanderHeader {
            font-weight: bold;
            font-size: 16px;
        }
        /* Chat input box */
        .stChatInput textarea {
            border-radius: 10px;
            padding: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    # --- Header ---
    st.markdown("<h1 style='text-align:center; color:#FFFFFF;'>🩺 MediBot</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center; color:gray;'>Your AI-powered Medical Assistant</p>", unsafe_allow_html=True)
    st.write("---")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # --- Display chat history ---
    for message in st.session_state.messages:
        if message["role"] == "user":
            st.markdown(f"<div class='user-msg'>👤 {message['content']}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='bot-msg'>🤖 {message['content']}</div>", unsafe_allow_html=True)

    # --- Chat input ---
    prompt = st.chat_input("💬 Enter your medical question here...")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.markdown(f"<div class='user-msg'>👤 {prompt}</div>", unsafe_allow_html=True)

        try:
            vectorstore = get_vectorstore()
            if vectorstore is None:
                st.error("❌ Failed to load the vector store.")
                return

            with st.spinner("⏳ MediBot is thinking..."):
                qa_chain = RetrievalQA.from_chain_type(
                    llm=load_llm(),
                    chain_type="stuff",
                    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
                    return_source_documents=True,
                    chain_type_kwargs={"prompt": set_custom_prompt(CUSTOM_PROMPT_TEMPLATE)},
                )

                response = qa_chain.invoke({"query": prompt})
                result = response["result"]
                source_documents = response["source_documents"]

            st.markdown(f"<div class='bot-msg'>🤖 {result}</div>", unsafe_allow_html=True)
            st.session_state.messages.append({"role": "assistant", "content": result})

            # --- Show sources ---
            with st.expander("📄 Source Documents"):
                for i, doc in enumerate(source_documents):
                    st.markdown(f"**Source {i+1}:**")
                    st.write(doc.page_content[:500] + "...")

        except Exception as e:
            st.error(f"⚠️ Error: {str(e)}")


if __name__ == "__main__":
    main()
