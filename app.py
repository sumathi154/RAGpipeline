import streamlit as st
import os
from groq import Groq
from dotenv import load_dotenv
from utils import create_chunks, get_embeddings, build_faiss_index, retrieve_context
from evaluator import RAGEvaluator

# 1. Load Environment Variables (Security Fix)
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# 2. Page Configuration
st.set_page_config(page_title="Suma's RAG Production", layout="wide")

# Initialize LLM and Evaluator
if GROQ_API_KEY:
    client = Groq(api_key=GROQ_API_KEY)
    evaluator = RAGEvaluator(api_key=GROQ_API_KEY)
else:
    st.error("API Key not found! Please check your .env file.")
    st.stop()

# 3. Sidebar: Branding & Data Ingestion
st.sidebar.markdown("---")
sidebar_image = "logo.png" 

if os.path.exists(sidebar_image):
    # Use use_column_width for older Streamlit versions
    st.sidebar.image(sidebar_image, use_column_width=True)

st.sidebar.header("📂 Data Management")
uploaded_file = st.sidebar.file_uploader("Upload Knowledge Base (.txt)", type=["txt"])

if uploaded_file:
    if "index" not in st.session_state:
        with st.sidebar.status("Processing Document...") as status:
            # Read and Chunk
            raw_text = uploaded_file.read().decode("utf-8")
            chunks = create_chunks(raw_text)
            
            # Embed and Index
            embeddings = get_embeddings(chunks)
            index = build_faiss_index(embeddings)
            
            # Store in Session State
            st.session_state.index = index
            st.session_state.chunks = chunks
            status.update(label="✅ Indexing Complete!", state="complete")
else:
    st.info("Please upload a .txt file in the sidebar to start the pipeline.")
    st.stop()

# 4. Main Chat Interface
st.title("🤖 Pro-RAG Pipeline")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 5. The RAG Execution Loop
if prompt := st.chat_input("Ask a question about your document..."):
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # A. Retrieval Step
    context = retrieve_context(prompt, st.session_state.index, st.session_state.chunks)

    # B. Generation Step
    with st.chat_message("assistant"):
        system_msg = f"Answer ONLY using this context: {context}. If not found, say you don't know."
        
        # We set stream=False for easier evaluation handling
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "system", "content": system_msg}, {"role": "user", "content": prompt}],
            temperature=0.1
        )
        answer = response.choices[0].message.content
        st.markdown(answer)

        # C. Evaluation Step (The Audit)
        with st.expander("🔍 AI Quality Audit (Faithfulness & Relevancy)"):
            with st.spinner("Auditing answer..."):
                report = evaluator.evaluate(prompt, context, answer)
                st.markdown(report)
                st.divider()
                st.caption("Source context retrieved from your file:")
                st.info(context)

    # Save assistant response to history
    st.session_state.messages.append({"role": "assistant", "content": answer})