# FinSight AI – Full Corrected Streamlit Code


import streamlit as st

# ---------------- PAGE CONFIG MUST BE FIRST ----------------
st.set_page_config(page_title="FinSight AI", layout="wide")

import tempfile
import re
import pandas as pd
import time

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from transformers import pipeline
from langchain_community.llms import HuggingFacePipeline


# ---------------- SESSION STATE ----------------
if "page" not in st.session_state:
    st.session_state.page = "home"

if "first_load" not in st.session_state:
    st.session_state.first_load = True

if "messages" not in st.session_state:
    st.session_state.messages = []

if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

if "document_text" not in st.session_state:
    st.session_state.document_text = ""


# ---------------- SPLASH SCREEN ----------------
if st.session_state.first_load:
    splash = st.empty()

    splash.markdown(
        """
        <div style='text-align:center; padding-top:180px;'>
            <div style='font-size:90px;'>📈</div>
            <h1 style='font-size:56px; color:#0b6b57;'>FinSight AI</h1>
            <p style='font-size:22px; color:black;'>
                Loading your financial assistant...
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    time.sleep(2)
    splash.empty()
    st.session_state.first_load = False


# ---------------- HELPER FUNCTIONS ----------------
def clean_text(text):
    lines = text.split("\n")
    cleaned = []

    for line in lines:
        line = line.strip()

        if len(line) < 3:
            continue

        if set(line) == {"."}:
            continue

        if "...." in line:
            continue

        cleaned.append(line)

    return "\n".join(cleaned)



def extract_financial_data(text):
    text = text.replace(",", "")

    patterns = [
        r"(?:revenue|sales|profit)[^\n]*?(\d{4})[^\d]*(\d+)[^\d]*(\d{4})[^\d]*(\d+)[^\d]*(\d{4})[^\d]*(\d+)",
        r"(\d{4})[^\d]+(\d+)[^\d]+(\d{4})[^\d]+(\d+)[^\d]+(\d{4})[^\d]+(\d+)"
    ]

    for pattern in patterns:
        match = re.search(pattern, text.lower())

        if match:
            try:
                years = [
                    match.group(1),
                    match.group(3),
                    match.group(5)
                ]

                values = [
                    int(match.group(2)),
                    int(match.group(4)),
                    int(match.group(6))
                ]

                return pd.DataFrame({
                    "Year": years,
                    "Value": values
                })

            except:
                pass

    return None


# ---------------- CUSTOM CSS ----------------
st.markdown(
    """
    <style>

    .stApp {
        background: #ecfdf5;
    }

    .block-container {
        padding-top: 2rem;
    }

    /* Removed the old [class*=css] selector causing black CSS text issue */

    h1, h2, h3 {
        color: #065f46 !important;
    }

    p, div, label, span {
        color: #111827;
    }

    section[data-testid="stSidebar"] {
        background-color: #d1fae5;
    }

    section[data-testid="stSidebar"] * {
        color: black !important;
    }

    [data-testid="stFileUploader"] {
        background: white;
        border-radius: 14px;
        padding: 10px;
    }

    [data-testid="stFileUploaderDropzone"] {
        background: #bbf7d0 !important;
        border: 2px dashed #10b981 !important;
        border-radius: 12px;
    }

    [data-testid="stFileUploaderDropzone"] * {
        color: black !important;
    }

    button {
        background-color: #10b981 !important;
        color: white !important;
        border-radius: 10px !important;
        border: none !important;
        font-weight: 600 !important;
    }

    button:hover {
        background-color: #059669 !important;
    }

    .custom-answer-box {
        background: #dff5e8;
        border: 2px solid #8fd9b6;
        border-radius: 18px;
        padding: 20px;
        color: #124d40;
        margin-top: 12px;
        margin-bottom: 16px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
    }

    .context-box {
        background: #dff5e8;
        border: 1px solid #8fd9b6;
        border-radius: 14px;
        padding: 14px;
        margin-bottom: 12px;
        color: #124d40;
    }

    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📈FinSight AI - Financial RAG Assistant")
st.markdown("""
<p style="color:black; font-size:16px; margin-top:-10px;">
Ask questions about your financial documents 💬
</p>
""", unsafe_allow_html=True)


# ---------------- TOP BANNER ----------------
st.markdown(
    """
    <div style="
    margin-top:60px;
    background: linear-gradient(90deg,#86efac,#34d399);
    padding:14px;
    border-radius:12px;
    color:#022c22;
    margin-bottom:20px;
    font-weight:600;
    font-size:16px;
    box-shadow:0px 4px 10px rgba(0,0,0,0.1);
    ">
    🌿 AI-powered financial insights • Trends • Risk analysis • Smart summaries
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------- SIDEBAR ----------------
st.sidebar.title("📊 FinSight AI")

st.sidebar.markdown(
    """
    ### 💡 Example Questions
    - What is the company revenue?
    - Show the financial trend
    - What risks are mentioned?
    - Summarize this report

    ---
    Built using:
    - LangChain
    - HuggingFace
    - Streamlit
    """
)

st.sidebar.markdown("### Navigation")

if st.sidebar.button("🏠 Home", use_container_width=True):
    st.session_state.page = "home"
    st.rerun()

if st.sidebar.button("📊 Open Financial Assistant", use_container_width=True):
    st.session_state.page = "assistant"
    st.rerun()


# ---------------- HOME PAGE ----------------
if st.session_state.page == "home":

    
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            """
            <div class="custom-answer-box" style="height:250px; text-align:center;">
                <div style="font-size:42px;">📄</div>
                <h2>Upload PDFs</h2>
                <p>Analyze annual reports, balance sheets and financial statements instantly.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="custom-answer-box" style="height:250px; text-align:center;">
                <div style="font-size:42px;">📈</div>
                <h2>Visual Trends</h2>
                <p>Generate revenue, profit and growth charts automatically.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            """
            <div class="custom-answer-box" style="height:250px; text-align:center;">
                <div style="font-size:42px;">🤖</div>
                <h2>Ask Questions</h2>
                <p>Chat with your document like ChatGPT and get instant answers.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    _, center, _ = st.columns([1.5, 2, 1.5])

    with center:
        if st.button("📄Start Financial Chat", use_container_width=True):
            st.session_state.page = "assistant"
            st.rerun()


# ---------------- ASSISTANT PAGE ----------------
if st.session_state.page == "assistant":

    uploaded_file = st.file_uploader("📄 Upload a PDF", type=["pdf"])

    if uploaded_file is not None and st.session_state.qa_chain is None:

        with st.spinner("Processing document... ⏳"):

            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                temp_path = tmp.name

            loader = PyPDFLoader(temp_path)
            docs = loader.load()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=800,
                chunk_overlap=150,
            )

            split_docs = splitter.split_documents(docs)

            cleaned_text = []
            for doc in split_docs:
                doc.page_content = clean_text(doc.page_content)
                cleaned_text.append(doc.page_content)

            st.session_state.document_text = " ".join(cleaned_text)

            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )

            vectorstore = FAISS.from_documents(split_docs, embeddings)
            retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

            pipe = pipeline(
            "text2text-generation",
            model="google/flan-t5-small",
            max_new_tokens=512,
            temperature=0.1,
            do_sample=False,
        )

            llm = HuggingFacePipeline(pipeline=pipe)

            
        prompt_template = """
You are a professional financial analyst.

Answer ONLY using the information present in the provided document context.
Do not make up information.
If the answer is not available in the document, say:
"This information is not present in the uploaded report."

Write the response in this exact format:

### 📊 Summary
Write 2-3 clear sentences explaining the answer.

### 📈 Key Trends
- Mention the important trends from the report
- Include any growth, decline, or comparison if available

### 💡 Insights
- Give 2 useful insights based on the report
- Explain what the trend means for the company

### ⚠️ Risks
- Mention any risks, challenges, or warnings found in the report
- If there are no risks mentioned, write: No major risks mentioned.

Context:
{context}

Question:
{question}

Answer:
"""

        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever,
            return_source_documents=True,
            chain_type="stuff",
            chain_type_kwargs={"prompt": PROMPT},
        )

        st.session_state.qa_chain = qa_chain

        st.success("✅ Document processed successfully!")

    if st.session_state.qa_chain is None:
        st.info("👆 Upload a PDF to begin.")

    else:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        query = st.chat_input("💬 Ask about revenue, profit, risks, trends...")

        if query:
            st.session_state.messages.append({
                "role": "user",
                "content": query,
            })

            with st.chat_message("user"):
                st.markdown(query)

            with st.chat_message("assistant"):
                with st.spinner("Analyzing financial data... 📊"):
                    result = st.session_state.qa_chain({"query": query})

                answer = result["result"]

                st.markdown(
                    f"""
                    <div class="custom-answer-box">
                        {answer}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                combined_text = " ".join(
                    [doc.page_content for doc in result["source_documents"]]
                )

                col1, col2 = st.columns(2)

                with col1:
                    if st.button("📄 Generate Full Summary"):
                        summary = st.session_state.document_text[:2000]
                        st.markdown(
                            f"""
                            <div class="custom-answer-box">
                                {summary}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                with col2:
                    if st.button("📈 Show Revenue Trend"):
                        df = extract_financial_data(st.session_state.document_text)

                        if df is not None:
                            st.line_chart(df.set_index("Year"))
                        else:
                            st.info("No financial trend found in the document.")

                if "risk" in combined_text.lower():
                    st.warning("⚠️ Risk-related content detected in the report.")

                df = extract_financial_data(combined_text)

                if df is not None:
                    st.markdown("### 📊 Financial Trend")

                    df = df.sort_values("Year")
                    st.line_chart(df.set_index("Year"))

                    start = df["Value"].iloc[0]
                    end = df["Value"].iloc[-1]

                    growth = ((end - start) / start) * 100 if start != 0 else 0

                    st.metric("📈 Overall Growth", f"{growth:.2f}%")

                st.markdown("### 📌 Key Extracted Context")

                for doc in result["source_documents"][:3]:
                    st.markdown(
                        f"""
                        <div class="context-box">
                            {doc.page_content[:350]}...
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                pages = sorted(
                    {
                        doc.metadata.get("page", "N/A")
                        for doc in result["source_documents"]
                    }
                )

                st.markdown(
                    "**📄 Sources:** " + ", ".join([f"Page {p}" for p in pages])
                )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                    }
                )



