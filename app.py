import os

# 📦 LangChain imports
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain.chains import RetrievalQA

# 🤖 HuggingFace LLM
from transformers import pipeline
from langchain_community.llms import HuggingFacePipeline


# 📄 Step 1: Load PDF
loader = PyPDFLoader("data/sample.pdf")
documents = loader.load()

print(f"Loaded {len(documents)} pages from PDF")


# ✂️ Step 2: Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

docs = text_splitter.split_documents(documents)
print(f"Split into {len(docs)} chunks")


# 🧠 Step 3: Embeddings (LOCAL)
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

vectorstore = FAISS.from_documents(docs, embeddings)
print("Embeddings ready")


# 🔎 Step 4: Retriever
retriever = vectorstore.as_retriever()


# 🤖 Step 5: Local LLM
pipe = pipeline(
    "text-generation",
    model="google/flan-t5-base",
    max_length=512
)

llm = HuggingFacePipeline(pipeline=pipe)


# 🔗 Step 6: RAG with citations
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True   # ⭐ IMPORTANT
)

print("\n✅ System Ready! Ask your questions.\n")


# 💬 Step 7: Chat loop
while True:
    query = input("Ask: ")

    if query.lower() == "exit":
        print("Goodbye 👋")
        break

    try:
        result = qa_chain({"query": query})

        print("\nAnswer:\n", result["result"])

        print("\n📄 Sources:")
        for doc in result["source_documents"]:
            print(f"- Page {doc.metadata.get('page', 'N/A')}")

    except Exception as e:
        print("\n❌ Error:", str(e))