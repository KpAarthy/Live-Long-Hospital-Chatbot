
import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)

# Embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Connect to existing Chroma database
vector_db = Chroma(
    collection_name="langchain",
    embedding_function=embedding_model,
    persist_directory="/content/hospital_db"
)

# Create retriever
retriever = vector_db.as_retriever(
    search_kwargs={"k": 4}
)

# Hospital chatbot function
def hospital_chat(question):

    docs = retriever.invoke(question)

    context = "\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
    Answer using only the hospital information provided below.

    If the answer is not available, say:
    "Sorry, the information is not available in the hospital database."

    Context:
    {context}

    Question:
    {question}
    """

    response = llm.invoke(prompt)

    return response.content, docs
