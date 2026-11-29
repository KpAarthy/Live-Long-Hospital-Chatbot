
import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 1. Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)

# 2. Embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 3. Database path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.join(BASE_DIR, "hospital_db")

# 4. Connect to Chroma database
vector_db = Chroma(
    collection_name="langchain",
    embedding_function=embedding_model,
    persist_directory=DB_DIR
)

# 5. Create retriever
retriever = vector_db.as_retriever(
    search_kwargs={"k": 4}
)

# 6. Hospital chatbot function
def hospital_chat(question):

    docs = retriever.invoke(question)

    context = "\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
    Answer using only the hospital information below.

    If the answer is unavailable, say:
    Sorry, the information is not available in the hospital database.

    Context:
    {context}

    Question:
    {question}
    """

    response = llm.invoke(prompt)

    if isinstance(response.content, str):
        answer = response.content

    elif isinstance(response.content, list):
        answer = "\n".join(
            item["text"]
            for item in response.content
            if isinstance(item, dict) and item.get("type") == "text"
        )

    else:
        answer = str(response.content)

    return answer, docs
