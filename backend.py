import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "/content"

DB_DIR = os.path.join(BASE_DIR, "hospital_db")

vector_db = Chroma(
    collection_name="langchain",
    embedding_function=embedding_model,
    persist_directory=DB_DIR
)

retriever = vector_db.as_retriever(
    search_kwargs={"k": 4}
)
