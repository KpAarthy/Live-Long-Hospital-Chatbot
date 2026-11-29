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

    # Extract plain text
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
