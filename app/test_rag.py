from app.rag import ask


conversation_history = """
User: How do access tokens work?
Assistant: Access tokens are short-lived JWTs sent with each request.
User: What happens when an access token expires?
Assistant: The client uses a refresh token to obtain a new access token.
"""

queries = [
    "What happens when it expires?",
    # "How should refresh tokens be stored?",
    # "What happens if authentication fails?",
    # "How do I cook pasta?",
]


for query in queries:

    # Run the complete RAG pipeline
    ask(
        query=query,
        top_k=2,
        similarity_threshold=0.3,
        conversation_history=conversation_history,
    )