"""
Ask questions against the indexed PDF chunks.
Uses Weaviate's built-in generative search (near_text + grouped_task) so
retrieval and generation happen in a single call to Weaviate.
"""

from dotenv import load_dotenv

from ingest_data import COLLECTION_NAME

load_dotenv()

ANSWER_PROMPT = (
    "Answer the question using only the context above. "
    "If the context doesn't contain the answer, say you don't know — "
    "don't make anything up. Cite the source filename and page number "
    "for each claim.\n\nQuestion: {question}"
)


def ask(client, question, limit=5):
    """Run a RAG query and return (answer_text, list_of_source_chunks)."""
    collection = client.collections.get(COLLECTION_NAME)

    response = collection.generate.near_text(
        query=question,
        limit=limit,
        grouped_task=ANSWER_PROMPT.format(question=question),
    )

    sources = [
        {
            "source": obj.properties.get("source"),
            "page": obj.properties.get("page"),
            "content": obj.properties.get("content"),
        }
        for obj in response.objects
    ]

    return response.generative.text, sources