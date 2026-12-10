from app.services.embedding import get_embedder
from app.services.vector_store import get_vector_store

embedder = get_embedder()
store = get_vector_store()
store.ensure_collection()

chunks = [
    "Refunds are processed within 5 to 7 business days after approval.",
    "Our office is open Monday to Friday, 9am to 5pm.",
    "To reset your password, click 'Forgot password' on the login page.",
    "Shipping to Nepal takes about two weeks.",
]
vectors = embedder.embed_documents(chunks)
store.add_chunks("demo-doc", "demo.txt", chunks, vectors)
print(f"Stored {len(chunks)} chunks.\n")

for question in ["How long does a refund take?", "When can I visit the office?"]:
    hits = store.search(embedder.embed_query(question), top_k=2)
    print(f"Q: {question}")
    for hit in hits:
        print(f"   {hit.score:.3f}  [{hit.chunk.filename} #{hit.chunk.chunk_index}] {hit.chunk.text}")
    print()

# Uncomment to clean up:
# store.delete_document("demo-doc")