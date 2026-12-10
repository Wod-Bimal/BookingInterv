from app.services.embedding import cosine_similarity, get_embedder

embedder = get_embedder()

texts = [
    "What is your refund policy?",
    "How do I get my money back?",
    "Best pizza place in Kathmandu",
]
vectors = embedder.embed_documents(texts)

print(f"Number of vectors: {len(vectors)}")
print(f"Vector length:     {len(vectors[0])}")
print(f"First 5 numbers:   {vectors[0][:5]}\n")

print(f"refund vs money back: {cosine_similarity(vectors[0], vectors[1]):.3f}")
print(f"refund vs pizza:      {cosine_similarity(vectors[0], vectors[2]):.3f}")

query = embedder.embed_query("Can I return a product?")
for text, vec in zip(texts, vectors, strict=True):
    print(f"query vs '{text}': {cosine_similarity(query, vec):.3f}")