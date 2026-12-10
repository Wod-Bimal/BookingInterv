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

from app.services.embedding import SlidingWindowLimiter


class FakeTime:
    """A fake clock: sleeping just moves time forward instantly."""

    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def test_limiter_waits_when_window_is_full() -> None:
    fake = FakeTime()
    limiter = SlidingWindowLimiter(limit=10, window=60, clock=fake.clock, sleep=fake.sleep)

    limiter.acquire(6)
    limiter.acquire(4)  # exactly full, no waiting yet
    assert fake.slept == []

    limiter.acquire(5)  # must wait for the window to pass
    assert fake.slept == [60.0]


def test_limiter_does_not_wait_below_limit() -> None:
    fake = FakeTime()
    limiter = SlidingWindowLimiter(limit=100, clock=fake.clock, sleep=fake.sleep)
    for _ in range(5):
        limiter.acquire(10)
    assert fake.slept == []