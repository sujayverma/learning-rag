from langchain_openai.embeddings import OpenAIEmbeddings
from dotenv import load_dotenv
import numpy as np
# from ollama import embeddings as ollama_embeddings

load_dotenv()

embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

def basic_embeddings():

    text = "What is Machine Learning?"
    single_embedding = embedding_model.embed_query(text)
    print(f"Vector dimensions: {len(single_embedding)}")
    print(f"First 5 values of the embedding vector: {single_embedding[:5]}")
    print(f"Vector norm: {np.linalg.norm(single_embedding):.4f}")

def batch_embeddings():
    texts = [
        "What is Machine Learning?",
        "Explain the concept of neural networks.",
        "How does reinforcement learning work?",
        "What are the applications of deep learning?",
        "Describe the differences between supervised and unsupervised learning."
    ]

    batch_embeddings = embedding_model.embed_documents(texts)
    for i, emb in enumerate(batch_embeddings):
        print(f"Text {i+1} - Vector dimensions: {len(emb)}")
        print(f"Text {i+1} - First 5 values: {emb[:5]}")
        print(f"Text {i+1} - Vector norm: {np.linalg.norm(emb):.4f}")


def similarity_search():
    docs = [
        "Python is a programming language",
        "JavaScript is used for web development",
        "Machine learning enables AI applications",
        "Deep learning uses neural networks",
        "Cats are popular pets",
    ]

    query = "What programming languages exist?"

    # Embed the documents and the query
    doc_embeddings = embedding_model.embed_documents(docs)
    query_embedding = embedding_model.embed_query(query)

    # compute cosine similarities
    def cosine_similarity(vec1, vec2):
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

    similarities = [cosine_similarity(query_embedding, doc_emb) for doc_emb in doc_embeddings]
    most_similar_index = np.argmax(similarities)
    print(f"Most similar document to the query: '{docs[most_similar_index]}' with similarity score: {similarities[most_similar_index]:.4f}")

    ranked_docs = sorted(zip(docs, similarities), key=lambda x: x[1], reverse=True)
    print("\nRanked documents based on similarity:")
    for doc, score in ranked_docs:
        print(f"Document: '{doc}' - Similarity Score: {score:.4f}")


def embedding_cacheing():
    from langchain_classic.storage import LocalFileStore
    from langchain_classic.embeddings.cache import CacheBackedEmbeddings
    import tempfile


    with tempfile.TemporaryDirectory() as tempdir:
        store = LocalFileStore(root_path=tempdir)

        cache_embeddings = CacheBackedEmbeddings.from_bytes_store(
            underlying_embeddings=embedding_model,
            document_embedding_cache=store,
            namespace="embedding_cacheing_example"
        )

        text = "What is Reinforcement Learning?"

        # First call - hits API
        print("First call (API):")
        vectors1 = cache_embeddings.embed_documents([text])
        print(f"  Embedded {len(vectors1)} documents")

        # Second call - from cache
        print("\nSecond call (Cache):")
        vectors2 = cache_embeddings.embed_documents([text])
        print(f"  Embedded {len(vectors2)} documents")

        # Verify same results
        print(f"\nSame vectors: {np.allclose(vectors1[0], vectors2[0])}")




if __name__ == "__main__":
    # basic_embeddings()
    # batch_embeddings()
    # similarity_search()
    embedding_cacheing()