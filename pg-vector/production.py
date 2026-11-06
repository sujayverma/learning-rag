# from ast import List
import os
from dotenv import load_dotenv
from typing import Optional
from dataclasses import dataclass
from langchain_postgres import PGVector
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

load_dotenv()

# Configuration.
@dataclass
class Config:
    env_name: str = os.getenv("ENV_NAME", "local")
    if env_name == "local":
        db_url = os.getenv("LOCAL_DB_URL")
    elif env_name == "dev":
        db_url = os.getenv("SUPABASE_DB_URL")
    else:
        raise ValueError(f"Unknown ENV_NAME: {env_name}")

    collection_name: str = "ProductionCollection"

    embeddings_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o-mini"
    temperature: float = 0.7

    # search settings
    default_k: int = 5
    min_similarity: float = 0.75


class RAGService:
    """ A simple production level service for performing retrieval-augmented generation (RAG) using PostgreSQL and pgvector."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self._vectorstore = None
        self._chat_model = None
        self._chain = None

    @property
    def vectorstore(self) -> PGVector:
        if self._vectorstore is None:
            embeddings = OpenAIEmbeddings(model=self.config.embeddings_model)
            self._vectorstore = PGVector(
                embeddings=embeddings,
                collection_name=self.config.collection_name,
                connection=self.config.db_url,
                use_jsonb=True,  # Use JSONB for storing vectors
            )
        return self._vectorstore

    @property
    def chain(self):
        """Lazy Initialization of the RAG chain."""
        if self._chain is None:
            self._chain = self._create_chain()
        return self._chain

    def _create_chain(self):
        """ Create a simple RAG Chain"""
        retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": self.config.default_k}
        )

        llm = ChatOpenAI(
            model=self.config.chat_model,
            temperature=self.config.temperature
        )

        prompt_template = ChatPromptTemplate.from_template(
            """
            You are a helpful assistant that answers questions based on the provided context.

            Context:
            {context}

            Question: {question}

            Answer concisely and accurately. If the context does not contain relevent information, 
            say "I don't have enough information to answer that question."
            """
        )

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        return (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt_template
            | llm
            | StrOutputParser()
        )

    def search(
            self, 
            query:str, 
            k: Optional[int] = None, 
            filter: Optional[dict] = None) -> list[tuple[Document, float]]:
        """Search for relevant documents based on the query."""

        search_kwargs = {"k": k or self.config.default_k}
        if filter:
            search_kwargs["filter"] = filter

        return self.vectorstore.similarity_search_with_score(query, **search_kwargs)

    def add_documents(self, documents: list[Document]):
        """Add documents to the vector store."""
        return self.vectorstore.add_documents(documents)

    def ask(self, question: str):
        """Ask a question and get an answer based on the context retrieved from the vector store."""
        return self.chain.invoke(question)

    def ask_with_sources(self, question: str) -> dict:
        """Ask a question and return sources"""
        docs_with_scores = self.search(question)

        answer = self.ask(question)

        return {
                "answer": answer, 
                "sources": [
                        {
                            "context": doc.page_content,
                            "metadata": doc.metadata,
                            "score": score
                        }
                        for doc, score in docs_with_scores
                    ],
               }

def main():
    print("=" * 60)
    print("Starting RAG Service...")
    print("=" * 60)

    rag_service = RAGService()
    print("RAG Service initialized successfully.")

    print("Adding sample documents to the vector store...")
    sample_docs = [
        Document(
            page_content="pgvector is a PostgreSQL extension for vector similarity search. It supports exact and approximate nearest neighbor search.",
            metadata={"source": "docs", "topic": "pgvector"},
        ),
        Document(
            page_content="HNSW indexes provide fast approximate nearest neighbor search with configurable accuracy through ef_search parameter.",
            metadata={"source": "docs", "topic": "indexing"},
        ),
        Document(
            page_content="For production deployments, use connection pooling to efficiently manage database connections and avoid exhausting limits.",
            metadata={"source": "best-practices", "topic": "production"},
        ),
    ]
    ids = rag_service.add_documents(sample_docs)

    # Test search
    print("\n🔍 Testing search...")
    results = rag_service.search("How do I make pgvector faster?", k=2)
    for doc, score in results:
        print(f"   Score: {score:.4f} - {doc.page_content[:50]}...")

    # Test RAG
    print("\n❓ Testing RAG...")
    question = "What is pgvector and how do I use it?"
    response = rag_service.ask_with_sources(question)

    print(f"\nQuestion: {question}")
    print(f"\nAnswer: {response['answer']}")
    print(f"\nSources used: {len(response['sources'])}")

    print("\n" + "=" * 60)
    print("✅ Production RAG service demo complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
