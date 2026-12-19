import os

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()

# Get this from Supabase Dashboard > Project Settings > Database.
SUPABASE_URL = os.getenv("SUPABASE_DATABASE_URL")

# Use a local PostgreSQL database when Supabase is not configured.
DATABASE_URL = SUPABASE_URL or os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://postgres:postgres@localhost:5432/postgres",
)

# Supabase's connection string usually uses "postgresql://"; langchain-postgres
# uses psycopg 3 through SQLAlchemy.
if DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = DATABASE_URL.replace(
        "postgresql://", "postgresql+psycopg://", 1
    )


def create_vector_store() -> PGVector:
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    return PGVector(
        embeddings=embeddings,
        collection_name="langchain_documents",
        connection=DATABASE_URL,
        use_jsonb=True,
    )


if __name__ == "__main__":
    create_vector_store()
    print("Connected to PostgreSQL and initialized the LangChain vector store.")