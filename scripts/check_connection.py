import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import supabase, SUPABASE_BUCKET


def test_database():

    response = (
        supabase
        .table("ingestion_batches")
        .select("batch_id")
        .limit(1)
        .execute()
    )

    print("Database connection successful!")


def test_storage():

    response = (
        supabase.storage
        .from_(SUPABASE_BUCKET)
        .list()
    )

    print("Storage connection successful!")
    print("Files visible:", len(response))


if __name__ == "__main__":

    try:
        test_database()
        test_storage()

        print("\nSupabase integration is working!")

    except Exception as error:
        print("Connection failed:", error)