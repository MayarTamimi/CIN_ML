
import hashlib

from src.extract import extract_data, SOURCE_FILE
from src.config import supabase, SUPABASE_BUCKET


def calculate_file_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(4096),
            b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def register_batch():

    data = extract_data()

    file_hash = calculate_file_hash(SOURCE_FILE)

    batch_data = {
        "source_file_name": SOURCE_FILE.name,
        "storage_bucket": SUPABASE_BUCKET,
        "file_sha256": file_hash,
        "pipeline_version": "0.1.0",
        "status": "pending",
        "rows_read": len(data),
        "rows_loaded": 0,
        "rows_rejected": 0
    }

    response = (
        supabase
        .table("ingestion_batches")
        .insert(batch_data)
        .execute()
    )

    if not response.data:
        raise RuntimeError(
            "Failed to register ingestion batch"
        )

    batch = response.data[0]

    print("Batch registered successfully!")
    print("Batch ID:", batch["batch_id"])
    print("Source:", batch["source_file_name"])
    print("Rows:", batch["rows_read"])
    print("Status:", batch["status"])

    return batch["batch_id"]


if __name__ == "__main__":
    register_batch()
