
import argparse

from src.config import supabase, SUPABASE_BUCKET
from src.extract import SOURCE_FILE
from src.register_batch import calculate_file_hash


def upload_source_file(batch_id):

    # 1. Verify source file
    if not SOURCE_FILE.exists():
        raise FileNotFoundError(SOURCE_FILE)

    # 2. Calculate file hash
    file_hash = calculate_file_hash(SOURCE_FILE)

    # 3. Retrieve existing batch
    result = (
        supabase
        .table("ingestion_batches")
        .select("batch_id, file_sha256, status")
        .eq("batch_id", batch_id)
        .execute()
    )

    if not result.data:
        raise ValueError("Ingestion batch not found!")

    batch = result.data[0]

    # 4. Verify file integrity
    if batch["file_sha256"] != file_hash:
        raise ValueError(
            "Source file does not match registered batch!"
        )

    # 5. Define Storage path
    storage_path = (
        f"source/{batch_id}/{SOURCE_FILE.name}"
    )

    # 6. Upload original file
    with open(SOURCE_FILE, "rb") as file:

        supabase.storage.from_(
            SUPABASE_BUCKET
        ).upload(
            path=storage_path,
            file=file,
            file_options={
                "content-type":
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                "upsert": "true"
            }
        )

    # 7. Update ingestion batch
    update_result = (
        supabase
        .table("ingestion_batches")
        .update({
            "storage_path": storage_path
        })
        .eq("batch_id", batch_id)
        .execute()
    )

    if not update_result.data:
        raise RuntimeError(
            "File uploaded, but batch metadata update failed."
        )

    print("Source file uploaded successfully!")
    print("Batch ID:", batch_id)
    print("Storage bucket:", SUPABASE_BUCKET)
    print("Storage path:", storage_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch-id",
        required=True
    )

    args = parser.parse_args()

    upload_source_file(args.batch_id)
    