import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import supabase, SUPABASE_BUCKET


def test_upload():

    file_path = Path(__file__).with_name("storage_test.txt")

    if not file_path.exists():
        file_path.write_text("Supabase storage test\n", encoding="utf-8")

    storage_path = "diagnostics/storage_test.txt"

    try:

        with open(file_path, "rb") as file:

            response = (
                supabase
                .storage
                .from_(SUPABASE_BUCKET)
                .upload(
                    path=storage_path,
                    file=file,
                    file_options={
                        "content-type": "text/plain",
                        "upsert": "true"
                    }
                )
            )

        print("Storage upload successful!")
        print("Bucket:", SUPABASE_BUCKET)
        print("File path:", storage_path)
        print("Response:", response)

    except Exception as error:

        print("Storage upload failed!")
        print(type(error).__name__)
        print(str(error))


if __name__ == "__main__":
    test_upload()