import argparse

from src.extract import extract_data, save_data as save_extracted
from src.load import load_batch
from src.register_batch import register_batch
from src.transform import save_data as save_transformed
from src.transform import transform_with_issues
from src.upload_source import upload_source_file


def run_pipeline(batch_id=None, upload=True):
    if batch_id is None:
        batch_id = register_batch()

    if upload:
        upload_source_file(batch_id)

    extracted = extract_data()
    save_extracted(extracted)

    clean_df, issues_df = transform_with_issues()
    save_transformed(clean_df)

    summary = load_batch(batch_id, clean_df, issues_df)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--batch-id",
        help="Load into an existing batch instead of registering a new one",
    )
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="Skip uploading the source file to storage",
    )
    args = parser.parse_args()

    summary = run_pipeline(
        batch_id=args.batch_id,
        upload=not args.skip_upload,
    )

    print("Pipeline completed successfully!")
    print("Batch ID:", summary["batch_id"])
    print("Rows read:", summary["rows_read"])
    print("Rows loaded:", summary["rows_loaded"])
    print("Rows rejected:", summary["rows_rejected"])
    print("Quality issue records:", summary["quality_issues"])


if __name__ == "__main__":
    main()
