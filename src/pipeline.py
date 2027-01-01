import argparse

from src.build_dataset import build_ml_dataset, save_ml_dataset
from src.extract import extract_data, save_data as save_extracted
from src.load import load_batch
from src.register_batch import register_batch
from src.transform import save_data as save_transformed
from src.transform import transform_with_issues
from src.upload_source import upload_source_file


def run_pipeline(batch_id=None, upload=True, export_ml=True):
    if batch_id is None:
        batch_id = register_batch()

    if upload:
        upload_source_file(batch_id)

    extracted = extract_data()
    save_extracted(extracted)

    clean_df, issues_df = transform_with_issues()
    save_transformed(clean_df)

    summary = load_batch(batch_id, clean_df, issues_df)

    if export_ml:
        ml_dataset = build_ml_dataset(clean_df)
        ml_files = save_ml_dataset(ml_dataset)
        metadata = ml_dataset["metadata"]
        summary["ml_dataset"] = {
            "feature_set_version": metadata["feature_set_version"],
            "rows": metadata["rows"],
            "features": metadata["feature_count"],
            "target_positives": metadata["target"]["positives"],
            "features_file": ml_files["features_file"],
            "targets_file": ml_files["targets_file"],
            "manifest_file": ml_files["manifest_file"],
            "dataset_sha256": ml_files["dataset_sha256"],
        }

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
    parser.add_argument(
        "--skip-ml-export",
        action="store_true",
        help="Skip exporting the leakage-safe ML dataset",
    )
    args = parser.parse_args()

    summary = run_pipeline(
        batch_id=args.batch_id,
        upload=not args.skip_upload,
        export_ml=not args.skip_ml_export,
    )

    print("Pipeline completed successfully!")
    print("Batch ID:", summary["batch_id"])
    print("Rows read:", summary["rows_read"])
    print("Rows loaded:", summary["rows_loaded"])
    print("Rows rejected:", summary["rows_rejected"])
    print("Quality issue records:", summary["quality_issues"])
    if "ml_dataset" in summary:
        print("ML dataset rows:", summary["ml_dataset"]["rows"])
        print("ML features:", summary["ml_dataset"]["features"])
        print("ML feature version:", summary["ml_dataset"]["feature_set_version"])
        print("ML manifest:", summary["ml_dataset"]["manifest_file"])


if __name__ == "__main__":
    main()
