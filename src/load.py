import argparse
import datetime
import math

import pandas as pd

from src.config import supabase
from src.extract import SOURCE_FILE, SOURCE_SHEET
from src.transform import transform_with_issues

CHUNK_SIZE = 500
_UNSET = object()


def _to_json_safe(value):
    if value is None:
        return None
    if isinstance(value, (dict, list, tuple)):
        return value
    if isinstance(value, (pd.Timestamp, datetime.datetime, datetime.date)):
        return value.isoformat()
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except (AttributeError, ValueError):
            pass
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _get_max_id(table_name, pk_column):
    result = (
        supabase
        .table(table_name)
        .select(pk_column)
        .order(pk_column, desc=True)
        .limit(1)
        .execute()
    )
    if result.data:
        return int(result.data[0][pk_column])
    return 0


def insert_chunked(table_name, records, pk_column=None, chunk_size=CHUNK_SIZE):
    inserted = 0
    next_id = None
    for start in range(0, len(records), chunk_size):
        chunk = records[start:start + chunk_size]
        if next_id is not None and pk_column:
            for offset, record in enumerate(chunk):
                record[pk_column] = next_id + offset
            next_id += len(chunk)
        try:
            supabase.table(table_name).insert(chunk).execute()
        except Exception as error:
            message = str(error).lower()
            needs_pk = (
                pk_column
                and next_id is None
                and "null value" in message
                and pk_column.lower() in message
            )
            if not needs_pk:
                raise
            next_id = _get_max_id(table_name, pk_column) + 1
            for offset, record in enumerate(chunk):
                record[pk_column] = next_id + offset
            next_id += len(chunk)
            supabase.table(table_name).insert(chunk).execute()
        inserted += len(chunk)
    return inserted


def get_batch(batch_id):
    result = (
        supabase
        .table("ingestion_batches")
        .select("*")
        .eq("batch_id", batch_id)
        .execute()
    )
    if not result.data:
        raise ValueError(f"Ingestion batch not found: {batch_id}")
    return result.data[0]


def clear_batch_data(batch_id):
    for table_name in [
        "cin_patients",
        "raw_ct_rows",
        "data_quality_issues",
    ]:
        (
            supabase
            .table(table_name)
            .delete()
            .eq("batch_id", batch_id)
            .execute()
        )


def load_raw_rows(batch_id):
    raw_df = pd.read_excel(SOURCE_FILE, sheet_name=SOURCE_SHEET)
    records = []
    for offset, (_, row) in enumerate(raw_df.iterrows()):
        source_id = _to_json_safe(row["ID"])
        records.append({
            "batch_id": batch_id,
            "source_sheet": SOURCE_SHEET,
            "source_row_number": offset + 2,
            "source_id": str(source_id),
            "raw_record": {
                column: _to_json_safe(row[column])
                for column in raw_df.columns
            },
        })
    return insert_chunked("raw_ct_rows", records, pk_column="raw_row_id")


def load_clean_rows(batch_id, clean_df):
    records = []
    for _, row in clean_df.iterrows():
        record = {
            "batch_id": batch_id,
            "source_sheet": SOURCE_SHEET,
        }
        for column in clean_df.columns:
            value = row[column]
            if column == "ct_date" and pd.notna(value):
                record[column] = pd.Timestamp(value).date().isoformat()
            else:
                record[column] = _to_json_safe(value)
        records.append(record)
    return insert_chunked("cin_patients", records)


def load_quality_issues(batch_id, issues_df):
    records = []
    for _, row in issues_df.iterrows():
        records.append({
            "batch_id": batch_id,
            "source_sheet": row["source_sheet"],
            "source_row_number": int(row["source_row_number"]),
            "source_id": row["source_id"],
            "column_name": row["column_name"],
            "issue_code": row["issue_code"],
            "issue_message": row["issue_message"],
            "severity": row["severity"],
            "raw_value": _to_json_safe(row["raw_value"]),
        })
    return insert_chunked(
        "data_quality_issues", records, pk_column="issue_id"
    )


def update_batch(
    batch_id,
    status=_UNSET,
    rows_read=_UNSET,
    rows_loaded=_UNSET,
    rows_rejected=_UNSET,
    error_message=_UNSET,
    completed=_UNSET,
):
    payload = {}
    if status is not _UNSET:
        payload["status"] = status
    if rows_read is not _UNSET:
        payload["rows_read"] = rows_read
    if rows_loaded is not _UNSET:
        payload["rows_loaded"] = rows_loaded
    if rows_rejected is not _UNSET:
        payload["rows_rejected"] = rows_rejected
    if error_message is not _UNSET:
        payload["error_message"] = error_message
    if completed is not _UNSET:
        payload["completed_at"] = (
            datetime.datetime.now(datetime.timezone.utc).isoformat()
            if completed else None
        )
    if payload:
        (
            supabase
            .table("ingestion_batches")
            .update(payload)
            .eq("batch_id", batch_id)
            .execute()
        )
    return payload


def count_rejected_rows(issues_df):
    errors = issues_df[issues_df["severity"] == "error"]
    return int(errors["source_row_number"].nunique())


def load_batch(batch_id, clean_df=None, issues_df=None):
    get_batch(batch_id)
    update_batch(batch_id, status="processing", error_message=None)

    try:
        clear_batch_data(batch_id)

        if clean_df is None or issues_df is None:
            clean_df, issues_df = transform_with_issues()
        raw_count = load_raw_rows(batch_id)
        clean_count = load_clean_rows(batch_id, clean_df)
        issue_count = load_quality_issues(batch_id, issues_df)
        rejected_count = count_rejected_rows(issues_df)

        update_batch(
            batch_id,
            status="completed",
            rows_read=raw_count,
            rows_loaded=clean_count,
            rows_rejected=rejected_count,
            error_message=None,
            completed=True,
        )
    except Exception as error:
        update_batch(
            batch_id,
            status="failed",
            error_message=str(error),
        )
        raise

    return {
        "batch_id": batch_id,
        "rows_read": raw_count,
        "rows_loaded": clean_count,
        "rows_rejected": rejected_count,
        "quality_issues": issue_count,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-id", required=True)
    args = parser.parse_args()

    summary = load_batch(args.batch_id)

    print("Load completed successfully!")
    print("Batch ID:", summary["batch_id"])
    print("Rows read:", summary["rows_read"])
    print("Rows loaded (clean):", summary["rows_loaded"])
    print("Rows rejected:", summary["rows_rejected"])
    print("Quality issue records:", summary["quality_issues"])


if __name__ == "__main__":
    main()
