from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "data" / "extracted" / "cin_data.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "transformed" / "cin_data_clean.csv"

BINARY_COLUMNS = [
    "diabetes",
    "hypertension",
    "heart_failure",
    "ckd",
    "coronary_artery_disease",
    "peripheral_vascular_disease",
    "liver_failure",
    "anemia",
    "cerebrovascular_disease",
    "dyslipidemia",
    "smoking_status",
    "prior_kidney_transplant",
    "persistent_renal_dysfunction_day30",
    "death_within_30_days",
    "new_rrt_dialysis_within_30_days",
    "make30",
    "pc_aki_manual",
]

NUMERIC_COLUMNS = [
    "weight",
    "egfr",
    "contrast_volume_ml",
    "baseline_scr_mg_dl",
    "earliest_post_ct_creatinine",
    "peak_creatinine_24_96h",
    "discharge_scr_mg_dl",
]

YES_NO_MAP = {
    "yes": True,
    "no": False,
}

SEX_MAP = {
    1: "male",
    2: "female",
}

CIN_MAP = {
    "cin": True,
    "no cin": False,
}

KDIGO_MAP = {
    "aki": True,
    "no aki": False,
}

KEY_COLUMNS = [
    "pc_aki_manual",
    "earliest_post_ct_creatinine",
]

KDIGO_DELTA_THRESHOLD = 0.3
KDIGO_RATIO_THRESHOLD = 1.5


def load_extracted(input_file=INPUT_FILE):
    if not input_file.exists():
        raise FileNotFoundError(input_file)
    return pd.read_csv(input_file)


def drop_incomplete(data):
    return data.dropna(subset=KEY_COLUMNS).reset_index(drop=True)


def normalize_binary_columns(data):
    for column in BINARY_COLUMNS:
        data[column] = (
            data[column]
            .astype("string")
            .str.strip()
            .str.lower()
            .map(YES_NO_MAP)
            .astype(bool)
        )
    return data


def normalize_clinical_labels(data):
    data["cin_general"] = (
        data["cin_general_criteria"]
        .astype("string")
        .str.strip()
        .str.lower()
        .map(CIN_MAP)
        .astype(bool)
    )
    data["kdigo_aki"] = (
        data["kdigo_criteria"]
        .astype("string")
        .str.strip()
        .str.lower()
        .map(KDIGO_MAP)
        .astype(bool)
    )
    return data.drop(columns=["cin_general_criteria", "kdigo_criteria"])


def map_sex(data):
    data["sex"] = data["sex"].map(SEX_MAP)
    return data


def cast_types(data):
    data["patient_id"] = data["patient_id"].astype(str)
    data["age"] = data["age"].astype(int)
    data["ct_date"] = pd.to_datetime(data["ct_date"])
    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    return data


def derive_features(data):
    data["creatinine_delta"] = (
        data["peak_creatinine_24_96h"] - data["baseline_scr_mg_dl"]
    )
    data["creatinine_ratio"] = (
        data["peak_creatinine_24_96h"] / data["baseline_scr_mg_dl"]
    )
    data["derived_cin"] = (
        (data["creatinine_delta"] >= KDIGO_DELTA_THRESHOLD)
        | (data["creatinine_ratio"] >= KDIGO_RATIO_THRESHOLD)
    )
    data["cin_label_agreement"] = data["derived_cin"] == data["cin_general"]
    data["kdigo_label_agreement"] = data["derived_cin"] == data["kdigo_aki"]
    return data


def transform_data(input_file=INPUT_FILE):
    data = load_extracted(input_file)
    data = drop_incomplete(data)
    data = normalize_binary_columns(data)
    data = normalize_clinical_labels(data)
    data = map_sex(data)
    data = cast_types(data)
    data = derive_features(data)
    return data


def save_data(data, output_file=OUTPUT_FILE):
    output_file.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_file, index=False)
    return output_file


def main():
    raw = load_extracted()
    data = transform_data()
    output_file = save_data(data)

    rows_dropped = len(raw) - len(data)
    cin_agreement = data["cin_label_agreement"].mean() * 100
    kdigo_agreement = data["kdigo_label_agreement"].mean() * 100

    print(f"Transformed {len(raw)} rows -> {len(data)} rows")
    print(f"Rows dropped (incomplete): {rows_dropped}")
    print(f"Columns: {len(data.columns)}")
    print(f"CIN label agreement: {cin_agreement:.1f}%")
    print(f"KDIGO label agreement: {kdigo_agreement:.1f}%")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    main()
