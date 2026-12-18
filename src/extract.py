from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_FILE = PROJECT_ROOT / "data" / "raw" / "CIN_organized final.xlsx"
OUTPUT_FILE = PROJECT_ROOT / "data" / "extracted" / "cin_data.csv"
SOURCE_SHEET = "Sheet1"

COLUMN_NAMES = {
    "ID": "patient_id",
    "Age": "age",
    "Ct date": "ct_date",
    "SEX": "sex",
    "WEIGHT": "weight",
    "eGFR": "egfr",
    "Diabetes (Yes/No)": "diabetes",
    "Hypertension (Yes/No)": "hypertension",
    "Heart_Failure (Yes/No)": "heart_failure",
    "CKD (Yes/No)": "ckd",
    "Coronary artery disease (YSE/NO)": "coronary_artery_disease",
    "Peripheral vascular disease (YES/NO)": "peripheral_vascular_disease",
    "Liver failure (YES/NO)": "liver_failure",
    "Anemia (YES/NO)": "anemia",
    "cerebrovascular disease": "cerebrovascular_disease",
    "dyslipidemia": "dyslipidemia",
    "smoking status(smoker)": "smoking_status",
    "CT_Type": "ct_type",
    "CT_Indication_Group": "ct_indication_group",
    "Contrast_Volume_mL": "contrast_volume_ml",
    "Baseline_SCr_mg_dL": "baseline_scr_mg_dl",
    "Earliest post-CT creatinine": "earliest_post_ct_creatinine",
    "Peak creatinine within 24\u201396 hours after CT": "peak_creatinine_24_96h",
    "CIN General criteria": "cin_general_criteria",
    "KIDGO Criteria": "kdigo_criteria",
    "PC-AKI (Manual Y/N)": "pc_aki_manual",
    "Prior_Kidney_Transplant (Yes/No)": "prior_kidney_transplant",
    "Discharge_SCr_mg_dL": "discharge_scr_mg_dl",
    "Persistent_Renal_Dysfunction_at_Discharge /at day 30 (yes/no)": "persistent_renal_dysfunction_day30",
    "Death_within 30 days (yes/no)": "death_within_30_days",
    "New_RRT (Dialysis)_within_30d (Yes/No)": "new_rrt_dialysis_within_30_days",
    "make30 (yes/no)": "make30",
}


def extract_data(source_file=SOURCE_FILE, sheet_name=SOURCE_SHEET):
    data = pd.read_excel(source_file, sheet_name=sheet_name)
    data = data.rename(columns=COLUMN_NAMES)
    data = data.dropna(how="all")
    return data


def save_data(data, output_file=OUTPUT_FILE):
    output_file.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_file, index=False)
    return output_file


def main():
    data = extract_data()
    output_file = save_data(data)
    print(f"Extracted {len(data)} rows and {len(data.columns)} columns")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    main()
