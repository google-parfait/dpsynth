# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Per-patient multi-table feature summarization for MIMIC-IV readmission.

Demonstrates Stage 1 of the summarize-and-synthesize pattern for complex
multi-table records where direct tabular synthesis does not apply. Reduces 9
relational MIMIC-IV hospital tables into a single validated 36-feature Pydantic
row per patient using strictly within-patient transformations (preserving
patient-level sensitivity = 1), exports the inferred DPSynth domain YAML, and
writes a flat CSV table ready for ``tabular_synthesis.py``.

The specific feature set here is for demonstration purposes, illustrating the
flexibility of DPSynth when you are not bound to a fixed schema. Because you
control both the Pydantic schema and the per-patient feature extraction logic,
you can tailor the summarized attributes directly to your downstream task
before passing the resulting table to DP synthesis.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import pathlib
from typing import Any, Literal, cast

from absl import app
from absl import flags
from absl import logging
import dpsynth
from dpsynth.adapters import pydantic as pydantic_adapter
import numpy as np
import pandas as pd
import pydantic
import simple_parsing

RaceGroup = Literal['white', 'black', 'hispanic', 'asian', 'other']
InsuranceGroup = Literal['Medicare', 'Medicaid', 'Private', 'Other']
AdmissionType = Literal[
    'Emergency', 'Urgent', 'Elective', 'Observation', 'Other'
]
DischargeLocation = Literal['Home', 'Snf', 'Rehab', 'Hospice', 'Other']
BinaryFlag = Literal[0, 1]
DrgScore = Literal[1, 2, 3, 4]


class AdmissionsFeatures(pydantic.BaseModel):
  """Master stay boundaries, routing, and future readmission target label."""

  future_readmission: BinaryFlag = 0
  race_group: RaceGroup = 'other'
  insurance_group: InsuranceGroup = 'Other'
  los_hospital_days: float = 0.0
  had_ed_stay: BinaryFlag = 0
  ed_stay_hours: float = 0.0
  admission_type: AdmissionType = 'Other'
  discharge_location: DischargeLocation = 'Other'


class PatientsFeatures(pydantic.BaseModel):
  """Baseline patient demographics."""

  gender_female: BinaryFlag = 0
  anchor_age: int = 50


class DrgFeatures(pydantic.BaseModel):
  """APR-DRG illness severity and mortality risk scores (1-4)."""

  drg_severity: DrgScore | None = None
  drg_mortality: DrgScore | None = None


class ProceduresFeatures(pydantic.BaseModel):
  """Inpatient ICD procedure summary."""

  had_procedure: BinaryFlag = 0
  total_procedures_count: int = 0


class DiagnosesFeatures(pydantic.BaseModel):
  """Diagnostic complexity count and key comorbidity indicators."""

  total_diagnoses_count: int = 0
  diag_hypertension: BinaryFlag = 0
  diag_heart_failure: BinaryFlag = 0
  diag_diabetes: BinaryFlag = 0
  diag_acute_kidney_injury: BinaryFlag = 0
  diag_atrial_fibrillation: BinaryFlag = 0


class PrescriptionsFeatures(pydantic.BaseModel):
  """Polypharmacy order burden and high-risk medication indicators."""

  total_prescriptions_count: int = 0
  rx_insulin: BinaryFlag = 0
  rx_furosemide: BinaryFlag = 0
  rx_metoprolol: BinaryFlag = 0
  rx_heparin: BinaryFlag = 0
  rx_vancomycin: BinaryFlag = 0


class MicrobiologyFeatures(pydantic.BaseModel):
  """Microbiological culture count and pathogen positivity."""

  micro_cultures_count: int = 0
  micro_positive_culture: BinaryFlag = 0


class IcuFeatures(pydantic.BaseModel):
  """Critical care exposure indicator and cumulative ICU length of stay."""

  was_in_icu: BinaryFlag = 0
  icu_los_total_days: float = 0.0


class LabFeatures(pydantic.BaseModel):
  """Representative inpatient chemistry and hematology panel summaries."""

  creatinine_mean: float | None = None
  glucose_mean: float | None = None
  hemoglobin_mean: float | None = None
  wbc_mean: float | None = None
  sodium_mean: float | None = None
  potassium_mean: float | None = None


class AdmissionSummary(pydantic.BaseModel):
  """Single-row per-patient hospital admission summary across MIMIC tables."""

  admissions: AdmissionsFeatures = AdmissionsFeatures()
  patients: PatientsFeatures = PatientsFeatures()
  drgcodes: DrgFeatures = DrgFeatures()
  procedures_icd: ProceduresFeatures = ProceduresFeatures()
  diagnoses_icd: DiagnosesFeatures = DiagnosesFeatures()
  prescriptions: PrescriptionsFeatures = PrescriptionsFeatures()
  microbiologyevents: MicrobiologyFeatures = MicrobiologyFeatures()
  icustays: IcuFeatures = IcuFeatures()
  labevents: LabFeatures = LabFeatures()


# Static public bounds passed to infer_domain rather than derived from private
# data; DPSynth clips out-of-range values during tabular synthesis.
_NUMERICAL_BOUNDS = {
    'admissions.los_hospital_days': (0.0, 60.0),
    'admissions.ed_stay_hours': (0.0, 72.0),
    'patients.anchor_age': (18, 100),
    'procedures_icd.total_procedures_count': (0, 30),
    'diagnoses_icd.total_diagnoses_count': (0, 40),
    'prescriptions.total_prescriptions_count': (0, 100),
    'microbiologyevents.micro_cultures_count': (0, 30),
    'icustays.icu_los_total_days': (0.0, 30.0),
    'labevents.creatinine_mean': (0.2, 15.0),
    'labevents.glucose_mean': (40.0, 500.0),
    'labevents.hemoglobin_mean': (4.0, 20.0),
    'labevents.wbc_mean': (0.5, 50.0),
    'labevents.sodium_mean': (115.0, 165.0),
    'labevents.potassium_mean': (2.0, 8.0),
}

_TABLE_PATHS = {
    'admissions': 'hosp/admissions.csv.gz',
    'patients': 'hosp/patients.csv.gz',
    'drgcodes': 'hosp/drgcodes.csv.gz',
    'procedures_icd': 'hosp/procedures_icd.csv.gz',
    'diagnoses_icd': 'hosp/diagnoses_icd.csv.gz',
    'prescriptions': 'hosp/prescriptions.csv.gz',
    'microbiologyevents': 'hosp/microbiologyevents.csv.gz',
    'icustays': 'icu/icustays.csv.gz',
    'labevents': 'hosp/labevents.csv.gz',
}

_TABLE_COLUMNS = {
    'admissions': [
        'subject_id',
        'hadm_id',
        'admittime',
        'dischtime',
        'edregtime',
        'edouttime',
        'admission_type',
        'discharge_location',
        'insurance',
        'race',
        'hospital_expire_flag',
    ],
    'patients': ['subject_id', 'gender', 'anchor_age'],
    'drgcodes': ['subject_id', 'hadm_id', 'drg_severity', 'drg_mortality'],
    'procedures_icd': ['subject_id', 'hadm_id'],
    'diagnoses_icd': ['subject_id', 'hadm_id', 'icd_code'],
    'prescriptions': ['subject_id', 'hadm_id', 'drug'],
    'microbiologyevents': ['subject_id', 'hadm_id', 'org_name'],
    'icustays': ['subject_id', 'hadm_id', 'los'],
    'labevents': ['subject_id', 'hadm_id', 'itemid', 'valuenum'],
}

# ICD-10 and ICD-9 code prefixes for common inpatient comorbidities.
_DIAG_PREFIXES = {
    'diag_hypertension': ('I10', '401'),
    'diag_heart_failure': ('I50', '428'),
    'diag_diabetes': ('E11', '250'),
    'diag_acute_kidney_injury': ('N17', '584'),
    'diag_atrial_fibrillation': ('I48', '4273'),
}

_RX_MAP = {
    'insulin': 'rx_insulin',
    'furosemide': 'rx_furosemide',
    'metoprolol': 'rx_metoprolol',
    'heparin': 'rx_heparin',
    'vancomycin': 'rx_vancomycin',
}

_LAB_ITEMIDS = {
    50912: 'creatinine_mean',
    50931: 'glucose_mean',
    51222: 'hemoglobin_mean',
    51301: 'wbc_mean',
    50983: 'sodium_mean',
    50971: 'potassium_mean',
}


@dataclasses.dataclass(frozen=True)
class Config:
  """Command-line configuration for MIMIC-IV per-patient summarization.

  Attributes:
    mimic_dir: Directory containing the downloaded MIMIC-IV tables.
    output_path: Path where the summarized patient CSV table is written.
    domain_path: Path where the inferred DPSynth domain YAML is written.
    seed: Optional random seed for per-patient admission sampling.
  """

  mimic_dir: str = 'datasets/mimic'
  output_path: str = 'datasets/mimic_summaries.csv'
  domain_path: str = 'datasets/mimic_domain.yaml'
  seed: int | None = None


def _load_mimic_tables(mimic_dir: str) -> dict[str, pd.DataFrame]:
  """Loads the required MIMIC-IV columns from mimic_dir."""
  root = pathlib.Path(mimic_dir)
  tables: dict[str, pd.DataFrame] = {}
  for name, rel_path in _TABLE_PATHS.items():
    path = root / rel_path
    usecols = _TABLE_COLUMNS[name]
    if name == 'labevents':
      # Stream and filter labevents in chunks so full MIMIC-IV fits in memory.
      chunks = [
          chunk[chunk['itemid'].isin(_LAB_ITEMIDS)]
          for chunk in pd.read_csv(path, usecols=usecols, chunksize=500_000)
      ]
      tables[name] = pd.concat(chunks, ignore_index=True)
    else:
      tables[name] = pd.read_csv(path, usecols=usecols)
  return tables


def _clean_race(val: Any) -> RaceGroup:
  """Maps raw MIMIC-IV race strings to coarse RaceGroup categories."""
  s = str(val).upper()
  if 'WHITE' in s:
    return 'white'
  if 'BLACK' in s:
    return 'black'
  if 'HISPANIC' in s or 'LATINO' in s:
    return 'hispanic'
  if 'ASIAN' in s:
    return 'asian'
  return 'other'


def _clean_insurance(val: Any) -> InsuranceGroup:
  """Maps raw insurance strings to InsuranceGroup categories."""
  s = str(val or 'Other').strip().capitalize()
  if s in ('Medicare', 'Medicaid', 'Private'):
    return cast(InsuranceGroup, s)
  return 'Other'


def _clean_admission_type(val: Any) -> AdmissionType:
  """Maps raw MIMIC-IV admission_type strings to AdmissionType categories."""
  s = str(val).upper()
  if 'EMER' in s:
    return 'Emergency'
  if 'URGENT' in s:
    return 'Urgent'
  if 'ELECTIVE' in s or 'SURGICAL' in s:
    return 'Elective'
  if 'OBSERVATION' in s:
    return 'Observation'
  return 'Other'


def _clean_discharge_location(val: Any) -> DischargeLocation:
  """Maps raw discharge_location strings to DischargeLocation categories."""
  s = str(val).upper()
  if 'HOME' in s:
    return 'Home'
  if 'SKILLED NURSING' in s or 'SNF' in s:
    return 'Snf'
  if 'REHAB' in s:
    return 'Rehab'
  if 'HOSPICE' in s:
    return 'Hospice'
  return 'Other'


def summarize_patient(
    patient_tables: Mapping[str, pd.DataFrame],
    rng: np.random.Generator,
) -> AdmissionSummary:
  """Summarizes a single patient's tables into one AdmissionSummary record."""
  # Sample one index admission per patient and derive the longitudinal
  # readmission label (survived discharge and has a subsequent stay).
  adm_df = patient_tables['admissions'].sort_values('admittime')
  idx = int(rng.integers(len(adm_df)))
  adm = adm_df.iloc[idx]
  hadm_id = adm['hadm_id']
  readmitted = int(idx < len(adm_df) - 1 and adm['hospital_expire_flag'] == 0)

  # Stay length and emergency department duration for the sampled admission.
  admit_dt = pd.to_datetime(adm['admittime'])
  disch_dt = pd.to_datetime(adm['dischtime'])
  los_days = max(0.0, (disch_dt - admit_dt).total_seconds() / 86400.0)
  had_ed = int(pd.notna(adm['edregtime']))
  ed_hours = 0.0
  if had_ed and pd.notna(adm['edouttime']):
    ed_in = pd.to_datetime(adm['edregtime'])
    ed_out = pd.to_datetime(adm['edouttime'])
    ed_hours = max(0.0, (ed_out - ed_in).total_seconds() / 3600.0)
  admissions = AdmissionsFeatures(
      future_readmission=cast(BinaryFlag, readmitted),
      race_group=_clean_race(adm.get('race')),
      insurance_group=_clean_insurance(adm.get('insurance')),
      los_hospital_days=round(los_days, 3),
      had_ed_stay=cast(BinaryFlag, had_ed),
      ed_stay_hours=round(ed_hours, 2),
      admission_type=_clean_admission_type(adm.get('admission_type')),
      discharge_location=_clean_discharge_location(
          adm.get('discharge_location')
      ),
  )

  # Baseline patient demographics.
  pat = patient_tables['patients'].iloc[0]
  patients = PatientsFeatures(
      gender_female=cast(BinaryFlag, int(pat['gender'] == 'F')),
      anchor_age=int(pat['anchor_age']),
  )

  # Highest APR-DRG severity and mortality scores recorded during this stay.
  drg_df = patient_tables['drgcodes']
  adm_drg = drg_df[drg_df['hadm_id'] == hadm_id]
  sev = adm_drg['drg_severity'].dropna()
  mort = adm_drg['drg_mortality'].dropna()
  sev_val = int(sev.max()) if not sev.empty else None
  mort_val = int(mort.max()) if not mort.empty else None
  drgcodes = DrgFeatures(
      drg_severity=cast(DrgScore, sev_val) if sev_val in (1, 2, 3, 4) else None,
      drg_mortality=(
          cast(DrgScore, mort_val) if mort_val in (1, 2, 3, 4) else None
      ),
  )

  # Count inpatient ICD procedures.
  proc_df = patient_tables['procedures_icd']
  proc_cnt = int((proc_df['hadm_id'] == hadm_id).sum())
  procedures_icd = ProceduresFeatures(
      had_procedure=cast(BinaryFlag, int(proc_cnt > 0)),
      total_procedures_count=proc_cnt,
  )

  # Count diagnoses and flag major comorbidities by ICD-9/ICD-10 prefix.
  diag_df = patient_tables['diagnoses_icd']
  adm_diags = diag_df[diag_df['hadm_id'] == hadm_id]['icd_code'].astype(str)
  diag_flags = {
      field: cast(BinaryFlag, int(adm_diags.str.startswith(prefs).any()))
      for field, prefs in _DIAG_PREFIXES.items()
  }
  diagnoses_icd = DiagnosesFeatures(
      total_diagnoses_count=len(adm_diags), **diag_flags
  )

  # Count prescription orders and flag selected high-risk medications.
  rx_df = patient_tables['prescriptions']
  adm_drugs = rx_df[rx_df['hadm_id'] == hadm_id]['drug'].astype(str).str.lower()
  rx_flags = {
      field: cast(
          BinaryFlag, int(adm_drugs.str.contains(drug, regex=False).any())
      )
      for drug, field in _RX_MAP.items()
  }
  prescriptions = PrescriptionsFeatures(
      total_prescriptions_count=len(adm_drugs), **rx_flags
  )

  # Count microbiology cultures and whether any organism tested positive.
  micro_df = patient_tables['microbiologyevents']
  adm_micro = micro_df[micro_df['hadm_id'] == hadm_id]
  micro_pos = int(adm_micro['org_name'].notna().any())
  microbiologyevents = MicrobiologyFeatures(
      micro_cultures_count=len(adm_micro),
      micro_positive_culture=cast(BinaryFlag, micro_pos),
  )

  # Aggregate total ICU stay duration for this admission.
  icu_df = patient_tables['icustays']
  adm_icu = icu_df[icu_df['hadm_id'] == hadm_id]
  icu_days = float(adm_icu['los'].sum())
  icustays = IcuFeatures(
      was_in_icu=cast(BinaryFlag, int(icu_days > 0.0)),
      icu_los_total_days=round(icu_days, 3),
  )

  # Compute mean numeric values across selected chemistry and hematology labs.
  labs_df = patient_tables['labevents']
  adm_labs = labs_df[labs_df['hadm_id'] == hadm_id]
  lab_means = adm_labs.groupby('itemid')['valuenum'].mean()
  lab_values = {
      field: round(float(lab_means[itemid]), 3)
      for itemid, field in _LAB_ITEMIDS.items()
      if itemid in lab_means and pd.notna(lab_means[itemid])
  }
  labevents = LabFeatures(**lab_values)

  return AdmissionSummary(
      admissions=admissions,
      patients=patients,
      drgcodes=drgcodes,
      procedures_icd=procedures_icd,
      diagnoses_icd=diagnoses_icd,
      prescriptions=prescriptions,
      microbiologyevents=microbiologyevents,
      icustays=icustays,
      labevents=labevents,
  )


def main(argv: Sequence[str]) -> None:
  """Exports the inferred domain YAML and summarizes patients to CSV."""
  cfg = simple_parsing.parse(Config, args=argv[1:])
  logging.set_verbosity(logging.INFO)

  # Infer the static DPSynth domain from the Pydantic model and save YAML.
  domains = pydantic_adapter.infer_domain(
      AdmissionSummary, numerical_bounds=_NUMERICAL_BOUNDS
  )
  pathlib.Path(cfg.domain_path).parent.mkdir(parents=True, exist_ok=True)
  dpsynth.to_yaml(domains, cfg.domain_path)

  # ============================================================================
  # Per-Patient Isolation Boundary (Patient-Level Sensitivity = 1)
  #
  # All 9 tables are partitioned by subject_id before any feature extraction.
  # Each iteration passes only one patient's records to summarize_patient with
  # zero cross-patient state, aggregation, or shared statistics, producing
  # exactly one output row per patient. Adding or removing any patient therefore
  # changes at most one row in the output CSV, so running record-level DP
  # tabular synthesis downstream yields a formal patient-level DP guarantee.
  # ============================================================================
  tables = _load_mimic_tables(cfg.mimic_dir)
  grouped = {
      name: dict(tuple(df.groupby('subject_id'))) for name, df in tables.items()
  }
  empty = {name: df.iloc[0:0] for name, df in tables.items()}
  rng = np.random.default_rng(cfg.seed)

  records = []
  for sid in grouped['admissions']:
    patient_tables = {
        name: grouped[name].get(sid, empty[name]) for name in tables
    }
    summary = summarize_patient(patient_tables, rng)
    records.append(pydantic_adapter.to_tuple(summary, schema=domains))

  out_df = pd.DataFrame(records, columns=list(domains))
  pathlib.Path(cfg.output_path).parent.mkdir(parents=True, exist_ok=True)
  out_df.to_csv(cfg.output_path, index=False)
  logging.info('Wrote %d patient summaries to %s', len(out_df), cfg.output_path)


if __name__ == '__main__':
  app.run(main, flags_parser=lambda a: flags.FLAGS(a, known_only=True))
