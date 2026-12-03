# Spatial Habitat Radiomics — Analysis Code

Code accompanying the manuscript:

> **A Reproducible Definition for Spatial Habitat Radiomics, and Evidence That Its
> Descriptors Do Not Improve Prediction**

This repository contains the analysis pipeline used to partition breast tumours into
intensity-ordered habitats on pre-treatment MRI, compute 15 spatial descriptors, and
audit why none of them improved prediction of pathological complete response beyond
clinical variables.

---

## What is and is not included

**Included** — all analysis code needed to reproduce the reported numbers from a
prepared feature table.

**Not included** — patient data and figure-generation scripts. The cohort comprises
101 patients from a single institution; imaging, clinical records and pathology reports
cannot be released, and the scripts that render the figures are not part of this package.
All identifiers in the code have been replaced by the placeholder `CASE_001`.

Input tables must carry the case identifier in a column named `case_id`. This column
holds a de-identified study code (for example `CASE_001`), never a patient name.
If your tables use a different column name, change the string literal in the script
that reads the table, or rename the column before running.

Paths are parameterised through one environment variable:

```bash
export NAC_ROOT=/path/to/your/project     # Linux / macOS
setx NAC_ROOT "D:\project"               # Windows
```

---

### Data directory conventions

Two conventions are assumed; rename your directories accordingly before running:

| Expected name | Contents |
|---|---|
| `raw_dicom/` | raw DICOM, one sub-folder per case |
| `raw_dicom/roi_comparison/reader1`, `reader2` | independent ROI delineations used for reader agreement |

The directory names above are placeholders; rename them to match your own layout and
update the corresponding string literals in `01_dicom_to_nifti.py`, `03_adc_map.py`,
`06_roi_agreement.py` and `audit/verify_roi_from_masks.py`. `reader1` and `reader2`
correspond to the two radiologists; no identifying information is stored in the
directory names.

## Pipeline

```
DICOM --01--> NIfTI --02--> registered series --03--> ADC map
                            |
                            v
                 ROI --04/05/06--> reader agreement
                            |
                            v
      habitat clustering --07--> K selection --08/09--> per-case K
                            |
                            v
  15 spatial descriptors --10--> fractal (mm box) --11--> image-level indices --12/13
                            |
                            v
    9 classifiers x all descriptors --14--> DeLong + Benjamini-Hochberg
                            |
                            v
   sensitivity 15 / grade endpoint 16 / Harrell 17 / Bayesian 18 / redundancy 19-20
                            |
                            v
                  audit/ --> every number in the manuscript
```

| Directory | Contents |
|---|---|
| `code/` | analysis steps, numbered in execution order |
| `code/audit/` | scripts that recompute each reported number from source CSVs |
| `code/tables/` | table generation and Markdown -> Word conversion |
| `config/` | example path configuration |
| `docs/` | pipeline notes and pitfalls |

---

## Requirements

Python 3.11 with the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

PyRadiomics, used only for the texture supplementary analyses, must be installed
separately in an environment with SimpleITK.

---

## Key methodological points embedded in the code

1. **Habitat partition is 1-D k-means on normalised intensity**, not quantile splitting
   (`07_habitat_clustering.py`). K is chosen per case and per sequence by a
   one-standard-error rule (`08_select_k.py`), falling back to K = 2 when the median
   silhouette is below 0.10.
2. **Habitats are ordered by mean intensity** and are not required to be connected.
3. **Shape quantities are measured in physical units** (mm, mm2), not voxel counts. The
   box-counting fractal dimension is computed twice, with voxel boxes and with
   millimetre boxes, because the two give opposite conclusions
   (`11_fractal_mm.py`).
4. **P values are corrected within a whole K result file** using Benjamini-Hochberg
   (`14_all_classifiers.py`).
5. **Cross-validation is repeated stratified**: 3 repeats x 5 folds, fixed seeds,
   out-of-fold predictions only. No nested CV, no feature selection outside folds.

---

## Reproducing the audit

```bash
export NAC_ROOT=/path/to/project
cd code
python audit/verify_core_numbers.py          # 32 checks
python audit/verify_cohort_mechanisms.py     # 30 checks
python audit/verify_results_sections.py      # 13 checks
python audit/verify_table2.py                # 12 x 6 checks
python audit/verify_tables_cross.py          # 43 checks
```

Each script prints `OK` or `XX` per item and a summary line. Every check recomputes
from a source CSV rather than comparing against a stored constant.

---

## Licence

MIT, see `LICENSE`. Applies to code only, not to any patient data.

## Contact

Corresponding author details are given in the manuscript.
