# AID-MAE: Learning Representations from Incomplete EHR Data with Dual-Masked Autoencoding



## 📌 Latest Update

> [!IMPORTANT]
> **Update:** The repo now includes the preprocessing notebook that converts raw MIMIC-IV events into the model's value-time grid, plus the SQL extraction code and the core model implementation. `Roadmap.py` maps design choices to the exact file and line where they are implemented with verbatim snippets, and links each reported table and figure to the function that produces it. The full set of experiments and a well-documented end-to-end pipeline will be released with the camera-ready.

---

Code for AID-MAE: Learning Representations from Incomplete EHR Data with Dual-Masked Autoencoding

To run pre-training on EHR data, run `python run_mae.py`. Results were generated with PyTorch 2.1.0, timm 1.0.8, scikit-learn 1.2.2, and the dependencies listed below.

The data format used by the model expects pandas DataFrames where missing values are represented as NaN. For EHR time series, the format handles value-time pairs in consecutive columns (values in even indices, times in odd indices). The model processes lab values, vital signs, and vasopressors data with temporal dependencies through combined embeddings that merge value and time information.

## Requirements
matplotlib==3.7.1
numpy==1.23.0
pandas==1.5.3
scikit-learn==1.2.2
timm==1.0.8
torch==2.1.0
joblib==1.2.0
codecarbon==2.8.2

## Repository Structure
- `MAE.py`: Core masked autoencoder implementation with dual-masking strategies
- `Imputer.py`: Training and inference wrapper
- `utils.py`: Utility functions and embedding layers
- `run_mae.py`: Training script for EHR datasets
- `Preprocess.ipynb`: Preprocessing notebook
- `chartevents_bigquery.sql`: BigQuery extraction for MIMIC-IV events
- `Roadmap.py`: Maps each paper claim to its implementation (file, line, verbatim snippet) and the table/figure to its producing function
- `classification_models.py`: Classification heads for downstream tasks (coming with camera-ready)
- `finetune.py`: Fine-tuning pipeline with hyperparameter search (coming with camera-ready)
- `probing.py`: Linear probing evaluation script (coming with camera-ready)

