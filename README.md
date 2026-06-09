# AID-MAE: Learning Representations from Incomplete EHR Data with Dual-Masked Autoencoding

**The current repo includes the preprocessing notebook and core model code. The notebook covers the main preprocessing steps but does not reproduce the full pipeline end to end. A well-documented notebook, Linear probing and fine-tuning scripts will be added upon acceptance.**

Code for masked autoencoder-based representation learning from incomplete Electronic Health Records Tabular Data.

To run pre-training on EHR data, run `python run_mae_R.py`. Results were generated with PyTorch 2.1.0, timm 1.0.8, scikit-learn 1.2.2, and the dependencies listed below.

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

- `RMAE.py`: Core masked autoencoder implementation with dual-masking strategies
- `RImputer.py`: Training and inference wrapper
- `utils.py`: Utility functions and embedding layers  
- `run_mae_R.py`: Training script for EHR datasets
- `classification_models.py`: Classification heads for downstream tasks
- `finetune.py`: Fine-tuning pipeline with hyperparameter search
- `probing.py`: Linear probing evaluation script
- `Preprocess.ipynb`: Preprocessing notebook
