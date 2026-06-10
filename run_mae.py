import pandas as pd
from sklearn.model_selection import train_test_split
from Imputer import ReMaskerStep
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pickle
from math import sqrt
import os


df = pd.read_csv('data/train.csv')
print(f'Train values shape: {df.shape}')
df_test = pd.read_csv('data/test.csv')
print(f'Test values shape: {df_test.shape}')


def clean_missing(df, threshold=25, missing_per_col=500, cols_to_remove=None):
    df = df.copy()
    df = df.dropna(thresh=threshold)

    if cols_to_remove is None:
        cols_to_remove = []

    if not isinstance(cols_to_remove, list):
        cols_to_remove = []

    if missing_per_col and len(cols_to_remove) == 0:
        columns_all_nan = df.columns[df.notna().sum() < missing_per_col].tolist()
        cols_to_remove = columns_all_nan

    if cols_to_remove:
        df.drop(columns=cols_to_remove, inplace=True)

    return df, cols_to_remove


def remove_zeros_from_even_columns(df, start_col=388, end_col=626):
    """Replace zero values with NaN in even-indexed columns within the specified range."""
    df = df.copy()
    even_cols = [i for i in range(start_col, end_col + 1) if i % 2 == 0]
    valid_cols = [col for col in even_cols if col < df.shape[1]]
    for col_idx in valid_cols:
        df.iloc[:, col_idx] = df.iloc[:, col_idx].replace(0, np.nan)
    return df


missing_per_row = 25 + 3
missing_per_col = 500

df, cols_removed = clean_missing(df, missing_per_row)
df_test, _ = clean_missing(df_test, missing_per_row, cols_to_remove=cols_removed)

df = remove_zeros_from_even_columns(df)
df_test = remove_zeros_from_even_columns(df_test)


train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
print("Train shape:", train_df.shape)
print("Val shape:", val_df.shape)


columns = df.shape[1] - 3

mask_ratio = 0.25
max_epochs = 400
save_path = 'Prop'
batch_size = 128
embed_dim = 64
depth = 8
decoder_depth = 4
num_heads = 8
mlp_ratio = 4.0
weigths = None

imputer = ReMaskerStep(
    dim=columns, mask_ratio=mask_ratio, max_epochs=max_epochs,
    save_path=save_path, batch_size=batch_size,
    embed_dim=embed_dim, depth=depth, decoder_depth=decoder_depth,
    num_heads=num_heads, mlp_ratio=mlp_ratio, weigths=weigths,
    use_positional_mask=True,
    use_proportional_masking=True,
    proportional_a=-0.0125,
    proportional_b=0.25
)


imputer.fit(
    train_df.drop(columns=['first_race', 'chartyear', 'stay_id']),
    val_df.drop(columns=['first_race', 'chartyear', 'stay_id'])
)


def test_model(imputer, df_test, exclude_columns=[], eval_batch_size=256):
    epoch_validation_results = []
    for column, column_name in enumerate(df_test.columns):
        if 'time' in column_name:
            continue
        if column_name in exclude_columns:
            continue

        X_test_real = df_test[df_test[column_name].notna()]
        if len(X_test_real) < 1:
            continue

        X_test_masked = X_test_real.copy()
        X_test_masked.iloc[:, column] = np.nan

        X_test_imputed = pd.DataFrame(
            imputer.transform(X_test_masked, eval_batch_size=eval_batch_size).cpu().numpy()
        )

        try:
            rmse = sqrt(mean_squared_error(
                df_test.iloc[:, column].dropna(),
                X_test_imputed.iloc[:, column].dropna()
            ))
            mae = mean_absolute_error(
                df_test.iloc[:, column].dropna(),
                X_test_imputed.iloc[:, column].dropna()
            )
            r2 = r2_score(
                df_test.iloc[:, column].dropna(),
                X_test_imputed.iloc[:, column].dropna()
            )
            err = 0
        except:
            rmse = 0
            mae = 0
            r2 = 1
            err = 1

        epoch_validation_results.append({
            'Column': column_name,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'Err': err
        })

    results_df = pd.DataFrame(epoch_validation_results)
    return results_df


df = test_model(imputer, df_test.drop(cols_removed, axis=1))
df.to_csv(os.path.join(save_path, 'results_test.csv'), index=False)
