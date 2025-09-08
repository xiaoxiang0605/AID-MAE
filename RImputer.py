from typing import Any, List, Tuple, Union
import numpy as np
import math, sys, argparse
import pandas as pd
import torch
from torch import nn
from functools import partial
import time, os, json
from utils import NativeScaler, MAEDataset, adjust_learning_rate, get_dataset
from RMAE import MaskedAutoencoder
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
import sys
import timm.optim.optim_factory as optim_factory
from utils import get_args_parser
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from math import sqrt
from sklearn.datasets import load_iris
from tqdm import tqdm
eps = 1e-8
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, confusion_matrix
from math import sqrt
import os 
import pickle

class ReMaskerStep:
    def __init__(self, dim=16, mask_ratio=0.5, max_epochs=300, warmup_epochs=20, 
             save_path=None, model=None, device=None, weigths=None, eps=1e-7, 
             normalize=True, nan=-1, batch_size=64, accum_iter=1, min_lr=1e-5, 
             norm_field_loss=False, weight_decay=0.05, lr=None, blr=1e-3, 
             embed_dim=32, depth=6, decoder_depth=4, num_heads=4, mlp_ratio=4.0, 
             encode_func='linear',
             use_positional_mask = True,
             use_proportional_masking=True, proportional_a=0.05, proportional_b=0.5,
             **kwargs):

        self.batch_size = batch_size
        self.accum_iter = accum_iter
        self.min_lr = min_lr
        self.norm_field_loss = norm_field_loss
        self.weight_decay = weight_decay
        self.lr = lr
        self.blr = blr
        self.warmup_epochs = warmup_epochs
        self.weigths = weigths
        self.dim = dim
        self.eps = 1e-7
        self.embed_dim = embed_dim
        self.depth = depth
        self.decoder_depth = decoder_depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.max_epochs = max_epochs
        self.mask_ratio = mask_ratio
        self.encode_func = encode_func
        self.nan = nan
        self.use_positional_mask = use_positional_mask
        self.use_proportional_masking = use_proportional_masking
        self.proportional_a = proportional_a
        self.proportional_b = proportional_b

        if not save_path:
            self.save_path = f'./checkpoints_{self.mask_ratio}'
        else:
            self.save_path = save_path
            
        os.makedirs(save_path, exist_ok=True)
            
        if not device:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
            
        if not(model):
            self.model = MaskedAutoencoder(
                rec_len=self.dim,
                embed_dim=self.embed_dim,
                depth=self.depth,
                num_heads=self.num_heads,
                decoder_embed_dim=self.embed_dim,
                decoder_depth=self.decoder_depth,
                decoder_num_heads=self.num_heads,
                mlp_ratio=self.mlp_ratio,
                norm_layer=partial(nn.LayerNorm, eps=self.eps),
                norm_field_loss=self.norm_field_loss,
                encode_func=self.encode_func,
                use_proportional_masking=self.use_proportional_masking,
                proportional_a=self.proportional_a,
                proportional_b=self.proportional_b
            )
        else:
            self.model = model
            
        if weigths and os.path.exists(weigths):
            self.model.load_state_dict(torch.load(weigths, map_location=torch.device(self.device)))
            
        if torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)
        
        self.model.to(self.device)
        self.norm_parameters = None

    def calculate_norm_parameters(self, X: pd.DataFrame):
        actual_dim = min(self.dim, X.shape[1])
        min_val = np.zeros(actual_dim)
        max_val = np.zeros(actual_dim)
        
        for i in range(actual_dim):
            min_val[i] = np.nanmin(X.iloc[:, i])
            max_val[i] = np.nanmax(X.iloc[:, i])
        
        self.norm_parameters = {"min": min_val, "max": max_val}
        
    def normalize(self, X_raw: pd.DataFrame, return_format='torch'):
        X = X_raw.copy()
        
        if not(self.norm_parameters):
            self.calculate_norm_parameters(X)
            with open(os.path.join(self.save_path, 'norm_parameters.pkl'), 'wb') as file:
                pickle.dump(self.norm_parameters, file)
            
        min_val = self.norm_parameters["min"]
        max_val = self.norm_parameters["max"]
    
        for i in range(min(self.dim, X.shape[1], len(min_val), len(max_val))):
            X.iloc[:, i] = (X.iloc[:, i] - min_val[i]) / (max_val[i] - min_val[i] + self.eps)
    
        self.norm_parameters = {"min": min_val, "max": max_val}
        
        if return_format == 'numpy':
            np_array = X.to_numpy()
            return np_array
        elif return_format == 'torch': 
            np_array = X.to_numpy()
            X = torch.tensor(np_array, dtype=torch.float32)
            return X
        else:
            return X
            
    def denormalize(self, imputed_data):
        min_val = self.norm_parameters["min"]
        max_val = self.norm_parameters["max"]
        
        if hasattr(self.model, 'effective_len') and self.model.effective_len * 2 == self.dim:
            batch_size = imputed_data.shape[0]
            values = imputed_data[:, :, 0]
            times = imputed_data[:, :, 1]
            interleaved_data = torch.zeros((batch_size, self.dim), device=imputed_data.device)
            
            for i in range(self.model.effective_len):
                if i*2 < self.dim and i < values.shape[1]:
                    interleaved_data[:, i*2] = values[:, i]
                if i*2+1 < self.dim and i < times.shape[1]:
                    interleaved_data[:, i*2+1] = times[:, i]
            
            for i in range(min(self.dim, len(min_val))):
                if i < len(min_val) and i < len(max_val):
                    interleaved_data[:, i] = interleaved_data[:, i] * (max_val[i] - min_val[i] + self.eps) + min_val[i]
            
            return interleaved_data
        else:
            for i in range(min(imputed_data.shape[1], len(min_val))):
                if i < len(min_val) and i < len(max_val):
                    imputed_data[:, i] = imputed_data[:, i] * (max_val[i] - min_val[i] + self.eps) + min_val[i]
            
            return imputed_data

    def fit(self, X_raw: pd.DataFrame, X_val=None, exclude_columns=[]):
        X = self.normalize(X_raw)
        M = 1 - (1 * (np.isnan(X)))
        M = M.float().to(self.device)
        X = torch.nan_to_num(X, nan=self.nan)
        X = X.to(self.device)

        eff_batch_size = self.batch_size * self.accum_iter
        if self.lr is None:
            self.lr = self.blr * eff_batch_size / 64
        
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, betas=(0.9, 0.95))
        loss_scaler = NativeScaler()
        training_losses = []
        validation_losses = []
        learning_rates = []
        
        dataset = MAEDataset(X, M)
        dataloader = DataLoader(
            dataset, sampler=RandomSampler(dataset),
            batch_size=self.batch_size,
        )
        
        results_csv_path = os.path.join(self.save_path, 'validation_results.csv')
        
        for epoch in range(self.max_epochs):
            self.model.train()
            optimizer.zero_grad()
            total_loss = 0
            iter = 0
            eight = True

            for iter, (samples, masks) in tqdm(enumerate(dataloader), total = len(dataloader)):
                if iter % self.accum_iter == 0:
                    adjust_learning_rate(optimizer, iter / len(dataloader) + epoch, self.lr, self.min_lr,
                                         self.max_epochs, self.warmup_epochs)
                    current_lr = optimizer.param_groups[0]['lr']
                
                samples = samples.unsqueeze(dim=1)
                samples = samples.to(self.device, non_blocking=True)
                masks = masks.to(self.device, non_blocking=True)

                with torch.cuda.amp.autocast():
                    loss, _, _, _ = self.model(samples, masks, mask_ratio=self.mask_ratio, exclude_columns=exclude_columns)
                    loss_value = loss.item()
                    total_loss += loss_value

                if not math.isfinite(loss_value):
                    sys.exit(1)
                
                loss /= self.accum_iter
                loss_scaler(loss, optimizer, parameters=self.model.parameters(),
                            update_grad=(iter + 1) % self.accum_iter == 0)
                
                if (iter + 1) % self.accum_iter == 0:
                    optimizer.zero_grad()

            total_loss = (total_loss / (iter + 1)) ** 0.5
            training_losses.append(total_loss)
            learning_rates.append(current_lr)

            self.model.eval()
            eight_str = str(eight)
            if epoch % 30 == 0 and X_val is not None and not X_val.empty:
                if epoch != (self.max_epochs-1):
                    X_test = X_val[:10000]
                else: 
                    X_test = X_val
                    
                epoch_validation_results = []
                
                X_val_norm = self.normalize(X_test, return_format='torch')
                M_val = 1 - (1 * (torch.isnan(X_val_norm)))
                M_val = M_val.float().to(self.device)
                X_val_norm = torch.nan_to_num(X_val_norm, nan=self.nan).to(self.device)
                
                val_dataset = MAEDataset(X_val_norm, M_val)
                val_dataloader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
                
                total_val_loss = 0
                val_batches = 0
                with torch.no_grad():
                    for val_samples, val_masks in val_dataloader:
                        val_samples = val_samples.unsqueeze(dim=1).to(self.device)
                        val_masks = val_masks.to(self.device)
                        val_loss, _, _, _ = self.model(val_samples, val_masks, mask_ratio=self.mask_ratio, exclude_columns=exclude_columns)
                        total_val_loss += val_loss.item()
                        val_batches += 1
                
                avg_val_loss = (total_val_loss / val_batches) ** 0.5 if val_batches > 0 else 0
                validation_losses.append(avg_val_loss)
                
                for column, column_name in enumerate(X_test.columns):
                    if 'time' in column_name:
                        continue
                        
                    if column in exclude_columns:
                        continue  
                    
                    X_test_real = X_test[X_test[column_name].notna()]
                    
                    if len(X_test_real) < 1:
                        continue
                    
                    X_test_masked = X_test_real.copy()
                    X_test_masked.iloc[:,column]=np.nan
                    X_test_imputed =  pd.DataFrame(self.transform(X_test_masked).cpu().numpy())
                    
                    try:
                        rmse = sqrt(mean_squared_error(X_test.iloc[:, column].dropna(), X_test_imputed.iloc[:, column].dropna()))
                        mae = mean_absolute_error(X_test.iloc[:, column].dropna(), X_test_imputed.iloc[:, column].dropna())
                        r2 = r2_score(X_test.iloc[:, column].dropna(), X_test_imputed.iloc[:, column].dropna())
                        err = 0
                    except:
                        rmse = 0
                        mae = 0
                        r2 = 1
                        err = 1
                        
                    epoch_validation_results.append({
                        'Epoch': epoch,
                        'Column': column_name,
                        'RMSE': rmse,
                        'MAE': mae,
                        'R2': r2,
                        'Err': err
                    })

                results_df = pd.DataFrame(epoch_validation_results)

                if not os.path.exists(results_csv_path):
                    results_df.to_csv(results_csv_path, index=False)
                else:
                    results_df.to_csv(results_csv_path, mode='a', header=False, index=False)
                    
                metrics_data = {
                    'epoch': epoch,
                    'training_loss': training_losses[-1],
                    'validation_loss': validation_losses[-1],
                    'learning_rate': learning_rates[-1]
                }
                metrics_df = pd.DataFrame([metrics_data])
                metrics_csv_path = os.path.join(self.save_path, 'training_metrics.csv')

                if not os.path.exists(metrics_csv_path):
                    metrics_df.to_csv(metrics_csv_path, index=False)
                else:
                    metrics_df.to_csv(metrics_csv_path, mode='a', header=False, index=False)
                    
            else:
                validation_losses.append(None)
                metrics_data = {
                    'epoch': epoch,
                    'training_loss': training_losses[-1],
                    'validation_loss': None,
                    'learning_rate': learning_rates[-1]
                }
                metrics_df = pd.DataFrame([metrics_data])
                metrics_csv_path = os.path.join(self.save_path, 'training_metrics.csv')
                
                if not os.path.exists(metrics_csv_path):
                    metrics_df.to_csv(metrics_csv_path, index=False)
                else:
                    metrics_df.to_csv(metrics_csv_path, mode='a', header=False, index=False)
          
            if (epoch + 1) % 10 == 0 or epoch == 0:
                os.makedirs(self.save_path, exist_ok=True)
                torch.save(self.model.state_dict(), f'{self.save_path}/epoch{epoch+1}_checkpoint')
        
        return self

    def transform(self, X_raw: pd.DataFrame, eval_batch_size=None):
        no = X_raw.shape[0]
        X = self.normalize(X_raw)
        M = 1 - (1 * (np.isnan(X)))
        M = M.float().to(self.device)
        X = torch.nan_to_num(X, nan=self.nan)
        X = X.to(self.device)
        
        dataset = MAEDataset(X, M)
        if eval_batch_size:
            dataloader = DataLoader(
                dataset, sampler=SequentialSampler(dataset),
                batch_size=eval_batch_size, 
                drop_last=False
            )
        else:
            dataloader = DataLoader(
                dataset, sampler=SequentialSampler(dataset),
                batch_size=self.batch_size, 
                drop_last=False
            )

        self.model.eval()
        imputed_data_list = []
        with torch.no_grad():
            for sample, mask in dataloader:
                sample = sample.unsqueeze(1)
                sample = sample.to(self.device)
                mask = mask.to(self.device)
                
                _, pred, _, _ = self.model(sample, mask, mask_ratio=0.0)
                
                if hasattr(self.model, 'effective_len') and self.model.effective_len * 2 == self.dim:
                    pass
                else:
                    pred = pred.squeeze(dim=2)
                    
                imputed_data_list.append(pred)

        imputed_data = torch.cat(imputed_data_list, 0)
        imputed_data = self.denormalize(imputed_data)

        if np.all(np.isnan(imputed_data.detach().cpu().numpy())):
            err = "The imputed result contains nan. This is a bug. Please report it on the issue tracker."
            raise RuntimeError(err)

        M = M.cpu()
        imputed_data = imputed_data.detach().cpu()
        
        if not torch.is_tensor(X_raw):
            X_raw = torch.tensor(X_raw.values)
        return M * np.nan_to_num(X_raw.cpu()) + (1 - M) * imputed_data

    def extract_embeddings(self, X_raw: pd.DataFrame, eval_batch_size=None):
        no = X_raw.shape[0]
        X = self.normalize(X_raw)
        M = 1 - (1 * (np.isnan(X)))
        M = M.float().to(self.device)
        X = torch.nan_to_num(X, nan=self.nan)
        X = X.to(self.device)
        
        dataset = MAEDataset(X, M)
        if eval_batch_size:
            dataloader = DataLoader(
                dataset, sampler=SequentialSampler(dataset),
                batch_size=eval_batch_size, 
                drop_last=False
            )
        else:
            dataloader = DataLoader(
                dataset, sampler=SequentialSampler(dataset),
                batch_size=self.batch_size, 
                drop_last=False
            )

        self.model.eval()
        embeddings_list = []
        with torch.no_grad():
            for sample, mask in dataloader:
                sample = sample.unsqueeze(1)
                sample = sample.to(self.device)
                mask = mask.to(self.device)
                embedding_batch, _ = self.model.extract_embeddings(sample, mask, mask_ratio=0.0)
                embeddings_list.append(embedding_batch)

        embeddings = torch.cat(embeddings_list, 0)
        embeddings = embeddings.detach().cpu()
        
        return embeddings
        
    def extract_cls_token(self, X_raw: pd.DataFrame, eval_batch_size=None):
        no = X_raw.shape[0]
        X = self.normalize(X_raw)
        M = 1 - (1 * (np.isnan(X)))
        M = M.float().to(self.device)
        X = torch.nan_to_num(X, nan=self.nan)
        X = X.to(self.device)
        
        dataset = MAEDataset(X, M)
        if eval_batch_size:
            dataloader = DataLoader(
                dataset, sampler=SequentialSampler(dataset),
                batch_size=eval_batch_size, 
                drop_last=False
            )
        else:
            dataloader = DataLoader(
                dataset, sampler=SequentialSampler(dataset),
                batch_size=self.batch_size, 
                drop_last=False
            )
        
        self.model.eval()
        cls_embeddings_list = []
        with torch.no_grad():
            for sample, mask in dataloader:
                sample = sample.unsqueeze(1)
                sample.to(self.device)
                mask.to(self.device)
                cls_batch = self.model.extract_cls_token(sample, mask, mask_ratio=0.0)
                cls_embeddings_list.append(cls_batch)
        
        cls_embeddings = torch.cat(cls_embeddings_list, 0)
        cls_embeddings = cls_embeddings.detach().cpu()
        
        return cls_embeddings

    def fit_transform(self, X: torch.Tensor) -> torch.Tensor:
        X = torch.tensor(X.values, dtype=torch.float32)
        return self.fit(X).transform(X).detach().cpu().numpy()
