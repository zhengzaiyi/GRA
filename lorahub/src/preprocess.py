from transformers import AutoModelForSeq2SeqLM
import torch
import torch.nn as nn
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import default_data_collator
from transformers import AutoTokenizer
from tqdm import tqdm
import pandas as pd
import numpy
import random
import nevergrad as ng
from peft.utils.save_and_load import set_peft_model_state_dict, get_peft_model_state_dict
from peft import PeftModel, PeftConfig
from functools import partial
from typing import List, Optional, Union, Dict
import copy
import os
import torch.nn.functional as F
from tqdm import trange



class BasePreprocessor(nn.Module):
    '''
    Preprocess the LoRA adapters
    '''
    def __init__(self, *args, **kwargs):
        super().__init__()
    
    def preprocess(
        self, 
        LoRAs: List[Dict[str, Union[str, torch.Tensor]]],
    ):
        return LoRAs
    


class RotPreprocessor(BasePreprocessor):
    '''
    Preprocess the LoRA adapters for rotational tasks
    '''
    def __init__(self, *args, **kwargs):
        self.rot_funcs = {
            "OrthoRot_AB": self.OrthoRot_AB,
            "Rot_AB": self.NonOrthoRot_AB,
        }
        super().__init__()

    @staticmethod
    def _compute_ortho_R(W_A1, W_B1, W_A2, W_B2, args):
        """Compute orthogonal rotation matrix R via SVD."""
        if args is None or (not args.B_only and not args.A_only):
            summary = W_B1.T @ W_B2 + W_A1 @ W_A2.T
        elif args.B_only:
            summary = W_B1.T @ W_B2
        else:  # A_only
            summary = W_A1 @ W_A2.T
        U, _, VT = torch.linalg.svd(summary)
        return U @ VT

    def OrthoRot_AB(self, local_param, anchor_param, layer_name, args):
        assert not (args.B_only and args.A_only), "B_only and A_only cannot be both True"
        assert 'lora_A' in layer_name, "layer_name must contain 'lora_A'"
        
        W_A1, W_B1 = local_param[layer_name], local_param[layer_name.replace("lora_A", "lora_B")]
        W_A2, W_B2 = anchor_param[layer_name], anchor_param[layer_name.replace("lora_A", "lora_B")]
        
        R = self._compute_ortho_R(W_A1, W_B1, W_A2, W_B2, args)

        return {
            layer_name: R.T @ W_A1,
            layer_name.replace("lora_A", "lora_B"): W_B1 @ R,
        }
    
    def NonOrthoRot_AB(
        self,
        local_param: Dict[str, torch.Tensor],
        anchor_param: Dict[str, torch.Tensor],
        layer_name: str,
        R: Optional[torch.Tensor] = None,
        args = None
    ):
        assert not (args.B_only and args.A_only), "B_only and A_only cannot be both True"
        assert 'lora_A' in layer_name, "layer_name must contain 'lora_A'"
        W_A1, W_B1= local_param[f'{layer_name}'], local_param[f'{layer_name.replace("lora_A", "lora_B")}']
        W_A2, W_B2 = anchor_param[f'{layer_name}'], anchor_param[f'{layer_name.replace("lora_A", "lora_B")}']
        
        assert W_A1.shape == W_A2.shape, f"Shape mismatch: {W_A1.shape} vs {W_A2.shape}"
        assert W_B1.shape == W_B2.shape, f"Shape mismatch: {W_B1.shape} vs {W_B2.shape}"
        
        # Save the norms of the original weights for later normalization
        orig_A_norm = torch.norm(W_A1)
        orig_B_norm = torch.norm(W_B1)
        
        def get_BA_matrices(W_A1, W_B1, R, normalize: bool = False):
            
            R_inv = torch.linalg.inv(R)
            if normalize:
                R_norm = torch.norm(R)
                R_inv_norm = torch.norm(R_inv)
                refactor_factor = torch.sqrt(R_inv_norm / R_norm)
                R, R_inv = R * refactor_factor, R_inv / refactor_factor
            
            W_B = W_B1 @ R
            W_A = R_inv @ W_A1
                
            return W_A, W_B
        if R is not None:
            pass
        elif args.B_only:
            R = torch.linalg.lstsq(W_B1, W_B2).solution
        elif args.A_only:
            R = torch.linalg.lstsq(W_A2.T, W_A1.T).solution.T
        else:
            # Improved joint solution: add regularization to improve numerical stability
            A_matrix = torch.cat([W_B1, W_A2.T], dim=0)
            b_matrix = torch.cat([W_B2, W_A1.T], dim=0)
            
            # Add a small regularization term to improve numerical stability
            reg_strength = 1e-6
            ATA = A_matrix.T @ A_matrix
            ATb = A_matrix.T @ b_matrix
            regularized_ATA = ATA + reg_strength * torch.eye(ATA.shape[0], device=ATA.device)
            R = torch.linalg.solve(regularized_ATA, ATb)

        W_A, W_B = get_BA_matrices(W_A1, W_B1, R)
        return {
            f'{layer_name}': W_A,
            f'{layer_name.replace("lora_A", "lora_B")}': W_B,
        }

    def preprocess(
        self,
        LoRAs: List[Dict[str, Union[str, torch.Tensor]]],
        anchor_id: int,
        rot_func: str,
        **kwargs
    ):
        # Apply rotational preprocessing
        for i, lora in enumerate(LoRAs):
            if i == anchor_id:
                continue
            LoRAs[i] = self.rot_funcs[rot_func](
                local_param=LoRAs[i],
                anchor_param=LoRAs[anchor_id],
                layer_name=f'lora_A_{i}',
                **kwargs
            )
        return LoRAs

class RotPreprocessorTrainer(RotPreprocessor):
    def __init__(
        self, 
        lora_list: List[str], 
        layer_list: List[str], 
        lora_dim: int, 
        LoRAs: List[Dict[str, torch.Tensor]] = None, 
        anchor_id: int = 0,
        init_args = None,  # Args for initializing rotation matrices (including B_only, A_only, etc.)
        loss_fn: str = "mse_loss",
        **kwargs
    ):
        super().__init__(**kwargs)
        self.loss_fns = {
            "mse_loss": self.mse_loss,
            "pull_push_loss": self.pull_push_loss,
        }
        # Sort to ensure the same order as in rotate_model
        lora_list = sorted(lora_list)
        self.lora2id = {lora: i for i, lora in enumerate(lora_list)}
        self.layer2id = {layer: i for i, layer in enumerate(layer_list)}
        self.id2lora = {i: lora for lora, i in self.lora2id.items()}
        self.id2layer = {i: layer for layer, i in self.layer2id.items()}
        
        self.lora_list = lora_list
        self.layer_list = layer_list
        self.lora_dim = lora_dim
        self.LoRAs = LoRAs
        self.anchor_id = anchor_id
        # Initialize rotation matrices using the orthogonal solution (SVD)
        self.Rs = nn.ParameterDict()
        if LoRAs is not None:
            self._initialize_optimal_rotations(LoRAs, anchor_id, args=init_args)
            # Get device from LoRAs if available, otherwise use cpu (will be moved to cuda later)
            # device = "cpu"
            # if LoRAs and len(self.lora_list) > 0 and len(self.layer_list) > 0:
            #     first_lora = LoRAs[self.lora_list[0]]
            #     if self.layer_list[0] in first_lora:
            #         device = first_lora[self.layer_list[0]].device
            # self._initialize_random_rotations(device=device)
        else:
            # If no data is provided, at least use identity matrices instead of random ones
            for layer in self.layer_list:
                for lora in self.lora_list:
                    key = f"{self.lora2id[lora]}_{self.layer2id[layer]}"
                    self.Rs[key] = nn.Parameter(torch.eye(self.lora_dim), requires_grad=True)
        
        # Pre-compute similarity matrices for all layers and LoRA pairs
        self.similarity_matrices = {}
        if LoRAs is not None and loss_fn == "pull_push_loss":
            self._precompute_similarities(LoRAs, anchor_id)
        
        self.optimizer = torch.optim.Adam(self.parameters(), lr=1e-5)
    def _initialize_random_rotations(self, device="cpu"):
        """Initialize rotation matrices with random orthogonal matrices"""
        for layer in self.layer_list:
            for lora in self.lora_list:
                if self.lora2id[lora] == self.anchor_id:
                    continue
                key = f"{self.lora2id[lora]}_{self.layer2id[layer]}"
                # Generate a random orthogonal matrix
                R = torch.linalg.qr(torch.randn(self.lora_dim, self.lora_dim, device=device))[0]
                self.Rs[key] = nn.Parameter(R, requires_grad=True)
    def _initialize_optimal_rotations(self, LoRAs, anchor_id: int, args=None):
        """Initialize rotation matrices using orthogonal solution (SVD)"""
        anchor_lora = LoRAs[self.id2lora[anchor_id]]
        
        for i, lora_name in enumerate(self.lora_list):
            if i == anchor_id:
                continue
            local_lora = LoRAs[lora_name]
            
            for layer_key in self.layer_list:
                B_key = layer_key.replace('lora_A', 'lora_B')
                try:
                    R = self._compute_ortho_R(
                        local_lora[layer_key], local_lora[B_key],
                        anchor_lora[layer_key], anchor_lora[B_key], args
                    )
                except Exception:
                    R = torch.eye(self.lora_dim, device=local_lora[layer_key].device)
                
                key = f"{i}_{self.layer2id[layer_key]}"
                self.Rs[key] = nn.Parameter(R.detach().clone(), requires_grad=True)

    def _precompute_similarities(self, LoRAs: List[Dict[str, torch.Tensor]], anchor_id: int):
        """
        Pre-compute similarity matrices for all layers and LoRA pairs.
        For each layer, creates an N x N matrix where N is the number of LoRAs.
        similarity_matrices[layer][i][j] = similarity between LoRA i and LoRA j for that layer.
        """
        n_loras = len(LoRAs)
        anchor_param = LoRAs[self.id2lora[anchor_id]]
        for layer_key in tqdm(self.layer_list):
            local_B_key = layer_key.replace('lora_A', 'lora_B')
            
            # Initialize similarity matrix for this layer
            similarity_batch = torch.zeros(n_loras)
            
            # Compute similarity for all pairs of LoRAs
            for i in range(n_loras):
                if i == anchor_id:
                    similarity_batch[i] = 1.0
                else:
                    similarity_batch[i] = self._get_highest_singular_value(LoRAs[self.id2lora[i]][local_B_key] @ LoRAs[self.id2lora[i]][layer_key] - anchor_param[local_B_key] @ anchor_param[layer_key])
                    similarity_batch[i] = 1.0 / (1 + similarity_batch[i])
            
            # Store the similarity matrix for this layer
            self.similarity_matrices[self.layer2id[layer_key]] = similarity_batch

    def _pretrain_rotations(self, anchor_id: int, args, num_steps: int = 100):
        """Pre-train rotation matrices for further optimization"""
        print(f"🔄 Pre-training rotation matrices for {num_steps} steps...")
        
        for step in range(num_steps):
            loss = self.train_step(anchor_id, args.loss_fn if hasattr(args, 'loss_fn') else "mse_loss", args)
            
            if step % 20 == 0:
                print(f"  Step {step}: Loss = {loss:.6f}")
        
        print("✅ Pre-training completed!")

    def mse_loss(
        self, 
        local_param: Dict[str, torch.Tensor], # [batch_size, lora_dim, lora_dim]
        anchor_param: Dict[str, torch.Tensor], # [1, lora_dim, lora_dim]
        args,
        R: Optional[torch.Tensor] = None,  # [batch_size, lora_dim, lora_dim]
        ortho_lambda: float = 1e-3
    ):
        loss = 0
        if not args.B_only:
            loss = loss + F.mse_loss(local_param['lora_A'], anchor_param['lora_A'])
        if not args.A_only:
            loss = loss + F.mse_loss(local_param['lora_B'], anchor_param['lora_B'])
        
        # Orthogonal regularization: λ||R^T R - I||²_F
        if R is not None and ortho_lambda > 0:
            I = torch.eye(R.shape[-1], device=R.device, dtype=R.dtype)
            ortho_loss = torch.norm(R.transpose(-1, -2) @ R - I, p='fro') ** 2
            loss = loss + ortho_lambda * ortho_loss.mean()
        
        return loss
               
    def pull_push_loss(
        self, 
        local_param: Dict[str, torch.Tensor], # [batch_size, lora_dim, lora_dim]
        anchor_param: Dict[str, torch.Tensor], # [1, lora_dim, lora_dim]
        similarity: Optional[float]=0.5,    # [batch_size]
        args=None
    ): 
        loss = 0
        if not args.B_only:
            loss = loss + similarity * F.mse_loss(local_param['lora_A'], anchor_param['lora_A'])
        if not args.A_only:
            loss = loss + (1 - similarity) * torch.matmul(local_param['lora_B'].transpose(-1, -2), anchor_param['lora_B']).pow(2).mean()
        return loss.mean()
        

    def forward(
        self,
        local_param: Dict[str, torch.Tensor],
        anchor_param: Dict[str, torch.Tensor],
        layer_name: str,
        args,
        R: Optional[torch.Tensor] = None
    ):
        return self.NonOrthoRot_AB(
            local_param=local_param,
            anchor_param=anchor_param,
            layer_name=layer_name,
            R=R,
            args=args
        )

    def _get_highest_singular_value(self, matrix: torch.Tensor) -> float:
        """Compute the highest singular value of a matrix."""
        return torch.linalg.svdvals(matrix).max().item()

    def train_step(
        self,
        anchor_id: int,
        loss_fn: str,
        args
    ):
        self.optimizer.zero_grad()
        
        # Collect all non-anchor LoRAs for batch processing
        batch_indices = [i for i in range(len(self.lora_list)) if i != anchor_id]
        anchor_param = self.LoRAs[self.id2lora[anchor_id]]
        
        if len(batch_indices) == 0:
            return 0.0
        
        # Simple batch processing - stack parameters and compute rotations
        total_loss = 0
        
        
            for layer_key in self.layer_list:
            local_B_key = layer_key.replace('lora_A', 'lora_B')
            
            # Stack parameters for all non-anchor LoRAs
            local_A_batch = torch.stack([self.LoRAs[self.id2lora[i]][layer_key] for i in batch_indices])
            local_B_batch = torch.stack([self.LoRAs[self.id2lora[i]][local_B_key] for i in batch_indices])
            R_batch = torch.stack([self.Rs[f"{i}_{self.layer2id[layer_key]}"] for i in batch_indices])
            
            # Batch rotation - use the same method as in NonOrthoRot_AB
            rotated_B_batch = torch.bmm(local_B_batch, R_batch)
            R_inv_batch = torch.linalg.inv(R_batch)
            rotated_A_batch = torch.bmm(R_inv_batch, local_A_batch)


            # Use pre-computed similarity matrix instead of computing on-the-fly
            # similarity = torch.tensor([
            #     self.similarity_matrices[self.layer2id[layer_key]][i].item()
            #     for i in batch_indices
            # ], requires_grad=False, device='cuda')
            
            # Compute batch loss based on args
            if loss_fn == "pull_push_loss":
                layer_loss = self.pull_push_loss(
                    local_param={
                        'lora_A': rotated_A_batch,
                        'lora_B': rotated_B_batch
                    },
                    anchor_param={
                        'lora_A': anchor_param[layer_key].unsqueeze(0),
                        'lora_B': anchor_param[local_B_key].unsqueeze(0)
                    },
                    # similarity=similarity,
                    args=args
                )
            elif loss_fn == "mse_loss":
                layer_loss = self.mse_loss(
                    local_param={
                        'lora_A': rotated_A_batch,
                        'lora_B': rotated_B_batch
                    },
                    anchor_param={
                        'lora_A': anchor_param[layer_key].unsqueeze(0),
                        'lora_B': anchor_param[local_B_key].unsqueeze(0)
                    },
                    args=args,
                    R=R_batch
                )
            else:
                raise ValueError(f"Unsupported loss function: {loss_fn}")
                
            total_loss += layer_loss
        
        total_loss.backward()
        self.optimizer.step()
        return total_loss.item()