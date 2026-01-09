from transformers import AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoModel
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
from typing import Any, List, Optional, Union, Dict
import copy
import os
import time
import numpy as np
from sklearn.metrics import accuracy_score
from .preprocess import BasePreprocessor, RotPreprocessor, RotPreprocessorTrainer
from scipy.stats import pearsonr, spearmanr





def default_get_loss(example_dataset, model, batch_size):
    """
    Get the loss of the model on the example dataset. Usually the example dataset only contains a few examples.
    """
    data_batch_size = len(example_dataset) if batch_size is None else min(len(example_dataset), batch_size)
    # use gpu if available
    train_dataloader = DataLoader(
        example_dataset,
        collate_fn=default_data_collator,
        batch_size=data_batch_size,
        pin_memory=True,
    )
    train_loss = 0
    with torch.no_grad():
        device = "cuda" if torch.cuda.is_available() else "cpu"
        for _, batch in enumerate(train_dataloader):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad():
                outputs = model(**batch)
            loss = outputs.loss
            train_loss += loss.detach().float()
    loss = train_loss.float()
    # average loss over the number of examples
    # Handle both seq2seq (with "input" field) and classification datasets
    dataset_length = len(example_dataset["input"])
    return float(loss) / dataset_length

def default_l1_regularization(weights):
    """
    Get the L1 regularization term for the weights
    """
    sum_of_squares = sum([abs(x) for x in weights]) / len(weights)
    return 0.05 * sum_of_squares

def check_validity(key, args):
    if not args.rotate:
        return False
    if 'lora_A' not in key:
        return False
    if args.encoder_only and 'encoder' not in key:
        return False
    if args.decoder_only and 'decoder' not in key:
        return False
    return True

def rotate_model(
    cache, 
    args, 
    anchor_id=0,
    train_rotator: bool=False,
    preprocessor=None,
    layer_list=None
):
    """
    Rotate the weights of the LoRA modules using RotPreprocessor
    """
    if not args.rotate:
        return cache

    new_cache = copy.deepcopy(cache)
    lora_module_list = list(cache.keys())
    lora_module_list.sort()
    
    
    anchor_params = {}
    for key in layer_list:
        anchor_params[key] = new_cache[lora_module_list[anchor_id]][key]
        anchor_params[key.replace("lora_A", "lora_B")] = new_cache[lora_module_list[anchor_id]][key.replace("lora_A", "lora_B")]
    for i, peft_model_id in enumerate(lora_module_list):
        if i == anchor_id:
            continue
        else:
            for key in layer_list:
                if args.non_ortho:
                    new_cache[peft_model_id].update(
                        preprocessor.NonOrthoRot_AB(
                            local_param=cache[peft_model_id],
                            anchor_param=anchor_params,
                            layer_name=key,
                            args=args,
                            R=preprocessor.Rs[f"{i}_{preprocessor.layer2id[key]}"] if hasattr(preprocessor, 'Rs') else None
                        )
                    )  
                else:
                    new_cache[peft_model_id].update(
                        preprocessor.OrthoRot_AB(
                            local_param=cache[peft_model_id],
                            anchor_param=anchor_params,
                            layer_name=key,
                            args=args,
                        )
                    )  
    del cache
    return new_cache

def get_score(weights, model, cache, example_dataset, batch_size, get_loss, get_regular):
    # the composed lora state dict
    final_state_dict = {}
    # module list is the list
    lora_module_list = list(cache.keys())
    # all keys are the same
    keys = cache[lora_module_list[0]].keys()
    for i, peft_model_id in enumerate(lora_module_list):
        lora_state_dict = cache[peft_model_id]
        if i == 0:
            for key in keys:
                final_state_dict[key] = weights[i] * lora_state_dict[key]
        else:
            for key in keys:
                final_state_dict[key] = (
                    final_state_dict[key] + weights[i] * lora_state_dict[key]
                )
    # reload the model with the new adapter config
    set_peft_model_state_dict(model, final_state_dict)
        
    # minimize the metric
    loss = get_loss(example_dataset, model, batch_size)
    # L1 regularization term
    metric_val = loss + get_regular(weights)
    
    return metric_val

def get_final_weights(weights, lora_module_list, cache, target_lora_module=None):
    final_state_dict = {}
    keys = cache[lora_module_list[0]].keys()
    merging_keys = [key for key in keys if 'lora' in key]
    keeping_keys = [key for key in keys if 'lora' not in key]
    for i, peft_model_id in enumerate(lora_module_list):
        lora_state_dict = cache[peft_model_id]
        if i == 0:
            for key in merging_keys:
                final_state_dict[key] = weights[i] * lora_state_dict[key]
        else:
            for key in merging_keys:
                final_state_dict[key] = (
                    final_state_dict[key] + weights[i] * lora_state_dict[key]
                )
    for key in keeping_keys:
        final_state_dict[key] = cache[target_lora_module][key]
    return final_state_dict
    
def lorahub_inference(
    dataset: Dataset,
    model_or_name_path: Union[AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, str],
    tokenizer_or_tokenizer_path: Union[AutoTokenizer, str],
    batch_size: int,
    **kwargs,
):
    
    def accuracy_score(outputs, ground_truths):
        correct = 0
        total = 0
        for output, truth in zip(outputs, ground_truths):
            if output.strip().lower().replace(".", "") == truth.strip().lower().replace(".", ""):
                correct += 1
            total += 1
        return correct / total * 100

    example_predictions = []
    # load model
    if isinstance(model_or_name_path, str):
        model = AutoModelForSeq2SeqLM.from_pretrained(model_or_name_path)
    else:
        model = model_or_name_path
    
    # load tokenizer
    if isinstance(tokenizer_or_tokenizer_path, str):
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_or_tokenizer_path)
    else:
        tokenizer = tokenizer_or_tokenizer_path
    # use gpu if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    for i in range(0, len(dataset["input"]), batch_size):
        inputs = tokenizer(
        dataset["input"][i : i + batch_size],
            max_length=2048,
            return_tensors="pt",
            padding=True,
        ).to(device)
        outputs = model.generate(
            input_ids=inputs["input_ids"], max_new_tokens=256
        )
        outputs = tokenizer.batch_decode(
            outputs.to("cpu"), skip_special_tokens=True
        )
        example_predictions.extend(outputs)
    
    if dataset["output"] is not None:
        task_perf = accuracy_score(example_predictions, dataset["output"])
    else:
        task_perf = None
        
    return example_predictions, task_perf

def classification_inference(
    dataset: Union[Dataset, DataLoader],
    model_or_name_path: Union[AutoModelForSequenceClassification, str],
    batch_size: int,
    mask_class: Optional[int] = None,
    eval: bool = True,
    regression: bool = False,
    **kwargs,
):
    if not isinstance(dataset, DataLoader):
        dataset = DataLoader(dataset, batch_size=batch_size, collate_fn=default_data_collator)
    if isinstance(model_or_name_path, str):
        model = AutoModelForSequenceClassification.from_pretrained(model_or_name_path)
    else:
        model = model_or_name_path
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if model.device.type == "cpu":
        model = model.to(device)
    model.eval()
    predictions = []
    ground_truths = []
    for batch in tqdm(dataset, desc="Inference"):
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            outputs = model(**batch)
            if mask_class != None:
                if eval:
                    outputs.logits[:, mask_class] = -np.inf
                else:
                    outputs.logits[:, mask_class] = -1e10
            pred = outputs.logits.argmax(dim=-1)
            predictions.extend(pred.cpu().tolist())
            ground_truths.extend(batch["labels"].cpu().tolist())
    if regression:
        pearson_corr = pearsonr(predictions, ground_truths)[0]
        spearman_corr = spearmanr(predictions, ground_truths)[0]
        return predictions, (pearson_corr, spearman_corr)
    return predictions, accuracy_score(predictions, ground_truths)


def set_final_weights(model, state_dict, lora_module_list=None, cache=None, target_lora_module=None):
    """
    Helper function to set merged weights to model and update classification head.
    All learning functions now return state_dict (dict), so we only need to update the score head.
    """
    final_lora = state_dict.copy()  # Make a copy to avoid modifying original
    
    # Update score head from the correct target_lora_module
    if target_lora_module and cache and target_lora_module in cache:
        if 'base_model.model.score.weight' in cache[target_lora_module]:
            final_lora['base_model.model.score.weight'] = cache[target_lora_module]['base_model.model.score.weight']
        
    set_peft_model_state_dict(model, final_lora)
    model = model.merge_and_unload()
    return model

def lorahub_learning(
    lora_module_list: List[str], 
    max_inference_step: int=40,                     
    batch_size=None,
    get_loss=default_get_loss, 
    get_regular=default_l1_regularization,
    seed=42,
    args=None,
    dataset=None,
    model=None,
    cache=None,
    target_lora_module=None,
    preprocessor=None,
    layer_list=None,
    anchor_id=0,
    **kwargs
):
    # set seed for reproducibility
    random.seed(seed)
    numpy.random.seed(seed)
    timing = {"rotation_time": 0.0, "merge_time": 0.0}

    number_of_loras = len(lora_module_list)
    if number_of_loras == 0:
        print("> No LoRA modules are provided. Please provide at least one LoRA module.")
        return None, None, timing

    # Rotation
    rot_start = time.time()
    new_cache = rotate_model(cache, args=args, train_rotator=args.train_rotator, preprocessor=preprocessor, layer_list=layer_list, anchor_id=anchor_id)
    timing["rotation_time"] = time.time() - rot_start
    
    # Merge (optimization)
    merge_start = time.time()
    get_score_partial = partial(get_score, 
                                model=model, 
                                cache=new_cache,
                                example_dataset=dataset,
                                batch_size=batch_size,
                                get_loss=get_loss, 
                                get_regular=get_regular)
    instrum = ng.p.Array(
        init=[0] * number_of_loras,
        upper=[1.5] * number_of_loras,
        lower=[-1.5] * number_of_loras,
    )
    optimizer = ng.optimizers.NGOpt(parametrization=instrum, budget=max_inference_step)
    print("> Begin to perform gradient-free optimization ...")
    recommendation = optimizer.minimize(get_score_partial, verbosity=1)
    
    # Compute final merged state dict using optimized weights
    final_state_dict = get_final_weights(recommendation.value, lora_module_list, new_cache, target_lora_module)
    timing["merge_time"] = time.time() - merge_start
    
    return final_state_dict, new_cache, timing

def vanilla_learning(
    lora_module_list: List[str], 
    model=None,
    seed=42,
    args=None,
    cache=None,
    target_lora_module=None,
    preprocessor=None,
    layer_list=None,
    anchor_id=0,
    **kwargs
):

    """
    Average the weights of all LoRA modules.
    """
    random.seed(seed)
    numpy.random.seed(seed)
    timing = {"rotation_time": 0.0, "merge_time": 0.0}

    number_of_loras = len(lora_module_list)
    if number_of_loras == 0:
        print("> No LoRA modules are provided. Please provide at least one LoRA module.")
        return None, None, timing

    # Rotation
    rot_start = time.time()
    new_cache = rotate_model(cache, args=args, train_rotator=args.train_rotator, preprocessor=preprocessor, layer_list=layer_list, anchor_id=anchor_id)
    timing["rotation_time"] = time.time() - rot_start
    
    # Merge (simple averaging)
    merge_start = time.time()
    weights = [1.0 / len(lora_module_list)] * len(lora_module_list)
    final_state_dict = get_final_weights(weights, lora_module_list, new_cache, target_lora_module)
    timing["merge_time"] = time.time() - merge_start
    
    return final_state_dict, new_cache, timing

def lora_only_prefixed(sd: dict, adapter_name: str):
    out = {}
    for k, v in sd.items():
        lk = k.lower()
        # Only keep LoRA weights; exclude heads and other parameters
        if ("lora" in lk) and ("score" not in lk) and ("classifier" not in lk):
            # Ensure key names are of the form f"{adapter_name}.{original_key}"
            # (Your weights are usually in a prefix-free format like base_model.model.layers....lora_A.weight)
            out[f"{adapter_name}.{k}"] = v
    return out

def huggingface_merge_learning(
    lora_module_list: List[str],
    model = None,
    seed=42,
    args=None,
    cache=None,
    target_lora_module=None,
    preprocessor=None,
    layer_list=None,
    lora_config=None,
    combination_type='linear',
    anchor_id=0,
    **kwargs
):
    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    timing = {"rotation_time": 0.0, "merge_time": 0.0}

    number_of_loras = len(lora_module_list)
    if number_of_loras == 0:
        print("> No LoRA modules are provided. Please provide at least one LoRA module.")
        return None, None, timing

    # Rotation
    rot_start = time.time()
    new_cache = rotate_model(cache, args=args, train_rotator=args.train_rotator, preprocessor=preprocessor, layer_list=layer_list, anchor_id=anchor_id)
    timing["rotation_time"] = time.time() - rot_start
    
    # Merge
    merge_start = time.time()
    
    # Remove existing adapters to avoid reusing stale state
    existing_adapters = list(model.peft_config.keys()) if hasattr(model, 'peft_config') else []
    for adapter_name in existing_adapters:
        if adapter_name != 'default':
            try:
                model.delete_adapter(adapter_name)
            except:
                pass
    
    for lora_module_name in lora_module_list:
        model.add_adapter(lora_module_name, lora_config)
        set_peft_model_state_dict(model, new_cache[lora_module_name], adapter_name=lora_module_name)
    import math
    weights = [1.0 / len(lora_module_list)] * len(lora_module_list)
    model.add_weighted_adapter(
        adapters=lora_module_list,
        weights=weights,
        adapter_name="merged",
        combination_type=combination_type,
        density=0.5,
        majority_sign_method="frequency",
    )
    model.set_adapter("merged")
    
    # Get the merged state dict - this is the result of TIES/DARE/etc merge
    merged_state_dict = get_peft_model_state_dict(model, adapter_name="merged")
    if target_lora_module and 'base_model.model.score.weight' in cache[target_lora_module]:
        merged_state_dict['base_model.model.score.weight'] = cache[target_lora_module]['base_model.model.score.weight']
    
    timing["merge_time"] = time.time() - merge_start
    
    # Return merged_state_dict (dict) instead of weights (list)
    # so set_final_weights uses it directly without re-computing
    return merged_state_dict, new_cache, timing


def compute_fisher_information(
    model,
    dataset,
    batch_size: int = 8,
    num_samples: int = None,
):
    """
    Compute diagonal Fisher information for model parameters.
    Fisher information F_i = E[(d log p(y|x) / d theta_i)^2]
    Approximated using squared gradients of the loss.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    
    # Initialize Fisher information dict
    fisher_dict = {}
    for name, param in model.named_parameters():
        if param.requires_grad and 'lora' in name.lower():
            fisher_dict[name] = torch.zeros_like(param)
    
    # Create dataloader
    data_batch_size = len(dataset) if batch_size is None else min(len(dataset), batch_size)
    if num_samples is not None:
        dataset = dataset.select(range(min(num_samples, len(dataset))))
    
    train_dataloader = DataLoader(
        dataset,
        collate_fn=default_data_collator,
        batch_size=data_batch_size,
        pin_memory=True,
    )
    
    num_batches = 0
    for batch in train_dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        model.zero_grad()
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        
        for name, param in model.named_parameters():
            if name in fisher_dict and param.grad is not None:
                fisher_dict[name] += param.grad.detach() ** 2
        
        num_batches += 1
    
    # Average over batches
    for name in fisher_dict:
        fisher_dict[name] /= num_batches
    
    return fisher_dict


def regmean_learning(
    lora_module_list: List[str],
    model=None,
    seed=42,
    args=None,
    cache=None,
    target_lora_module=None,
    preprocessor=None,
    layer_list=None,
    dataset=None,
    batch_size=None,
    anchor_id=0,
    **kwargs
):
    """
    RegMean merging algorithm for LoRA weights.
    """
    random.seed(seed)
    numpy.random.seed(seed)
    timing = {"rotation_time": 0.0, "merge_time": 0.0}

    number_of_loras = len(lora_module_list)
    if number_of_loras == 0:
        print("> No LoRA modules are provided. Please provide at least one LoRA module.")
        return None, None, timing

    # Rotation
    rot_start = time.time()
    new_cache = rotate_model(cache, args=args, train_rotator=args.train_rotator, preprocessor=preprocessor, layer_list=layer_list, anchor_id=anchor_id)
    timing["rotation_time"] = time.time() - rot_start
    
    # Merge
    merge_start = time.time()
    keys = new_cache[lora_module_list[0]].keys()
    lora_keys = [key for key in keys if 'lora' in key]
    non_lora_keys = [key for key in keys if 'lora' not in key]
    
    final_state_dict = {}
    
    for key in lora_keys:
        all_weights = []
        for peft_model_id in lora_module_list:
            all_weights.append(new_cache[peft_model_id][key])
        
        stacked_weights = torch.stack(all_weights, dim=0)
        gram_matrices = []
        for w in all_weights:
            if w.dim() == 2:
                if 'lora_A' in key:
                    gram = torch.mm(w, w.t())
                else:
                    gram = torch.mm(w.t(), w)
                importance = torch.trace(gram).item() + 1e-8
            else:
                importance = torch.norm(w).item() ** 2 + 1e-8
            gram_matrices.append(importance)
        
        total_importance = sum(gram_matrices)
        normalized_weights = [g / total_importance for g in gram_matrices]
        
        merged_weight = torch.zeros_like(all_weights[0])
        for i, w in enumerate(all_weights):
            merged_weight += normalized_weights[i] * w
        
        final_state_dict[key] = merged_weight
    
    for key in non_lora_keys:
        final_state_dict[key] = new_cache[target_lora_module][key]
    
    timing["merge_time"] = time.time() - merge_start
    
    # Return final_state_dict (dict) so set_final_weights uses it directly
    return final_state_dict, new_cache, timing


def fisher_learning(
    lora_module_list: List[str],
    model=None,
    seed=42,
    args=None,
    cache=None,
    target_lora_module=None,
    preprocessor=None,
    layer_list=None,
    dataset=None,
    batch_size=None,
    fisher_floor: float = 1e-6,
    anchor_id=0,
    **kwargs
):
    """
    Fisher merging algorithm for LoRA weights.
    """
    random.seed(seed)
    numpy.random.seed(seed)
    timing = {"rotation_time": 0.0, "merge_time": 0.0}

    number_of_loras = len(lora_module_list)
    if number_of_loras == 0:
        print("> No LoRA modules are provided. Please provide at least one LoRA module.")
        return None, None, timing

    # Rotation
    rot_start = time.time()
    new_cache = rotate_model(cache, args=args, train_rotator=args.train_rotator, preprocessor=preprocessor, layer_list=layer_list, anchor_id=anchor_id)
    timing["rotation_time"] = time.time() - rot_start
    
    # Merge
    merge_start = time.time()
    keys = new_cache[lora_module_list[0]].keys()
    lora_keys = [key for key in keys if 'lora' in key]
    non_lora_keys = [key for key in keys if 'lora' not in key]
    
    fisher_weights = {}
    for key in lora_keys:
        fisher_weights[key] = []
        for peft_model_id in lora_module_list:
            weight = new_cache[peft_model_id][key]
            fisher_approx = weight.abs() ** 2 + fisher_floor
            fisher_weights[key].append(fisher_approx)
    
    final_state_dict = {}
    for key in lora_keys:
        all_weights = [new_cache[peft_model_id][key] for peft_model_id in lora_module_list]
        all_fishers = fisher_weights[key]
        
        fisher_sum = torch.zeros_like(all_fishers[0])
        for f in all_fishers:
            fisher_sum += f
        
        weighted_sum = torch.zeros_like(all_weights[0])
        for w, f in zip(all_weights, all_fishers):
            weighted_sum += f * w
        
        merged_weight = weighted_sum / (fisher_sum + fisher_floor)
        final_state_dict[key] = merged_weight
    
    for key in non_lora_keys:
        final_state_dict[key] = new_cache[target_lora_module][key]
    
    timing["merge_time"] = time.time() - merge_start
    
    # Return final_state_dict (dict) so set_final_weights uses it directly
    return final_state_dict, new_cache, timing


def fisher_learning_with_data(
    lora_module_list: List[str],
    model=None,
    seed=42,
    args=None,
    cache=None,
    target_lora_module=None,
    preprocessor=None,
    layer_list=None,
    dataset=None,
    batch_size=None,
    fisher_floor: float = 1e-6,
    num_fisher_samples: int = 100,
    anchor_id=0,
    **kwargs
):
    """
    Fisher merging with actual gradient-based Fisher information computation.
    """
    random.seed(seed)
    numpy.random.seed(seed)
    timing = {"rotation_time": 0.0, "merge_time": 0.0}

    number_of_loras = len(lora_module_list)
    if number_of_loras == 0:
        print("> No LoRA modules are provided. Please provide at least one LoRA module.")
        return None, None, timing
    
    if dataset is None:
        print("> Warning: No dataset provided for Fisher computation. Falling back to magnitude-based approximation.")
        return fisher_learning(
            lora_module_list=lora_module_list, model=model, seed=seed, args=args,
            cache=cache, target_lora_module=target_lora_module, preprocessor=preprocessor,
            layer_list=layer_list, dataset=dataset, batch_size=batch_size,
            fisher_floor=fisher_floor, **kwargs
        )

    # Rotation
    rot_start = time.time()
    new_cache = rotate_model(cache, args=args, train_rotator=args.train_rotator, preprocessor=preprocessor, layer_list=layer_list, anchor_id=anchor_id)
    timing["rotation_time"] = time.time() - rot_start
    
    # Merge
    merge_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    keys = new_cache[lora_module_list[0]].keys()
    lora_keys = [key for key in keys if 'lora' in key]
    non_lora_keys = [key for key in keys if 'lora' not in key]
    
    fisher_info_per_module = {}
    
    for peft_model_id in tqdm(lora_module_list, desc="Computing Fisher information"):
        set_peft_model_state_dict(model, new_cache[peft_model_id])
        model = model.to(device)
        model.eval()
        
        fisher_dict = {key: torch.zeros_like(new_cache[peft_model_id][key]) for key in lora_keys}
        
        if isinstance(dataset, DataLoader):
            train_dataloader = dataset
        else:
            sample_dataset = dataset.select(range(min(num_fisher_samples, len(dataset))))
            data_batch_size = batch_size if batch_size else min(8, len(sample_dataset))
            train_dataloader = DataLoader(
                sample_dataset, collate_fn=default_data_collator,
                batch_size=data_batch_size, pin_memory=True,
            )
        
        num_samples = 0
        for batch in train_dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            model.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            
            for name, param in model.named_parameters():
                if param.grad is not None:
                    for key in lora_keys:
                        if key in name or name in key:
                            fisher_dict[key] += param.grad.detach() ** 2
                            break
            num_samples += batch['input_ids'].shape[0]
        
        for key in fisher_dict:
            fisher_dict[key] = fisher_dict[key] / max(num_samples, 1) + fisher_floor
        fisher_info_per_module[peft_model_id] = fisher_dict
    
    final_state_dict = {}
    for key in lora_keys:
        all_weights = [new_cache[peft_model_id][key] for peft_model_id in lora_module_list]
        all_fishers = [fisher_info_per_module[peft_model_id][key] for peft_model_id in lora_module_list]
        
        fisher_sum = torch.zeros_like(all_fishers[0])
        for f in all_fishers:
            fisher_sum += f
        
        weighted_sum = torch.zeros_like(all_weights[0])
        for w, f in zip(all_weights, all_fishers):
            weighted_sum += f * w
        
        merged_weight = weighted_sum / (fisher_sum + fisher_floor)
        final_state_dict[key] = merged_weight
    
    for key in non_lora_keys:
        final_state_dict[key] = cache[target_lora_module][key]
    
    timing["merge_time"] = time.time() - merge_start
    
    # Return final_state_dict (dict) so set_final_weights uses it directly
    return final_state_dict, new_cache, timing