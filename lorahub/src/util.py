"""
Utility functions for LoRAHub
Supports both Seq2Seq and Classification models including GLUE datasets
"""
from transformers import AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoModel
import torch
import torch.nn as nn
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import default_data_collator
from transformers import AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm
import pandas as pd
import numpy
import random
import nevergrad as ng
from peft.utils.save_and_load import set_peft_model_state_dict, get_peft_model_state_dict
from peft import PeftModel, PeftConfig, LoraConfig, get_peft_model
from functools import partial
from typing import List, Optional, Union, Dict
import copy
import os
from .preprocess import BasePreprocessor, RotPreprocessor, RotPreprocessorTrainer
import json
import pandas as pd
from lorahub.constant import MAX_NUM_LABELS
from run import preprocess as preprocess_glue

def load_base_model_and_lora_modules(
    lora_config: LoraConfig,
    lora_module_list: List[str], 
    model_name_or_path: Optional[str] = None,
    cache_dir: Optional[str] = 'cached_lora_models',
    model_type: Optional[str] = 'seq2seq',  # 'seq2seq' or 'classification'
):
    """load base model and lora modules from huggingface model hub

    Args:
        lora_module_list (List[str]): a list of lora module names available in huggingface model hub
        model_name_or_path (Optional[str]): base model name, default is None
        model_type (Optional[str]): model type, 'seq2seq' or 'classification'
    """
    # use gpu if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    default_peft_model_id = lora_module_list[0]
    if model_name_or_path is None:
        model_name_or_path = PeftConfig.from_pretrained(default_peft_model_id).base_model_name_or_path
    
    # Load appropriate model type
    if model_type == 'classification':
        base_model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path, num_labels=MAX_NUM_LABELS, return_dict=True, load_in_8bit=True)
    elif model_type == 'seq2seq':
        base_model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path)
    else:
        raise ValueError(f"Invalid model type: {model_type}")
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    # 0 is the default model
    peft_model = get_peft_model(base_model, lora_config)
        
    peft_model = peft_model.to(device)
    peft_model.eval()

    print("> Begin to load lora modules")
    cache = {}

    first_dict = None

    for peft_model_id in tqdm(lora_module_list):
        print("> Loading {} ...".format(peft_model_id))
        cur_peft_model = PeftModel.from_pretrained(base_model, os.path.join(cache_dir, peft_model_id))
        cache[peft_model_id] = copy.deepcopy(get_peft_model_state_dict(cur_peft_model))

        if first_dict is None:
            first_dict = cache[peft_model_id]
        # check whether the LoRA can be merged into one 
        try:
            # detect whether the arch is the same
            for key in first_dict.keys():
                assert first_dict[key].shape == cache[peft_model_id][key].shape
        except:
            raise Exception(f'LoRA Modules {peft_model_id} cannot be merged since it has a different arch (e.g., rank).')
               
    return peft_model, tokenizer, cache


def load_base_model_only(
    lora_config: LoraConfig,
    model_name_or_path: str,
    model_type: str = 'seq2seq',
):
    """Load only the base model with LoRA config (without reloading cache/tokenizer).
    
    Use this when you need a fresh model after merge_and_unload() but already have
    the cache and tokenizer loaded.
    
    Args:
        lora_config: LoRA configuration
        model_name_or_path: base model name or path
        model_type: 'seq2seq' or 'classification'
    
    Returns:
        peft_model: the loaded PEFT model
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if model_type == 'classification':
        base_model = AutoModelForSequenceClassification.from_pretrained(
            model_name_or_path, num_labels=MAX_NUM_LABELS, return_dict=True, load_in_8bit=True
        )
    elif model_type == 'seq2seq':
        base_model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path)
    else:
        raise ValueError(f"Invalid model type: {model_type}")
    
    peft_model = get_peft_model(base_model, lora_config)
    peft_model = peft_model.to(device)
    peft_model.eval()
    
    return peft_model


def preprocess_function(examples, tokenizer):
    """
    standard preprocess function for seq2seq dataset
    """
    inputs = examples["input"]
    targets = examples["output"]
    model_inputs = tokenizer(
        inputs,
        max_length=2048,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    labels = tokenizer(
        targets,
        max_length=2048,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    labels = labels["input_ids"]
    labels[labels == tokenizer.pad_token_id] = -100
    model_inputs["labels"] = labels
    return model_inputs

def preprocess_classification_function(examples, tokenizer, label_map=None):
    """
    preprocess function for classification datasets
    """
    # Handle both single and paired sentences
    if "sentence2" in examples and examples["sentence2"][0] is not None:
        texts = [(s1, s2) for s1, s2 in zip(examples["sentence1"], examples["sentence2"])]
    else:
        texts = examples.get("sentence", examples.get("sentence1", examples.get("text", examples["input"])))
    
    model_inputs = tokenizer(
        texts,
        max_length=512,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    
    # Handle labels
    if "label" in examples:
        if label_map:
            model_inputs["labels"] = [label_map[l] for l in examples["label"]]
        else:
            model_inputs["labels"] = examples["label"]
    
    return model_inputs


def get_lorahub_dataset(example_file_path, random_seed=42, tokenizer=None, test=False):
    example_inputs, examples_outputs = [], []
    for line in open(example_file_path, "r", encoding="utf-8"):
        example = json.loads(line)
        example_inputs.append(example["context"])
        examples_outputs.append(example["completion"])
    random.seed(random_seed)
    shuffled_set = list(zip(example_inputs, examples_outputs))
    random.shuffle(shuffled_set)
    example_inputs, examples_outputs = zip(*shuffled_set)
    example_inputs, examples_outputs = (example_inputs[:5], examples_outputs[:5]) if not test else (example_inputs, examples_outputs)
    if examples_outputs is None:
        examples_outputs = [""] * len(example_inputs)
    df = [
        {"input": example_inputs[i], "output": examples_outputs[i]}
        for i in range(len(example_inputs))
    ]
    dataset = Dataset.from_pandas(pd.DataFrame(df))
    preprocess_func_with_tokenizer = partial(preprocess_function, tokenizer=tokenizer)
    processed_datasets = dataset.map(
        preprocess_func_with_tokenizer,
        batched=True,
        num_proc=1,
        desc="Running tokenizer on dataset",
    )
    return processed_datasets

def get_glue_dataset(dataset_name, tokenizer, batch_size=8):
    dataset = load_dataset("glue", dataset_name,)
    dataset = dataset.map(lambda x: preprocess_glue(x, dataset_name, tokenizer), batched=True)
    dataset = dataset.rename_column("label", "labels")
    dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    train_dataloader = DataLoader(
        dataset['train'],
        batch_size=batch_size,
        shuffle=False,
        collate_fn=default_data_collator
    )
    test_dataloader = DataLoader(
        dataset['validation'] if 'validation' in dataset else dataset['validation_matched'],
        batch_size=batch_size,
        shuffle=False,
        collate_fn=default_data_collator
    )
    return train_dataloader, test_dataloader

from KnOTS.training_scripts.nli_training import grab_nli_loader_fns, grab_nli_dataset_configs

def get_nli_dataset(dataset_name, batch_size=8):
    prepare_train_loaders, prepare_test_loaders = grab_nli_loader_fns(dataset_name)
    dataset_config = grab_nli_dataset_configs(dataset_name)
    dataset_config['batch_size'] = batch_size
    train_dataloader = prepare_train_loaders(dataset_config)
    test_dataloader = prepare_test_loaders(dataset_config)
    return train_dataloader['full'], test_dataloader['test']