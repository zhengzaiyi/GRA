import os
import torch
from torch.nn import CrossEntropyLoss
from torch.optim import AdamW
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from scipy.stats import pearsonr, spearmanr
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup, default_data_collator
)
from peft import get_peft_model, LoraConfig, TaskType, prepare_model_for_kbit_training
from peft import PeftModel, PeftConfig
from run import preprocess
import numpy as np
import argparse
from tqdm import tqdm

glue_tasks = [
    "sst2", 
    "cola", 
    "mrpc", 
    "stsb", 
    # "qqp", 
    "qnli", 
    "rte", 
    "mnli"
]

def evaluate_with_masking(model, dataloader, device, task_name, num_labels):
    """Evaluation function with logit masking support"""
    model.eval()
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            # Move batch data to device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            # Forward pass
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            
            # Mask out unnecessary logit positions
            # For tasks that only need num_labels labels, mask out positions beyond this range
            if num_labels < MAX_NUM_LABELS:
                logits[:, num_labels:] = -1e10
            
            # Get prediction results
            if task_name == "stsb":
                # Regression task: directly take the first output
                predictions = logits[:, 0].cpu().numpy()
            else:
                # Classification task: take argmax (only within the valid label range)
                predictions = logits[:, :num_labels].argmax(dim=-1).cpu().numpy()
            
            all_predictions.extend(predictions)
            all_labels.extend(labels.cpu().numpy())
    
    # Compute metrics
    all_labels = np.array(all_labels)
    all_predictions = np.array(all_predictions)
    
    if task_name == "stsb":
        # Regression task
        pearson_corr = pearsonr(all_predictions, all_labels)[0]
        spearman_corr = spearmanr(all_predictions, all_labels)[0]
        return {
            "pearson": pearson_corr,
            "spearmanr": spearman_corr,
            "corr": (pearson_corr + spearman_corr) / 2,
        }
    elif task_name == "cola":
        # CoLA uses Matthews correlation coefficient
        return {
            "matthews_correlation": matthews_corrcoef(all_labels, all_predictions),
            "accuracy": accuracy_score(all_labels, all_predictions),
        }
    elif task_name in ["mrpc", "qqp"]:
        # MRPC and QQP report both accuracy and F1
        return {
            "accuracy": accuracy_score(all_labels, all_predictions),
            "f1": f1_score(all_labels, all_predictions, average="binary"),
        }
    else:
        # Other tasks only report accuracy
        return {
            "accuracy": accuracy_score(all_labels, all_predictions),
        }

parser = argparse.ArgumentParser(description="Finetune LLaMA-3 on GLUE tasks with LoRA")
parser.add_argument("--model_name", type=str, default="llama3-8b",
                    help="Model name to use for finetuning")
parser.add_argument("--glue_task", type=str, required=True, choices=glue_tasks,
                    help="Model name to use for finetuning")
parser.add_argument("-dt", "--do_train", action="store_true",
                    help="Whether to train the model")
parser.add_argument("-de", "--do_test", action="store_true",
                    help="Whether to test the model")
args = parser.parse_args()



model_name_dict = {
    "llama3-8b": "meta-llama/Llama-3.1-8B",
    "llama3-70b": "meta-llama/Meta-Llama-3-70B",
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.3",
    "qwen-0.5b": "Qwen/Qwen2.5-0.5B",
}

model_name = model_name_dict.get(args.model_name, args.model_name)
output_dir_base = f"./{args.model_name}_glue_ft"

tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
tokenizer.pad_token = tokenizer.eos_token

lora_config = LoraConfig(
    r=16,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.SEQ_CLS
)

# Number of labels for GLUE tasks
num_labels_map = {
    "sst2": 2,
    "cola": 2,
    "mrpc": 2,
    "stsb": 1,  # Regression
    "qqp": 2,
    "qnli": 2,
    "rte": 2,
    "mnli": 3,
}

MAX_NUM_LABELS = 3  # Initialize all tasks with 3 labels



for task in [args.glue_task]:
    print(f"\n====== Finetuning on GLUE task: {task.upper()} ======\n")
    
    dataset = load_dataset("glue", task)
    dataset = dataset.map(lambda x: preprocess(x, task, tokenizer), batched=True)
    dataset = dataset.rename_column("label", "labels")
    dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    output_dir = os.path.join(output_dir_base, task)
    os.makedirs(output_dir, exist_ok=True)


    # Always initialize with 3 labels, consistent with nli_training.py
    base_model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=MAX_NUM_LABELS,  # Always use 3 labels
        device_map="auto",
        load_in_4bit=True,
    )
    # Preparation and configuration under 4bit quantization
    base_model.config.pad_token_id = tokenizer.pad_token_id
    # Note: even for the stsb regression task, we keep the classification problem type and handle it via masking
    
    if args.do_train:
        base_model = prepare_model_for_kbit_training(base_model)
        base_model = get_peft_model(base_model, lora_config)
    elif args.do_test:
        base_model = PeftModel.from_pretrained(base_model, output_dir)
    
    

    # Training hyperparameters
    learning_rate = 1e-4
    batch_size = 4
    num_epochs = 3
    weight_decay = 0.01
    eval_steps = 1000  # Evaluate every 1000 steps
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Move model to device
    base_model = base_model.to(device)
    
    if args.do_train:
        # Prepare dataloaders
        from torch.utils.data import DataLoader
        
        train_dataloader = DataLoader(
            dataset["train"],
            batch_size=batch_size,
            shuffle=True,
            collate_fn=default_data_collator
        )
        
        val_dataset_key = "validation_matched" if task == "mnli" else "validation"
        val_dataloader = DataLoader(
            dataset[val_dataset_key],
            batch_size=batch_size,
            shuffle=False,
            collate_fn=default_data_collator
        )
        
        # Initialize optimizer and learning rate scheduler
        optimizer = AdamW(params=base_model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        
        total_steps = len(train_dataloader) * num_epochs
        warmup_steps = int(0.06 * total_steps)  # 6% warmup steps
        
        lr_scheduler = get_linear_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
        
        # Loss function
        if task == "stsb":
            # Regression task uses MSE loss
            criterion = torch.nn.MSELoss()
        else:
            # Classification tasks use cross-entropy loss
            criterion = CrossEntropyLoss()
        
        # Get the number of labels required by the current task
        task_num_labels = num_labels_map[task]
        
        # Training loop
        print(f"Starting training for {task}")
        print(f"Task requires {task_num_labels} labels, model initialized with {MAX_NUM_LABELS} labels")
        print(f"Total training steps: {total_steps}")
        
        global_step = 0
        best_metric = -float('inf')
        
        for epoch in range(num_epochs):
            base_model.train()
            epoch_loss = 0
            
            progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
            for batch in progress_bar:
                global_step += 1
                
                # Move batch data to device
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                
                # Forward pass
                outputs = base_model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                
                # Mask out unnecessary logit positions
                if task_num_labels < MAX_NUM_LABELS:
                    logits[:, task_num_labels:] = -1e10
                
                # Compute loss
                if task == "stsb":
                    # Regression task: labels need to be scaled to 0-5 range, logits take the first output
                    loss = criterion(logits[:, 0], labels.float() * 5.0)
                else:
                    # Classification task: only use valid logits
                    loss = criterion(logits[:, :task_num_labels], labels)
                
                # Backpropagation
                loss.backward()
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                
                epoch_loss += loss.item()
                progress_bar.set_postfix({"loss": loss.item()})
                
                # Periodic evaluation
                if global_step % eval_steps == 0:
                    print(f"\nEvaluating at step {global_step}...")
                    eval_results = evaluate_with_masking(
                        base_model, val_dataloader, device, task, task_num_labels
                    )
                    
                    # Print evaluation results
                    print(f"Validation results at step {global_step}:")
                    for key, value in eval_results.items():
                        print(f"  {key}: {value:.4f}")
                    
                    # Choose the main metric
                    if task == "stsb":
                        main_metric = eval_results.get("corr", 0)
                    elif task == "cola":
                        main_metric = eval_results.get("matthews_correlation", 0)
                    else:
                        main_metric = eval_results.get("accuracy", 0)
                    
                    # Save the best model
                    if main_metric > best_metric:
                        best_metric = main_metric
                        base_model.save_pretrained(output_dir)
                        tokenizer.save_pretrained(output_dir)
                        print(f"Saved best model with metric: {best_metric:.4f}")
                    
                    base_model.train()
            
            # Evaluation at the end of each epoch
            print(f"\nEpoch {epoch+1} completed. Average loss: {epoch_loss/len(train_dataloader):.4f}")
            eval_results = evaluate_with_masking(
                base_model, val_dataloader, device, task, task_num_labels
            )
            print(f"Validation results after epoch {epoch+1}:")
            for key, value in eval_results.items():
                print(f"  {key}: {value:.4f}")
        
        print(f"\nTraining completed. Best metric: {best_metric:.4f}")
    
    if args.do_test:
        # Test evaluation
        val_dataset_key = "validation_matched" if task == "mnli" else "validation"
        test_dataloader = DataLoader(
            dataset[val_dataset_key],
            batch_size=batch_size,
            shuffle=False,
            collate_fn=default_data_collator
        )
        
        task_num_labels = num_labels_map[task]
        
        print(f"\nEvaluating on test set for {task}...")
        results = evaluate_with_masking(
            base_model, test_dataloader, device, task, task_num_labels
        )
        
        print(f"\nResults for {args.glue_task}:")
        for key, value in results.items():
            print(f"  {key}: {value:.4f}")
