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
    """评估函数，支持logit masking"""
    model.eval()
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            # 将批次数据移到设备
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            # 前向传播
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            
            # Mask掉不需要的logit位置
            # 对于只需要num_labels个标签的任务，mask掉超出的位置
            if num_labels < MAX_NUM_LABELS:
                logits[:, num_labels:] = -1e10
            
            # 获取预测结果
            if task_name == "stsb":
                # 回归任务，直接取第一个输出
                predictions = logits[:, 0].cpu().numpy()
            else:
                # 分类任务，取argmax（只在有效的标签范围内）
                predictions = logits[:, :num_labels].argmax(dim=-1).cpu().numpy()
            
            all_predictions.extend(predictions)
            all_labels.extend(labels.cpu().numpy())
    
    # 计算指标
    all_labels = np.array(all_labels)
    all_predictions = np.array(all_predictions)
    
    if task_name == "stsb":
        # 回归任务
        pearson_corr = pearsonr(all_predictions, all_labels)[0]
        spearman_corr = spearmanr(all_predictions, all_labels)[0]
        return {
            "pearson": pearson_corr,
            "spearmanr": spearman_corr,
            "corr": (pearson_corr + spearman_corr) / 2,
        }
    elif task_name == "cola":
        # CoLA使用Matthews相关系数
        return {
            "matthews_correlation": matthews_corrcoef(all_labels, all_predictions),
            "accuracy": accuracy_score(all_labels, all_predictions),
        }
    elif task_name in ["mrpc", "qqp"]:
        # MRPC和QQP同时报告准确率和F1
        return {
            "accuracy": accuracy_score(all_labels, all_predictions),
            "f1": f1_score(all_labels, all_predictions, average="binary"),
        }
    else:
        # 其他任务只报告准确率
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

# GLUE 任务标签数
num_labels_map = {
    "sst2": 2,
    "cola": 2,
    "mrpc": 2,
    "stsb": 1,  # 回归
    "qqp": 2,
    "qnli": 2,
    "rte": 2,
    "mnli": 3,
}

MAX_NUM_LABELS = 3  # 所有任务都初始化为3个标签



for task in [args.glue_task]:
    print(f"\n====== Finetuning on GLUE task: {task.upper()} ======\n")
    
    dataset = load_dataset("glue", task)
    dataset = dataset.map(lambda x: preprocess(x, task, tokenizer), batched=True)
    dataset = dataset.rename_column("label", "labels")
    dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    output_dir = os.path.join(output_dir_base, task)
    os.makedirs(output_dir, exist_ok=True)


    # 始终初始化为3个标签，与nli_training.py保持一致
    base_model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=MAX_NUM_LABELS,  # 始终使用3个标签
        device_map="auto",
        load_in_4bit=True,
    )
    # 4bit 量化下的准备与配置
    base_model.config.pad_token_id = tokenizer.pad_token_id
    # 注意：即使对于stsb回归任务，我们也保持classification的问题类型，通过masking来处理
    
    if args.do_train:
        base_model = prepare_model_for_kbit_training(base_model)
        base_model = get_peft_model(base_model, lora_config)
    elif args.do_test:
        base_model = PeftModel.from_pretrained(base_model, output_dir)

    

    # 训练参数设置
    learning_rate = 1e-4
    batch_size = 4
    num_epochs = 3
    weight_decay = 0.01
    eval_steps = 1000  # 每1000步评估一次
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 将模型移到设备
    base_model = base_model.to(device)
    
    if args.do_train:
        # 准备数据加载器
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
        
        # 初始化优化器和学习率调度器
        optimizer = AdamW(params=base_model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        
        total_steps = len(train_dataloader) * num_epochs
        warmup_steps = int(0.06 * total_steps)  # 6%的warmup步数
        
        lr_scheduler = get_linear_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
        
        # 损失函数
        if task == "stsb":
            # 回归任务使用MSE损失
            criterion = torch.nn.MSELoss()
        else:
            # 分类任务使用交叉熵损失
            criterion = CrossEntropyLoss()
        
        # 获取当前任务需要的标签数
        task_num_labels = num_labels_map[task]
        
        # 训练循环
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
                
                # 将批次数据移到设备
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                
                # 前向传播
                outputs = base_model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                
                # Mask掉不需要的logit位置
                if task_num_labels < MAX_NUM_LABELS:
                    logits[:, task_num_labels:] = -1e10
                
                # 计算损失
                if task == "stsb":
                    # 回归任务：标签需要缩放到0-5范围，logits取第一个输出
                    loss = criterion(logits[:, 0], labels.float() * 5.0)
                else:
                    # 分类任务：只使用有效的logits
                    loss = criterion(logits[:, :task_num_labels], labels)
                
                # 反向传播
                loss.backward()
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                
                epoch_loss += loss.item()
                progress_bar.set_postfix({"loss": loss.item()})
                
                # 定期评估
                if global_step % eval_steps == 0:
                    print(f"\nEvaluating at step {global_step}...")
                    eval_results = evaluate_with_masking(
                        base_model, val_dataloader, device, task, task_num_labels
                    )
                    
                    # 打印评估结果
                    print(f"Validation results at step {global_step}:")
                    for key, value in eval_results.items():
                        print(f"  {key}: {value:.4f}")
                    
                    # 选择主要指标
                    if task == "stsb":
                        main_metric = eval_results.get("corr", 0)
                    elif task == "cola":
                        main_metric = eval_results.get("matthews_correlation", 0)
                    else:
                        main_metric = eval_results.get("accuracy", 0)
                    
                    # 保存最佳模型
                    if main_metric > best_metric:
                        best_metric = main_metric
                        base_model.save_pretrained(output_dir)
                        tokenizer.save_pretrained(output_dir)
                        print(f"Saved best model with metric: {best_metric:.4f}")
                    
                    base_model.train()
            
            # Epoch结束后的评估
            print(f"\nEpoch {epoch+1} completed. Average loss: {epoch_loss/len(train_dataloader):.4f}")
            eval_results = evaluate_with_masking(
                base_model, val_dataloader, device, task, task_num_labels
            )
            print(f"Validation results after epoch {epoch+1}:")
            for key, value in eval_results.items():
                print(f"  {key}: {value:.4f}")
        
        print(f"\nTraining completed. Best metric: {best_metric:.4f}")
    
    if args.do_test:
        # 测试评估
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
