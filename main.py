from lorahub.src.algorithm import lorahub_inference
import os
import json
import time
from functools import partial
from lorahub.src.algorithm import (
    lorahub_learning, 
    lorahub_inference, 
    check_validity, 
    vanilla_learning, 
    classification_inference, 
    huggingface_merge_learning,
    regmean_learning,
    fisher_learning,
    fisher_learning_with_data,
    set_final_weights
)
from lorahub.src.preprocess import RotPreprocessor, RotPreprocessorTrainer
from lorahub.src.util import get_lorahub_dataset, load_base_model_and_lora_modules, load_base_model_only, get_glue_dataset, get_nli_dataset
from lorahub.constant import LORAHUB_MODULE_NAMES, get_lora_module_list, MASK_CLASS_MAP, get_subtask2lora_module
import random
from random import shuffle
import pickle
from peft import LoraConfig, TaskType

task2model_type = {
    "lorahub": "seq2seq",
    "glue": "classification",
    "nli": "classification",
}
def get_learning_function(learning_algo, combination_type='linear'):
    if learning_algo == "lorahub":
        return lorahub_learning
    elif learning_algo == "vanilla":
        return vanilla_learning
    elif learning_algo == "huggingface":
        return partial(huggingface_merge_learning, combination_type=combination_type)
    elif learning_algo == "regmean":
        return regmean_learning
    elif learning_algo == "fisher":
        return fisher_learning
    elif learning_algo == "fisher_with_data":
        return fisher_learning_with_data
    else:
        raise ValueError(f"Invalid learning algorithm: {learning_algo}")

def get_evaluation_function(task_type, mask_class=None):
    if task_type == "lorahub":
        return lorahub_inference
    elif task_type in ["glue", "nli"]:
        return partial(classification_inference, mask_class=mask_class)
    else:
        raise ValueError(f"Invalid task type: {task_type}")

def get_lora_config(task_type):
    if task_type == "lorahub":
        return LoraConfig(r=16, lora_alpha=16, lora_dropout=0.05, bias="none", task_type=TaskType.SEQ_2_SEQ_LM)
    elif task_type in ["glue", "nli"]:
        return LoraConfig(r=16, lora_alpha=16, lora_dropout=0.05, bias="none", task_type=TaskType.FEATURE_EXTRACTION)
    else:
        raise ValueError(f"Invalid task type: {task_type}")



def evaluate_lorahub_results_few_shot(folder, flan_model_name, args):
    learning_function = get_learning_function(args.learning_algo, args.combination_type)
    lora_config = get_lora_config(args.task_type)
    results = []
    all_caches = []
    batch_size = 4
    
    # Timing statistics
    timing_stats = {
        "preprocessor_init_times": [],  # per anchor_id (preprocessor initialization)
        "rotation_times": [],           # per anchor_id (rotate_model in algorithm.py)
        "merge_times": [],              # per anchor_id (merge operation in algorithm.py)
        "eval_times": {},               # per sub_dir
    }
    # 5 seeds used in our experiments
    for seed in [1,2,3,4,5]:
        sub_dirs = os.listdir(folder)
        if args.task_type == "lorahub":
            import random
            random.seed(seed)
            sub_dirs = random.sample(sub_dirs, 20)        
        task_perf_list = {sub_dir: [] for sub_dir in sub_dirs}
        lora_module_list = get_lora_module_list(seed=seed, task_type=args.task_type, subdirs=sub_dirs)
        subtask2lora_module = get_subtask2lora_module(args.task_type, sub_dirs)
        lora_module_list.sort()
        # ======================================================================
        # Load model, tokenizer, and cache ONCE per seed
        # ======================================================================
        model, tokenizer, cache = load_base_model_and_lora_modules(
            lora_config=lora_config,
            lora_module_list=lora_module_list,
            model_name_or_path=flan_model_name, 
            model_type=task2model_type[args.task_type],
            cache_dir="cached_lora_models",
        )
        model.config.pad_token_id = model.config.eos_token_id
        
        layer_list = list(cache[lora_module_list[0]].keys())
        layer_list = [layer for layer in layer_list if check_validity(layer, args)]
        layer_list.sort()  # sort the keys to ensure consistency
        
        for anchor_id in range(len(lora_module_list)):
            prep_start = time.time()
            if args.train_rotator:
                preprocessor = RotPreprocessorTrainer(
                    lora_list=lora_module_list,
                    layer_list=layer_list,
                    lora_dim=cache[lora_module_list[0]][layer_list[0]].shape[0],
                    LoRAs=cache,
                    anchor_id=anchor_id,
                    init_args=args,
                    loss_fn=args.loss_fn
                )
                preprocessor.to("cuda")
                print(f"🚀 Starting rotation matrix pre-training for anchor_id={anchor_id}...")
                preprocessor._pretrain_rotations(anchor_id=anchor_id, args=args, num_steps=args.steps if hasattr(args, 'steps') else 1000)
            else:
                preprocessor = RotPreprocessor()
                preprocessor.to("cuda")
            prep_time = time.time() - prep_start
            timing_stats["preprocessor_init_times"].append({"anchor_id": anchor_id, "time_sec": prep_time})
            print(f"⏱️ Preprocessor init time for anchor_id={anchor_id}: {prep_time:.2f}s")
            
            # ======================================================================
            # Step 2: Run learning function ONCE per anchor_id (compute merge weights)
            # Use the first sub_dir's dataset for learning (if required by learning algo)
            # ======================================================================
            first_sub_dir = sub_dirs[0]
            if args.task_type == "lorahub":
                example_file_path = os.path.join(folder, first_sub_dir, "example.jsonl")
                first_dataset = get_lorahub_dataset(example_file_path, random_seed=seed, tokenizer=tokenizer)
            elif args.task_type == "glue":
                first_dataset, _ = get_glue_dataset(dataset_name=first_sub_dir, tokenizer=tokenizer)
            elif args.task_type == "nli":
                first_dataset, _ = get_nli_dataset(dataset_name=first_sub_dir)
            
            print(f"\n{'='*60}")
            print(f"Computing merge weights ONCE for anchor_id={anchor_id}")
            print(f"Using dataset from: {first_sub_dir}")
            print(f"{'='*60}")
            
            if args.learning_algo not in ["lorahub", "fisher_with_data"]:
                module_weights, new_cache, algo_timing = learning_function(
                    lora_module_list=lora_module_list,
                    dataset=first_dataset,
                    max_inference_step=40,
                    batch_size=batch_size,
                    args=args,
                    model=model,
                    cache=cache,
                    preprocessor=preprocessor,
                    layer_list=layer_list,
                    lora_config=lora_config,
                    target_lora_module=subtask2lora_module[first_sub_dir],
                    anchor_id=anchor_id
                )
                # Collect timing from algorithm.py
                timing_stats["rotation_times"].append({"anchor_id": anchor_id, "time_sec": algo_timing["rotation_time"]})
                timing_stats["merge_times"].append({"anchor_id": anchor_id, "time_sec": algo_timing["merge_time"]})
                print(f"⏱️ Rotation time (rotate_model): {algo_timing['rotation_time']:.2f}s")
                print(f"⏱️ Merge time: {algo_timing['merge_time']:.2f}s")
                print("module_weights:", module_weights)
            
            # ======================================================================
            # Step 3: Iterate over all sub_dirs, only switching score head
            # ======================================================================
            for sub_dir in sub_dirs:
            # for sub_dir in [sub_dirs[3]]:
                if args.learning_algo in ["lorahub"]:
                    if args.task_type == "lorahub":
                        example_file_path = os.path.join(folder, sub_dir, "example.jsonl")
                        example_dataset = get_lorahub_dataset(example_file_path, random_seed=seed, tokenizer=tokenizer)
                    elif args.task_type == "glue":
                        example_dataset, _ = get_glue_dataset(dataset_name=sub_dir, tokenizer=tokenizer)
                    elif args.task_type == "nli":
                        example_dataset, _ = get_nli_dataset(dataset_name=sub_dir)
                    module_weights, new_cache, algo_timing = learning_function(
                        lora_module_list=lora_module_list,
                        dataset=example_dataset,
                        max_inference_step=40,
                        batch_size=batch_size,
                        args=args,
                        model=model,
                        cache=cache,
                        preprocessor=preprocessor,
                        layer_list=layer_list,
                        lora_config=lora_config,
                        target_lora_module=subtask2lora_module[sub_dir],
                        anchor_id=anchor_id
                    )
                print(f"\n--- Evaluating sub_dir: {sub_dir} (reusing merge weights, loading score head) ---")
                
                # Reload model only (cache and tokenizer are already loaded)
                model_for_task = load_base_model_only(
                    lora_config=lora_config,
                    model_name_or_path=flan_model_name, 
                    model_type=task2model_type[args.task_type],
                )
                model_for_task.config.pad_token_id = model_for_task.config.eos_token_id
                
                # Set final weights with the PRE-COMPUTED module_weights and new_cache
                # but use the score head from this sub_dir's target_lora_module
                
                # Get test dataset for this sub_dir
                if args.task_type == "lorahub":
                    test_file_path = os.path.join(folder, sub_dir, "zero_shot.jsonl")
                    test_dataset = get_lorahub_dataset(test_file_path, random_seed=seed, tokenizer=tokenizer, test=True)
                elif args.task_type == "glue":
                    _, test_dataset = get_glue_dataset(dataset_name=sub_dir, tokenizer=tokenizer)
                elif args.task_type == "nli":
                    _, test_dataset = get_nli_dataset(dataset_name=sub_dir)
                merged_model = set_final_weights(
                    model_for_task, 
                    module_weights, 
                    lora_module_list, 
                    new_cache, 
                    subtask2lora_module[sub_dir]  # Load score head for this specific task
                )
                
                evaluation_function = get_evaluation_function(
                    task_type=args.task_type, 
                    mask_class=None if args.task_type == "lorahub" else MASK_CLASS_MAP[args.task_type][sub_dir]
                )
                # Time evaluation
                eval_start = time.time()
                _, task_acc = evaluation_function(
                    dataset=test_dataset,
                    model_or_name_path=merged_model,
                    tokenizer_or_tokenizer_path=tokenizer,
                    batch_size=batch_size,
                    regression=sub_dir in ["stsb"]
                )
                eval_time = time.time() - eval_start
                if sub_dir not in timing_stats["eval_times"]:
                    timing_stats["eval_times"][sub_dir] = []
                timing_stats["eval_times"][sub_dir].append({"anchor_id": anchor_id, "time_sec": eval_time})
                task_perf_list[sub_dir].append(task_acc)
        # Calculate overall performance for this seed across all tasks
        all_perfs = []
        for task, perfs in task_perf_list.items():
            all_perfs.extend(perfs)
        
        if all_perfs:
            avg_perf = sum(all_perfs) / len(all_perfs)
            max_perf = max(all_perfs)
        else:
            avg_perf, max_perf = 0.0, 0.0
        
        print(f"Seed {seed} - Average perf across all tasks: {avg_perf:.4f}, Best single task perf: {max_perf:.4f}")
        print(f"Task-wise performance: {task_perf_list}")
        
        import datetime
        now = datetime.datetime.now()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
        
        # Compute timing summaries
        avg_prep_time = sum(t["time_sec"] for t in timing_stats["preprocessor_init_times"]) / len(timing_stats["preprocessor_init_times"]) if timing_stats["preprocessor_init_times"] else 0
        avg_rot_time = sum(t["time_sec"] for t in timing_stats["rotation_times"]) / len(timing_stats["rotation_times"]) if timing_stats["rotation_times"] else 0
        avg_merge_time = sum(t["time_sec"] for t in timing_stats["merge_times"]) / len(timing_stats["merge_times"]) if timing_stats["merge_times"] else 0
        avg_eval_times = {sub: sum(t["time_sec"] for t in times) / len(times) for sub, times in timing_stats["eval_times"].items()}
        total_eval_time = sum(sum(t["time_sec"] for t in times) for times in timing_stats["eval_times"].values())
        
        print(f"\n⏱️ Timing Summary:")
        print(f"  Avg preprocessor init time: {avg_prep_time:.2f}s")
        print(f"  Avg rotation time (rotate_model): {avg_rot_time:.2f}s")
        print(f"  Avg merge time: {avg_merge_time:.2f}s")
        print(f"  Total eval time: {total_eval_time:.2f}s")
        
        results.append({
            "seed": seed,
            "average_perf_across_tasks": avg_perf,
            "max_perf_single_task": max_perf,
            "task_perf_list": task_perf_list,
            "timestamp": timestamp,
            "timing": {
                "preprocessor_init_times": timing_stats["preprocessor_init_times"],
                "rotation_times": timing_stats["rotation_times"],
                "merge_times": timing_stats["merge_times"],
                "eval_times": timing_stats["eval_times"],
                "avg_preprocessor_init_time_sec": avg_prep_time,
                "avg_rotation_time_sec": avg_rot_time,
                "avg_merge_time_sec": avg_merge_time,
                "avg_eval_times_sec": avg_eval_times,
                "total_eval_time_sec": total_eval_time,
            }
        })
    # Calculate cross-seed statistics for each task
    task_stats = {}
    for sub_dir in sub_dirs:
        task_perfs_across_seeds = []
        for result in results:
            if sub_dir in result["task_perf_list"]:
                task_perfs_across_seeds.extend(result["task_perf_list"][sub_dir])
        
        if task_perfs_across_seeds:
            task_stats[sub_dir] = {
                "mean": sum(task_perfs_across_seeds) / len(task_perfs_across_seeds),
                "max": max(task_perfs_across_seeds),
                "min": min(task_perfs_across_seeds),
                "std": (sum((x - sum(task_perfs_across_seeds)/len(task_perfs_across_seeds))**2 for x in task_perfs_across_seeds) / len(task_perfs_across_seeds))**0.5,
                "all_values": task_perfs_across_seeds
            }
    
    # Calculate overall statistics across all seeds and tasks
    all_perfs_all_seeds = []
    for result in results:
        for task_perfs in result["task_perf_list"].values():
            all_perfs_all_seeds.extend(task_perfs)
    
    overall_stats = {
        "mean": sum(all_perfs_all_seeds) / len(all_perfs_all_seeds) if all_perfs_all_seeds else 0,
        "max": max(all_perfs_all_seeds) if all_perfs_all_seeds else 0,
        "min": min(all_perfs_all_seeds) if all_perfs_all_seeds else 0,
        "num_tasks": len(sub_dirs),
        "num_seeds": len(results)
    }
    
    print("\n" + "="*60)
    print("FINAL SUMMARY:")
    print("="*60)
    print(f"Overall mean performance: {overall_stats['mean']:.4f}")
    print(f"Overall max performance: {overall_stats['max']:.4f}")
    print(f"Overall min performance: {overall_stats['min']:.4f}")
    print(f"\nPer-task statistics (across all seeds):")
    for task, stats in task_stats.items():
        print(f"  {task}: mean={stats['mean']:.4f}, std={stats['std']:.4f}, max={stats['max']:.4f}, min={stats['min']:.4f}")
    
    result_path = f'results_{args.learning_algo}_{args.task_type}'
    if not os.path.exists(result_path):
        os.makedirs(result_path)
    file_name = os.path.join(
        result_path, 
        f"{args.task_type}_{args.combination_type}_{args.loss_fn}_{'-'.join([k for k, v in vars(args).items() if isinstance(v, bool) and v])}"
    )
    
    # Save results with additional summary
    final_output = {
        "individual_seed_results": results,
        "task_statistics": task_stats,
        "overall_statistics": overall_stats
    }
    
    with open(f'{file_name}.jsonl', "w") as f:
        f.write(json.dumps(final_output, indent=2))

    # with open(f'{file_name}.pkl', 'wb') as f:
    #     pickle.dump(all_caches, f)


if __name__ == "__main__":
    if not os.path.exists("datasets/data_bbh"):
        # download dataset
        os.system("wget https://github.com/sail-sg/lorahub/releases/download/0.1/data_bbh.zip")
        # unzip
        os.system("unzip data_bbh.zip -d datasets")
    import argparse
    parser = argparse.ArgumentParser()
    # Rotation
    parser.add_argument("-r", "--rotate", action="store_true",
                        help="whether to rotate the modules in each run")
    parser.add_argument("-no", "--non_ortho", action="store_true",
                        help="whether to use non-ortho rotation")
    # Training
    parser.add_argument("-t", "--train_rotator", action="store_true",
                        help="whether to train the rotator")
    parser.add_argument("-l", "--loss_fn", type=str, default="mse_loss", choices=["mse_loss", "pull_push_loss"],
                        help="the loss function to use when training the rotator")
    parser.add_argument("-s", "--steps", type=int, default=100,
                        help="the training steps for the rotator")
    # Ablations
    parser.add_argument("--A_only", action="store_true",)
    parser.add_argument("--B_only", action="store_true",)
    parser.add_argument("--encoder_only", action="store_true",)
    parser.add_argument("--decoder_only", action="store_true",)
    parser.add_argument("--task_type", type=str, default="lorahub", choices=["lorahub", "glue", "nli"],
                        help="the type of task to evaluate")
    parser.add_argument("--combination_type", type=str, default="linear",
                        help="the combination type to use when merging the LoRA modules")
    parser.add_argument("--learning_algo", type=str, default="lorahub", 
                        choices=["lorahub", "vanilla", "huggingface", "regmean", "fisher", "fisher_with_data"],
                        help="the learning algorithm to use (regmean: RegMean merging, fisher: Fisher merging with magnitude approximation, fisher_with_data: Fisher merging with gradient-based computation)")
    args = parser.parse_args()

    if args.train_rotator:
        args.rotate = True
        args.non_ortho = True
    # evaluate the model
    # evaluate_flan_results_zero_shot("data_bbh", "google/flan-t5-large")
    # # five shot for flan models
    # evaluate_flan_results_few_shot("data_bbh", "google/flan-t5-large")
    # five shot for lorahub models
    if args.task_type == "lorahub":
        evaluate_lorahub_results_few_shot("datasets/data_bbh", "google/flan-t5-large", args=args)
    elif args.task_type == "glue":
        evaluate_lorahub_results_few_shot("cached_lora_models/glue", "meta-llama/Llama-3.1-8B", args=args)
    elif args.task_type == "nli":
        evaluate_lorahub_results_few_shot("cached_lora_models/nli", "meta-llama/Llama-3.1-8B", args=args)
