# Exploiting Symmetry in Low-Rank Decomposition for LoRA Fusion

## Preparation
```bash
conda env create -f env.yml
conda activate gra
python ft.py
python KnOTS/training_scripts/nli_training.py
python download_flan.py
python lorahub/constant.py
```

## Run
```bash
python main.py --task_type glue # nli, lorahub (alias of bbh in this context)
```
