# Tutorial Hyperparameters Optimization on Jean Zay supercomputer

This project implements hyperparameter optimization (HPO) for a lightweight ResNet4 model on the CIFAR-10 dataset using **Optuna**. It is designed for large-scale HPO experiments with multi-processing.

---

## Table of Contents

- [Project Structure](#project-structure)  
- [Setup](#setup)  
- [Database Setup](#database-setup)  
- [Training Script](#training-script)  
- [Hyperparameter Optimization](#hyperparameter-optimization)  
- [Slurm Job Submission](#slurm-job-submission)  
- [Logging](#logging)  
- [Notes](#notes)  

---

## Project Structure

- `cifar10_resnet4.py` – Implementation of a lightweight ResNet4 model for CIFAR-10 and training routines.  
- `hpo.py` – Optuna hyperparameter optimization script.  
- `hpo_resnet4.slurm` – Slurm job script for launching large-scale HPO experiments.  
- `README.md` – This documentation.  

---

## Setup

```bash
module purge
module load pytorch-gpu/py3/2.8.0
module load postgresql
```

## Database Setup

Optuna requires a database for storing trials. This project uses PostgreSQL because we want to be able to scale.

1. Create a folder for PostgreSQL data:
```bash
mkdir -p $SCRATCH/RDB_data
initdb -D $SCRATCH/RDB_data
```
2. Start the PostgreSQL server:
```bash
pg_ctl -D $SCRATCH/RDB_data -o "-p 5433" -l $SCRATCH/RDB_data/logfile start
```
3. Create user and database for Optuna:
```bash
psql -p 5433 postgres
CREATE USER optuna_user WITH PASSWORD 'mypassword';
CREATE DATABASE optuna_db OWNER optuna_user;
```
4. Verify connection:
```python
import psycopg2
conn = psycopg2.connect(
    host="localhost",
    port=5433,
    dbname="optuna_db",
    user="optuna_user",
    password="mypassword"
)
```
5. Stop the server after testing:
```bash
pg_ctl -D $SCRATCH/RDB_data stop
```

## Training Script

**cifar10_resnet4.py** implements:

- ResNet4 – Ultra-lightweight ResNet model.
- Training & Validation loops with automatic mixed precision (AMP).
- Accuracy metric tracking.
- Argument parsing for batch size, learning rate, momentum, and epochs.

Usage:
```bash
python cifar10_resnet4.py --batch-size 128 --learning-rate 0.3 --momentum 0.9 --epochs 4
#~60s on V100 with val_acc=0.7864
```


## Hyperparameter Optimization:

**hpo.py** defines the Optuna study:

- Optimizes batch size, learning rate, and momentum.
- Supports multiple workers sharing a PostgreSQL backend for distributed trials.
- Saves logs for each trial in a dedicated file.

Example:
```bash
python hpo.py \
    --db_user optuna_user \
    --db_password mypassword \
    --db_host localhost \
    --db_port 5433 \
    --db_name optuna_db \
    --experiment_name CIFAR10-RESNET4 \
    --n_trials 50
```


## Slurm Job Submission

run_hpo_NxGv100.slurm is configured for:

- Multi-node (N), multi-GPU (G) multi-process HPO scaling.
- Automatic setup of experiment directories and logs.

To reuse the Slurm scripts, you will need to change the Slurm accounting parameters to yours.

Submit the job with 2nodes :
```bash
sbatch run_hpo_2x4v100.slurm
```

Each worker launches Optuna trials in parallel, and all results are stored in the PostgreSQL backend.


## Logging

- Logs for each trial are saved in EXPERIMENT_NAME/logs/.
- Filenames include the trial number and hyperparameter values.
- Slurm output and error logs are linked in the experiment directory.


## Notes

- ResNet4 training is lightweight: ~60s on V100 & ~50s on A100.
- Total memory GPU usage is low (~500MB)(with 1GB recommended for safety) per trial (bs=128).
- PostgreSQL backend ensures all trials are tracked consistently across multi-node and multi-process experiments.
