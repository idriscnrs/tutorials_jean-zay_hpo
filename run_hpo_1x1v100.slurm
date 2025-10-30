#!/bin/bash
#SBATCH --job-name=hpo_resnet4
#SBATCH --output=hpo_resnet4_%j.out
#SBATCH --error=hpo_resnet4_%j.out

#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=20        
#SBATCH --cpus-per-task=2
#SBATCH --hint=nomultithread

##SBATCH --exclusive                   
##SBATCH -C mps

#SBATCH --account=sos@v100
#SBATCH --time=00:30:00
#SBATCH --qos=qos_gpu-dev


# --------------------------
# HPO Configuration
# --------------------------
EXPERIMENT_NAME="CIFAR10-RESNET4_${SLURM_JOB_ID}"

DB_USER="optuna_user"
DB_PASSWORD="mypassword"
DB_PORT=5433
DB_NAME="optuna_db"
N_TRIALS_TOTAL=200


# --------------------------
# Créer l'arborescence de dossiers
# --------------------------
EXPERIMENT_DIR="$PWD/$EXPERIMENT_NAME"

mkdir -p "$EXPERIMENT_DIR"

# Copier les scripts dans le dossier de l'expérience
cp hpo.py cifar10_resnet4.py "$EXPERIMENT_DIR/"

# Copier le script Slurm dans le dossier du job pour référence
cp $0 "$EXPERIMENT_DIR/$SLURM_JOB_ID.slurm"


ln -f "$PWD/hpo_resnet4_${SLURM_JOB_ID}.out" \
       "$EXPERIMENT_DIR/${SLURM_JOB_ID}.out"


# --------------------------
# Environnement
# --------------------------
module purge
module load pytorch-gpu/py3/2.8.0
module load postgresql






# --------------------------
# Identifier le nœud rank 0 et le lancer le serveur PostgreSQL
# --------------------------
DB_HOST=$(srun --ntasks=1 --nodes=1 hostname | head -n 1)

pg_ctl -D $SCRATCH/RDB_data -o "-p $DB_PORT" -l $SCRATCH/RDB_data/logfile start -w -t 120;

sleep 5


TRIALS_PER_TASK=$((N_TRIALS_TOTAL / SLURM_NTASKS))

echo "[INFO] Nombre total d’essais : $N_TRIALS_TOTAL"
echo "[INFO] Nombre de tâches : $SLURM_NTASKS"
echo "[INFO] Essais par tâche : $TRIALS_PER_TASK"


# --------------------------
# Lancer les workers Optuna en parallèle
# --------------------------
echo "[INFO] Lancement des ${SLURM_NTASKS} workers Optuna..."
srun python -u hpo.py \
        --db_user ${DB_USER} \
        --db_password ${DB_PASSWORD} \
        --db_host ${DB_HOST} \
        --db_port ${DB_PORT} \
        --db_name ${DB_NAME} \
        --experiment_name ${EXPERIMENT_NAME} \
        --n_trials ${TRIALS_PER_TASK}

# --------------------------
# Arrêt du serveur PostgreSQL
# --------------------------
echo "[INFO] Arrêt du serveur PostgreSQL"
pg_ctl -D $SCRATCH/RDB_data stop
