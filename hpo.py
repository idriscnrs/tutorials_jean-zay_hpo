import argparse
import optuna
import os
import sys
import time
from contextlib import redirect_stdout, redirect_stderr
from cifar10_resnet4 import main as train_model


def objective(trial):
    """Fonction objectif pour Optuna : définit les hyperparamètres et exécute un entraînement."""
    batch_size = trial.suggest_int('batch_size', 16, 128, log=True)
    learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-1, log=True)
    momentum = trial.suggest_float('momentum', 0.5, 0.95)


    experiment_name = trial.study.study_name

    # Construire le dossier de logs spécifique à l'expérience
    log_dir = os.path.join(experiment_name, "logs")
    os.makedirs(log_dir, exist_ok=True)

    # Préparer le nom du fichier de log
    param_str = f"bs-{batch_size}_lr-{str(learning_rate).replace('.', '-')}_mom-{str(momentum).replace('.', '-')}"
    log_filename = os.path.join(log_dir, f"trial_{trial.number}_{param_str}.txt")


    # Rediriger stdout et stderr vers un fichier de log
    with open(log_filename, "w") as f:
        with redirect_stdout(f), redirect_stderr(f):
            accuracy = train_model(
                batch_size=batch_size,
                learning_rate=learning_rate,
                momentum=momentum,
                epochs=4
            )

    return accuracy


def main(db_user: str, db_password: str, db_host: str, db_port: int, db_name: str, experiment_name: str, n_trials: int):
    """Fonction principale : gère la configuration d'Optuna et lance l'optimisation."""
    
    print(f"[INFO] Connexion à la base de données : {storage_url}")
    print(f"[INFO] Nom de l'expérience : {experiment_name}")

    storage_url = f"postgresql://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}"
    storage = optuna.storages.RDBStorage(
        url=storage_url,    
    )

    study = optuna.create_study(
        study_name=experiment_name,
        storage=storage,
        direction="maximize",
        load_if_exists=True
    )

    # Lancer l'optimisation
    study.optimize(objective, n_trials=n_trials)

    # Résumé du meilleur essai
    print("\n=== Best Trial ===")
    trial = study.best_trial
    print(f"  Value: {trial.value}")
    print("  Params:")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")


if __name__ == "__main__":
    # --- Parsing des arguments CLI ---
    parser = argparse.ArgumentParser(description="Optimisation d’hyperparamètres CIFAR10 avec Optuna")

    parser.add_argument("--db_user", type=str, required=True, help="Nom d'utilisateur PostgreSQL")
    parser.add_argument("--db_password", type=str, required=True, help="Mot de passe PostgreSQL")
    parser.add_argument("--db_host", type=str, default="localhost", help="Adresse du serveur PostgreSQL (par défaut: localhost)")
    parser.add_argument("--db_port", type=int, default=5432, help="Port du serveur PostgreSQL (par défaut: 5432)")
    parser.add_argument("--db_name", type=str, required=True, help="Nom de la base de données Optuna")
    parser.add_argument("--experiment_name", type=str, required=True, help="Nom de l'expérience Optuna")
    parser.add_argument("--n_trials", type=int, default=100, help="Nombre d’essais à lancer (par défaut: 100)")

    args = parser.parse_args()

    main(
        db_user=args.db_user,
        db_password=args.db_password,
        db_host=args.db_host,
        db_port=args.db_port,
        db_name=args.db_name,
        experiment_name=args.experiment_name,
        n_trials=args.n_trials
    )
