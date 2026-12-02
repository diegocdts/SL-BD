import os
import torch
import numpy as np
from types import SimpleNamespace
from pathlib import Path
from datetime import datetime
from train import call_train
from test import call_test
from plot_losses import call_losses

print('Workflow start', datetime.now().strftime("%d/%m/%Y - %H:%M:%S"))

torch.manual_seed(42)

arr = np.loadtxt('/home/src/experiments.csv', delimiter=',', dtype=str, ndmin=2)
loss_paths = []

for line in arr:
    if line[0][0] == '#':
        continue
    directory = line[3]
    configs = {
        "epochs": int(line[0]),
        "lr": float(line[1]),
        "base_channels": int(line[2]),
        "mask_path": os.path.join(directory, line[4]),
        "train_y_path": os.path.join(directory, line[5]),
        "test_y_path": os.path.join(directory, line[6]),
        "train_x_path": os.path.join(directory, line[7]),
        "test_x_path": os.path.join(directory, line[8]),
        "train_hess_path": os.path.join(directory, line[9]),
        "test_hess_path": os.path.join(directory, line[10]),
        "n_traces": int(line[11]),
        "n_shots": int(line[12]),
        "shift": int(line[13])
    }

    configs2 = configs
    configs2["test_y_path"] = configs["train_y_path"]
    configs2["test_x_path"] = configs["train_x_path"]

    configs = SimpleNamespace(**configs)
    configs2 = SimpleNamespace(**configs2)

    dir_name = str(Path(configs.train_y_path).parent.name)

    results_dir = f'/home/src/results/{dir_name}_EP_{configs.epochs}_LR_{configs.lr}_BC_{configs.base_channels}_shift_{configs.shift}'
    wavelet_title = f'{dir_name}_{configs.base_channels}'
    os.makedirs(results_dir, exist_ok=True)

    call_train(configs, results_dir, wavelet_title)
    loss_paths.append(f'{results_dir}/loss_history.npy')

    call_test(configs2, results_dir)

    if configs.train_y_path != configs.test_y_path:
        call_test(configs, results_dir)
        call_test(configs, results_dir, reversed_polarity=True)

call_losses(loss_paths)

print('Workflow end', datetime.now().strftime("%d/%m/%Y - %H:%M:%S"))
