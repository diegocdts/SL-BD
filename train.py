"""
train.py
=========

Script de treinamento do método SSL-BD, seguindo os passos descritos na
Seção 2.1 (Figura 1) e as configurações experimentais da Seção 3 do
artigo:

    - otimizador Adam, taxa de aprendizado constante de 1e-5;
    - até 10.000 épocas de treinamento;
    - função de perda: erro quadrático entre dado observado e
      reconstruído (Equação 8);
    - parâmetro de esparsidade relativa mu cresce ao longo das épocas
      (Equação 7).

Uso:
    from train import train_ssl_bd
    resultado = train_ssl_bd(seismic_data)  # seismic_data: np.ndarray (Ntr, L)
"""

import numpy as np
import torch
import os
import copy

from wavelet_estimation import estimate_zero_phase_wavelet
from losses import relative_sparsity_mu
from model import SSLBD
from visualization import plot_wavelets
from load import load_data, zScore, norm_data


def train_ssl_bd(
    seismic_data: np.ndarray,
    ground_truth: np.ndarray = None,
    epochs: int = 10000,
    lr: float = 1e-5,
    base_channels: int = 16,
    device: str = None,
    verbose_every: int = 500,
    results_dir: str = None,
    wavelet_title: str = None
):
    """
    Executa o treinamento completo do SSL-BD sobre um dado sísmico 2D.

    Parâmetros
    ----------
    seismic_data : np.ndarray, shape (n_traces, n_samples)
        Dado sísmico observado (Y_obs).
    ground_truth : np.ndarray, shape (n_traces, n_samples)
        Dado sísmico verdadeiro (R_real).
    epochs : int
        Número máximo de épocas de treinamento (artigo: 10.000).
    lr : float
        Taxa de aprendizado do otimizador Adam (artigo: 1e-5).
    base_channels : int
        Número de canais da primeira camada da rede de refletividade.
    device : str, opcional
        'cuda' ou 'cpu'. Se None, usa GPU se disponível.
    verbose_every : int
        A cada quantas épocas imprimir o valor da perda.
    results_dir: str
        Caminho para salvar resultados
    wavelet_title: str
        Titulo da wavelet

    Retorna
    -------
    dict com:
        'model'        : o modelo SSLBD treinado
        'wavelet'      : wavelet final estimado (np.ndarray)
        'reflectivity' : refletividade final prevista (np.ndarray)
        'loss_history' : lista com o valor da perda a cada época
    """

    assert results_dir is not None, "O path para os resultados precisa ser definido"

    wavelets_dir = f'{results_dir}/wavelets'
    os.makedirs(wavelets_dir, exist_ok=True)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # --------------------------------------------------------------
    # Passo 1 (Seção 2.2): estimativa do wavelet inicial de fase zero,
    # calculada uma única vez, fora do laço de treinamento.
    # --------------------------------------------------------------
    w0_np = estimate_zero_phase_wavelet(seismic_data)
    w0 = torch.tensor(w0_np, dtype=torch.float32, device=device)

    # dado sísmico obsevado como tensor (batch=1, canal=1, n_traces, n_samples)
    y_obs = torch.tensor(seismic_data, dtype=torch.float32, device=device)
    y_obs = y_obs.unsqueeze(0).unsqueeze(0)

    # ground truth como tensor (batch=1, canal=1, n_traces, n_samples)
    r_real = torch.tensor(ground_truth, dtype=torch.float32, device=device)
    r_real = r_real.unsqueeze(0).unsqueeze(0)

    # --------------------------------------------------------------
    # Passo 2: treinamento do modelo com otimizador Adam e lr=1e-5, (conforme Seção 3)
    # --------------------------------------------------------------
    model = SSLBD(w0=w0, base_channels=base_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    loss_history = []

    lower_loss, best_model_state_dict, best_wavelet, window_wavelet = None, None, None, None

    for epoch in range(epochs):
        r_epoch = epoch / max(epochs - 1, 1)
        mu = relative_sparsity_mu(r_epoch)  # Equação 7

        optimizer.zero_grad()

        outputs = model(y_obs, mu=mu, r_real=r_real)  # passos 2-4 da Seção 2.1
        loss = outputs["loss"]

        # atualização dos parâmetros via retropropagação (passo 4)
        loss.backward()
        optimizer.step()

        loss_history.append(loss.item())

        if lower_loss is None or loss.item() < lower_loss:
            lower_loss = loss.item()
            best_model_state_dict = copy.deepcopy(model.state_dict())
            best_wavelet = outputs["wavelet"].detach().cpu().numpy()
            window_wavelet = best_wavelet

        if verbose_every and (epoch % verbose_every == 0 or epoch == epochs - 1):
            print(f"época {epoch:6d} | perda = {loss.item():.6e} | mu = {mu:.4f}")
            if window_wavelet is not None:
                np.save(f'{wavelets_dir}/wavelet_epoch_{epoch}.npy', window_wavelet)
                window_wavelet = None

    # --------------------------------------------------------------
    # Passo 3: salva melhor modelo e wavelet e refletividade correspondentes
    # --------------------------------------------------------------
    torch.save({"model_state_dict": best_model_state_dict}, f'{results_dir}/model.pth')

    np.save(f'{results_dir}/best_wavelet.npy', best_wavelet)
    np.save(f'{results_dir}/loss_history.npy', loss_history)

    plot_wavelets(wavelets_dir, title=wavelet_title)


def call_train(configs, results_dir, wavelet_title):
    print(f'TRAINING: Epochs: {configs.epochs} - lr: {configs.lr} - Base Channels: {configs.base_channels}')

    seismic_data = load_data(configs.train_y_path, configs.n_traces, configs.n_shots)
    print(f'Y: Shape: {seismic_data.shape}  - min: {seismic_data.min():.4f}    - max: {seismic_data.max():.4f}  - Path: {configs.train_y_path}')

    ground_truth = load_data(configs.train_x_path, configs.n_traces, configs.n_shots)
    print(f'X: Shape: {ground_truth.shape}  - min: {ground_truth.min():.4f}    - max: {ground_truth.max():.4f}   - Path: {configs.train_x_path}')

    mask = load_data(configs.mask_path, configs.n_traces, configs.n_shots)
    print(f'M: Shape: {mask.shape}  - min: {mask.min():.4f}    - max: {mask.max():.4f}   - Path: {configs.mask_path}')

    hess_data = load_data(configs.train_hess_path, configs.n_traces, configs.n_shots)
    print(f'H: Shape: {hess_data.shape}  - min: {hess_data.min():.4f}    - max: {hess_data.max():.4f}  - Path: {configs.train_hess_path}')

    seismic_data = seismic_data * mask
    ground_truth = ground_truth * mask

    seismic_data = norm_data(seismic_data[200:532,3500:4900], hess_data[200:532,3500:4900], configs.shift)
    ground_truth = zScore(ground_truth[200:532,3500:4900])
    
    train_ssl_bd(seismic_data=seismic_data, 
                ground_truth=ground_truth, 
                epochs=configs.epochs, 
                lr=configs.lr, 
                base_channels=configs.base_channels, 
                results_dir=results_dir, 
                wavelet_title=wavelet_title)

    print('Fim do treino')

