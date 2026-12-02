import numpy as np
from skimage import metrics
from sklearn.metrics import mean_squared_error
from scipy.stats import wasserstein_distance

def SNR2(input, output, target):
       
    diff_clean = output - target
    mse_pred_clean = np.mean(np.power(diff_clean, 2))

    diff_noisy = input - target
    mse_noisy_clean = np.mean(np.power(diff_noisy, 2))

    snr2 = 1 - (np.sqrt(mse_pred_clean) / np.sqrt(mse_noisy_clean))

    return snr2

def PSNR(output, target):          
    psnr = metrics.peak_signal_noise_ratio(target, output, data_range=2)
    return psnr

def MSE(output, target):
    mse = mean_squared_error(target, output)
    return mse

def SSIM(output, target):
    # Convert tensors to NumPy if needed
    if hasattr(output, 'detach'):
        output = output.detach().cpu().numpy()
        if output.ndim == 4 and output.shape[1] == 1:  # If output is (N, 1, H, W), squeeze the channel dimension
            output = np.squeeze(output, axis=1)
    if hasattr(target, 'detach'):
        target = target.detach().cpu().numpy()
        if target.ndim == 4 and target.shape[1] == 1:  # If target is (N, 1, H, W), squeeze the channel dimension
            target = np.squeeze(target, axis=1)

    # Use channel_axis for color images (H, W, C); use None for grayscale (H, W)
    channel_axis = -1 if output.ndim == 3 else None

    data_range = 2 #target.max() - target.min()

    return metrics.structural_similarity(
        target, output,
        data_range=data_range,
        channel_axis=channel_axis,
    )

def KL_Divergence(output, target):
    """
    KL(P || Q) a partir de histogramas normalizados.

    p_samples, q_samples: arrays com os valores (ex: pixels, intensidades, amostras)
    bins: número de bins do histograma
    eps: suavização para evitar log(0) e divisão por zero
    base: np.e para nats, 2 para bits
    """
    bins = 256
    eps = 1e-10
    base = np.e
    
    target = np.asarray(target, dtype=np.float64).ravel()
    output = np.asarray(output, dtype=np.float64).ravel()

    # Mesmos bins para as duas distribuições, senão a comparação não faz sentido
    vmin = min(target.min(), output.min())
    vmax = max(target.max(), output.max())
    edges = np.linspace(vmin, vmax, bins + 1)

    # Histograma (contagens)
    count_target, _ = np.histogram(target, bins=edges)
    count_output, _ = np.histogram(output, bins=edges)

    # Divide pelo número de registros -> distribuição de probabilidade
    ct = count_target / target.size
    co = count_output / output.size

    # Suavização e renormalização
    ct = ct + eps
    co = co + eps
    ct /= ct.sum()
    co /= co.sum()

    # KL(P || Q) = sum p * log(p / q)
    kl = np.sum(ct * np.log(ct / co))
    return kl / np.log(base) 
    
def Wasserstein_Distance(output, target):
    return wasserstein_distance(target.ravel(), output.ravel())


def Pearson_Correlation(output, target):
    # Flatten the arrays to 1D
    output_flat = output.ravel()
    target_flat = target.ravel()

    # Calculate the Pearson correlation coefficient
    correlation_matrix = np.corrcoef(output_flat, target_flat)
    pearson_correlation = correlation_matrix[0, 1]

    return pearson_correlation

def export_metrics_csv(input, output, results_dir, target=None):

    if target is None:
        return None

    ssim = SSIM(output, target)
    kl = KL_Divergence(output, target)
    wd = Wasserstein_Distance(output, target)
    pc = Pearson_Correlation(output, target)

    metrics = np.array([
        ssim,
        kl,
        wd,
        pc
    ])

    headers = [
        "ssim",
        "kl",
        "wd",
        "pc"
    ]

    np.savetxt(
        f'{results_dir}/metrics.csv',
        metrics.reshape(1, -1),
        delimiter=",",
        fmt="%.4f",
        header=",".join(headers),
        comments=""
    )

    return f'ssim: {ssim:.4f}, kl: {kl:.4f}\nwd: {wd:.4f}, pc: {pc:.4f}'