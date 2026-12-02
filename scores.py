import numpy as np
from skimage import metrics
from sklearn.metrics import mean_squared_error
from scipy.stats import entropy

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
    ssim = metrics.structural_similarity(target, output, data_range=1.0, channel_axis=-1)
    return ssim

def KL(output, target, bins=256, eps=1e-10):
    output = np.asarray(output, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)

    if output.shape != target.shape:
        raise ValueError("As imagens devem possuir as mesmas dimensões.")

    if output.ndim == 2:
        output = output[..., np.newaxis]
        target = target[..., np.newaxis]

    if output.ndim != 3:
        raise ValueError("Esperado formato HxW ou HxWxC.")

    kl_por_canal = []

    for c in range(target.shape[2]):
        t = target[..., c].ravel()
        o = output[..., c].ravel()

        # Intervalo comum para ambas as imagens
        vmin = min(t.min(), o.min())
        vmax = max(t.max(), o.max())

        if vmin == vmax:
            kl_por_canal.append(0.0)
            continue

        hist_t, edges = np.histogram(t, bins=bins,
                                     range=(vmin, vmax))
        hist_o, _ = np.histogram(o, bins=edges)

        p = hist_t.astype(np.float64) + eps
        q = hist_o.astype(np.float64) + eps

        p /= p.sum()
        q /= q.sum()

        kl_por_canal.append(entropy(p, q))

    return float(np.mean(kl_por_canal))

def export_metrics_csv(input, output, results_dir, target=None):

    if target is None:
        return None

    ssim = SSIM(output, target)
    kl = KL(output, target)

    metrics = np.array([
        ssim,
        kl
    ])

    headers = [
        "ssim",
        "kl"
    ]

    np.savetxt(
        f'{results_dir}/metrics.csv',
        metrics.reshape(1, -1),
        delimiter=",",
        fmt="%.4f",
        header=",".join(headers),
        comments=""
    )

    return f'ssim: {ssim:.4f}, kl: {kl:.4f}'