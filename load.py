import numpy as np
import segyio


def max_min_normalization(sample):
        
        sample = np.asarray(sample, dtype=float)
        min_val = np.abs(np.min(sample))
        max_val = np.abs(np.max(sample))

        out = sample.copy()
        out = np.where(out < 0, out / min_val, out)
        out = np.where(out > 0, out / max_val, out)
        
        return out


def hessian_normalization(sample, eps = 1e-10):
        
        max_val = np.max(sample)
        min_val = eps
        
        out  = sample / max_val
        out = np.where(out < min_val, min_val, out)
        return out


def normalization_by_hessian(out, hessian, inv):
        # Normalize the sample by its Hessian values
        if inv:
            out = out / hessian
        else:
            out = out * hessian
        return out


def zScore(data, mean = None, std = None, n_std = 3):
    mean = np.mean(data) if mean is None else mean
    std = np.std(data) if std is None else std
    return (data) / (std * n_std)


def load_data(data_path: str, n_traces = None, n_shots = None):
    assert n_traces is not None or n_shots is not None, 'n_traces and n_shots must be informed'
    arr = np.fromfile(data_path, dtype=np.float32).reshape(n_traces, n_shots).T
    data = arr.astype(np.float64)

    return data


def norm_data(data, hess, shift = 0):
    hessian = hessian_normalization(hess) + shift
    sample = max_min_normalization(data)
    hsample = normalization_by_hessian(sample, hessian, True)
    final_sample = max_min_normalization(hsample)

    return final_sample