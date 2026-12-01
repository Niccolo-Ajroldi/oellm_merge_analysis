import re
import numpy as np
from typing import Tuple


FORMAT_BILLIONS = lambda x: f"{float(x)/1e9:g}B"
FORMAT_N = lambda x: f"{float(x)/1e9:.2g}B"
FORMAT_D = lambda x: f"{float(x)/1e9:g}B"

# Approximate param counts
Ns_approx = [
    .05e9, 
    .13e9, 
    .3e9, 
    .6e9, 
    1e9, 
    1.7e9
]
Ns = [
    47_557_632,
    124_455_168,
    301_880_320,
    588_544_000,
    983_138_304,
    1_713_504_256
]
N_to_N_approx = {N: N_approx for N, N_approx in zip(Ns, Ns_approx)}
N_approx_to_N = {N_approx: N for N, N_approx in zip(Ns, Ns_approx)}

# x-ticks for plots
N_ticks = [0.05e9, 0.1e9, 0.2e9, 0.4e9, 0.8e9, 1.6e9]
D_ticks = [5e9, 10e9, 20e9, 40e9, 80e9, 160e9,]

def format_sci_latex(a):
    """Return LaTeX string for a in scientific notation (mantissa · 10^{exp})."""
    exp = int(np.floor(np.log10(a)))
    mant = a / 10**exp
    return rf"{mant:.2f} \cdot 10^{{{exp}}}"

SEQ_LEN = 4096


def parse_exp_name(exp_name: str) -> Tuple[float, float, int]:
    match = re.search(r"dense_(\d+(?:_\d+)?)([MB])?_.*_lr([\d.]+)_gbsz(\d+)", exp_name)
    if not match:
        raise ValueError(f"Invalid experiment name: {exp_name}")

    size, unit, lr, bsz = match.groups()

    size = float(size.replace("_", "."))
    model_size = size / 1000 if unit == "M" else size

    return model_size, float(lr), int(bsz)