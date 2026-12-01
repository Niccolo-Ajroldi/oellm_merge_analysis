"""

"""

import pandas as pd

from utils import parse_exp_name
from utils_plot import barplot_at_d, lineplot

STABLE_SUFFIX = '_300B'
Ds = [6, 12, 20, 30, 50, 80, 120, 200]
DECAY_POINTS = [f'{D}B' for D in Ds]
B = 1e9


def main(exp_name: str, skip: int = None):

    # Load df
    decay_csv = "data/loss_decays.csv"
    wa_csv = "data/loss_wa.csv"
    df_decay = pd.read_csv(decay_csv)
    df_wa = pd.read_csv(wa_csv)

    model_size, lr, bsz = parse_exp_name(exp_name)
    stable_name = f"{exp_name}{STABLE_SUFFIX}"

    # limit to a single model_path
    wa = df_wa[df_wa["experiment"].str.contains(stable_name, regex=False)].copy()
    decay = df_decay[df_decay["job_name"].str.contains(exp_name, regex=False)].copy()

    # prepare dataframe
    decay['tokens_B'] = decay['D'] / B
    decay['score'] = decay['loss']
    decay = decay[['tokens_B', 'score']]

    wa[["merge_tokens_B", "merge_n_ckpts", "merge_weighting"]] = (wa["merge"].str.extract(r"M-(\d+)BT-(\d+)-(.+)"))
    wa[['merge_weighting', 'skip_factor']] = wa['merge_weighting'].str.extract(r'^(.*?)(?:-skip(\d+))?$')
    wa['skip_factor'] = wa['skip_factor'].fillna(1).astype(int)
    wa["merge_tokens_B"] = wa["merge_tokens_B"].astype(int)
    wa["merge_n_ckpts"] = wa["merge_n_ckpts"].astype(int)
    wa["score"] = wa["lm_loss"]
    wa = wa[['merge', 'merge_tokens_B', 'merge_n_ckpts', 'merge_weighting', 'skip_factor', 'score']]

    # split wa in no-decay and wa schemes
    no_decay = wa[wa["merge_n_ckpts"] == 1]
    wa = wa[wa["merge_n_ckpts"] > 1]

    # limit analysis to a certain skip factor
    skip_factor = skip if skip is not None else 1
    wa = wa[wa.skip_factor == skip_factor]

    lineplot(
        wa, no_decay, decay,
        model_size, lr, bsz,
        checkpoint_run_name=stable_name,
        ylabel=r"Validation Loss $\downarrow$",
        title=fr"Performance across training (N={model_size}, $\eta$={lr}, $b$={bsz})",
        save_dir=f"plots/loss/{exp_name}",
        show=False,
        display_ckpts=False,
        maximize=False,
        )

    barplot_at_d(
        wa, no_decay, decay,
        model_size, lr, bsz,
        ylabel=r"Validation Loss $\downarrow$",
        save_dir=f"plots/loss/{exp_name}",
        show=False,
        )


if __name__ == "__main__":
    # exp_name = "dense_130M_xm01_lr0.002_gbsz128_beta20.99"
    exp_name = "dense_1_7B_xm01_lr0.0005_gbsz256_beta20.95"
    
    skip = 1
    
    main(exp_name, skip)
 