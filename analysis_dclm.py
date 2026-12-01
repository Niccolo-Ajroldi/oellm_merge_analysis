"""

"""

import pandas as pd
import pdb

from utils import parse_exp_name
from utils_dclm import clean_scores, avg_score
from utils_plot import barplot_at_d, lineplot

STABLE_SUFFIX = '_300B'
Ds = [6, 12, 20, 30, 50, 80, 120, 200]
DECAY_POINTS = [f'{D}B' for D in Ds]


def main(exp_name: str, skip: int = None):

    # Load df
    decay_csv = "data/dclm_decays.csv"
    wa_csv = "data/dclm_wa_01.csv"
    df_decay = pd.read_csv(decay_csv)
    df_wa = pd.read_csv(wa_csv)

    model_size, lr, bsz = parse_exp_name(exp_name)
    stable_name = f"{exp_name}{STABLE_SUFFIX}"

    # limit to a single model_path
    wa = df_wa[df_wa["model_path"].str.contains(stable_name, regex=False)].copy()
    decay = df_decay[df_decay["model_path"].str.contains(exp_name, regex=False)].copy()

    # preprocess DCLM score
    wa = clean_scores(wa, "merge") # merge is a unique identifier since exp_name is fixed
    decay = clean_scores(decay, "model_path")

    # split `merge_weighting` in two columns: `merge_weighting` and `skip`
    wa[['merge_weighting', 'skip_factor']] = wa['merge_weighting'].str.extract(r'^(.*?)(?:-skip(\d+))?$')
    wa['skip_factor'] = wa['skip_factor'].fillna(1).astype(int)

    # split wa in no-decay and wa schemes
    no_decay = wa[wa["merge_n_ckpts"] == 1]
    wa = wa[wa["merge_n_ckpts"] > 1]

    # limit analysis to a certain skip factor
    skip_factor = skip if skip is not None else 1
    wa = wa[wa.skip_factor == skip_factor]

    # avg scores, grouping by merge_tokens_B as well as the averaging configuration
    # TODO: drop unused columns in no_decay or no_decay_avg!
    no_decay_avg = avg_score(no_decay, ["merge", "merge_tokens_B", "merge_n_ckpts", "merge_weighting", "skip_factor"])
    no_decay_avg.rename(columns = {'avg_score': 'score'}, inplace=True)
    wa_avg = avg_score(wa, ["merge", "merge_tokens_B", "merge_n_ckpts", "merge_weighting", "skip_factor"])
    wa_avg.rename(columns = {'avg_score': 'score'}, inplace=True)
    decay_avg = avg_score(decay, ["tokens_B"])
    decay_avg.rename(columns = {'avg_score': 'score'}, inplace=True)

    lineplot(
        wa_avg, no_decay_avg, decay_avg, 
        model_size, lr, bsz,
        checkpoint_run_name=stable_name,
        ylabel=r"Downstream Acc (DCLM-core-22) $\uparrow$",
        title=fr"Performance across training (N={model_size}, $\eta$={lr}, $b$={bsz})",
        save_dir=f"plots/dclm/{exp_name}",
        show=False,
        display_ckpts=True,
        )

    barplot_at_d(
        wa_avg, no_decay_avg, decay_avg, 
        model_size, lr, bsz,
        ylabel=r"Downstream Acc (DCLM-core-22) $\uparrow$",
        save_dir=f"plots/dclm/{exp_name}",
        show=False,
        )


if __name__ == "__main__":

    # exp_name = "dense_130M_xm01_lr0.002_gbsz128_beta20.99"
    exp_name = "dense_1_7B_xm01_lr0.0005_gbsz256_beta20.95"

    skip = 1

    main(exp_name, skip)
 