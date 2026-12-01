import pandas as pd

from utils_dclm import clean_scores, avg_score

STABLE_SUFFIX = '_300B'
B = 1e9


def get_loss_data(exp_name: str):
    """Load and filter loss eval results for a given epxeriment name"""

    # Load df
    decay_csv = "data/loss_decays.csv"
    wa_csv = "data/loss_wa.csv"
    df_decay = pd.read_csv(decay_csv)
    df_wa = pd.read_csv(wa_csv)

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

    return wa, no_decay, decay


def get_dclm_data(exp_name: str):
    """Load and filter dclm eval results for a given epxeriment name"""

    # Load df
    decay_csv = "data/dclm_decays.csv"
    wa_csv = "data/dclm_wa.csv"
    df_decay = pd.read_csv(decay_csv)
    df_wa = pd.read_csv(wa_csv)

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
    
    # drop unused columns
    no_decay = no_decay[['merge_tokens_B', 'score']]

    # avg scores, grouping by tokens_B as well as the averaging configuration
    no_decay_avg = avg_score(no_decay, ["merge_tokens_B"])
    no_decay_avg.rename(columns = {'avg_score': 'score'}, inplace=True)

    wa_avg = avg_score(wa, ["merge", "merge_tokens_B", "merge_n_ckpts", "merge_weighting", "skip_factor"])
    wa_avg.rename(columns = {'avg_score': 'score'}, inplace=True)

    decay_avg = avg_score(decay, ["tokens_B"])
    decay_avg.rename(columns = {'avg_score': 'score'}, inplace=True)
    
    return wa_avg, no_decay_avg, decay_avg
