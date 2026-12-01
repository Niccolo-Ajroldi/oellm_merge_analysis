"""

"""

from utils import parse_exp_name
from utils_data import get_loss_data
from utils_plot import barplot_at_d, lineplot

STABLE_SUFFIX = '_300B'


def main(exp_name: str, skip: int = None):

    wa, no_decay, decay = get_loss_data(exp_name)

    model_size, lr, bsz = parse_exp_name(exp_name)
    stable_name = f"{exp_name}{STABLE_SUFFIX}"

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
 