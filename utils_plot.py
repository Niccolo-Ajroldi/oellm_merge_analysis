
from pathlib import Path

import ast
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from utils import D_ticks, FORMAT_D

SEQ_LEN = 4096
STABLE_SUFFIX = '_300B'
Ds_B = [6, 12, 20, 30, 50, 80, 120, 200]
Ds = [d * 1e9 for d in Ds_B]

# ---------- styling ----------

# baseline colors
COLOR_DECAY = "#FF4EBE"
COLOR_NO_DECAY = "#6C4EFF"

# barplot colors
COLOR_MEAN = "#157635"
COLOR_1_SQRT = "#4CB940"
COLOR_COSINE = "#A1D99B"

# lineplot colors
MERGE_CMAP = "Greens"
def get_merge_palette(L_values):
    cmap = plt.get_cmap(MERGE_CMAP)
    n = len(L_values)
    return {
        L: cmap((i + 1) / n)
        for i, L in enumerate(sorted(L_values))
    }
LS_MEAN = "-"
LS_1_SQRT = "--"
LS_COSINE = ":"

# -----------------------------

variants_df = pd.read_csv('data/variants.csv')
variants_df["checkpoint_iters"] = variants_df["checkpoint_iters"].apply(ast.literal_eval)
variants_df["span_B"] = variants_df["checkpoint_iters"].apply(lambda x: (max(x) - min(x)) * 128 * 4096)
span_by_L = variants_df.groupby("n")["span_B"].first().to_dict()
FORMAT_SPAN = lambda x: f"{float(x)/1e9:.2g}BT"

# -----------------------------

checkpoints_df = pd.read_csv("data/full_traj_iters.csv")

# -----------------------------

# Import settings for nice plotting
nb_settings_path = "./settings.py"
with open(nb_settings_path) as f:
    code = f.read()
    exec(code)


def verify_cols(wa_df, decay_df):
    """Ensure all required columns are present, while allowing additional columns."""

    wa_cols = {"merge_tokens_B", "merge_n_ckpts", "merge_weighting", "score"}
    decay_cols = {"tokens_B", "score"}

    if not wa_cols.issubset(wa_df.columns):
        missing = wa_cols - set(wa_df.columns)
        raise ValueError(f"wa_df missing columns: {missing}")

    if not decay_cols.issubset(decay_df.columns):
        missing = decay_cols - set(decay_df.columns)
        raise ValueError(f"decay_df missing columns: {missing}")


def check_for_duplicates(wa_df, decay_df):
    # Raise if there are duplicate D / merging scheme combinations
    wa_key = ["merge_tokens_B", "merge_n_ckpts", "merge_weighting", "skip_factor"]
    if wa_df.duplicated(wa_key).any():
        duplicates = wa_df.loc[wa_df.duplicated(wa_key, keep=False), wa_key]
        raise ValueError(f"Duplicate WA configurations:\n{duplicates}")

    # Raise if there are duplicate decay token counts
    if decay_df["tokens_B"].duplicated().any():
        duplicates = decay_df.loc[decay_df["tokens_B"].duplicated(keep=False), "tokens_B"]
        raise ValueError(f"Duplicate decay token counts:\n{duplicates}")


def barplot_at_d(
    wa_df, no_decay_df, decay_df, 
    model_size, 
    lr, 
    bsz,
    *,
    ylabel=None,
    save_dir=None,
    show=True,
):

    verify_cols(wa_df, decay_df)
    check_for_duplicates(wa_df, decay_df)

    for d in Ds_B:

        # --- Preprocess ---

        wa_d = wa_df[wa_df["merge_tokens_B"] == d]
        no_decay_d = no_decay_df[no_decay_df["merge_tokens_B"] == d]
        decay_d = decay_df[decay_df["tokens_B"] == d]

        # Skip D values with no merge experiments
        if wa_d.empty:
            print(f"Skipping D={d}B: merge experiments not found")
            continue
        if no_decay_d.empty:
            print(f"Skipping D={d}B: no-decay experiments not found")
            continue
        if decay_d.empty:
            print(f"Skipping D={d}B: decay experiments not found")
            continue

        no_decay_score = no_decay_d["score"].item()
        decay_score = decay_d["score"].item()

        # --- Plot ---

        labels = ["No decay", "Decay"]
        scores = [no_decay_score, decay_score]
        colors = [COLOR_NO_DECAY, COLOR_DECAY]

        L_values = sorted(wa_d["merge_n_ckpts"].unique())

        for L in L_values:
            for weighting, color in [
                    ("mean", COLOR_MEAN), 
                    ("1-sqrt", COLOR_1_SQRT),
                    ("cosine", COLOR_COSINE),
                ]:
                row = wa_d[
                    (wa_d["merge_n_ckpts"] == L) &
                    (wa_d["merge_weighting"] == weighting)
                ]

                if not row.empty:
                    labels.append(f"L={L}\n({FORMAT_SPAN(span_by_L[L])})\n{weighting}")
                    scores.append(row["score"].iloc[0])
                    colors.append(color)

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.bar(labels, scores, color=colors)
        ax.axhline(no_decay_score, color=COLOR_NO_DECAY, alpha=0.5, linestyle="--", linewidth=1.5)
        ax.axhline(decay_score, color=COLOR_DECAY, alpha=0.5, linestyle="--", linewidth=1.5)

        if ylabel:
            ax.set_ylabel(ylabel)

        ax.set_title(fr"Performance at \textbf{{D={d}B}} (N={model_size}, lr={lr}, bsz={bsz})")
        
        # ax.set_ylim(0, 1)
        # ax.tick_params(axis="x", rotation=30)

        fig.tight_layout()

        if save_dir:
            save_path = Path(save_dir) / f"D_{d}B.png"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=400, bbox_inches="tight")

        if show:
            plt.show()


def add_closest_iter(df, checkpoint_run_name, bsz):
    # TODO: add docstrings
    
    v = variants_df.loc[
        variants_df["run"] == checkpoint_run_name,
        ["target", "closest_iter"],
    ]
    v.rename(columns={'target': 'tokens_B'}, inplace=True)
    v['tokens_B'] = (v['tokens_B'] / 1e9).astype(int)
    v.drop_duplicates(inplace=True)

    df = df.merge(
        v,
        left_on="merge_tokens_B",
        right_on="tokens_B",
        how="left",
        validate="many_to_one",
    )

    if df["closest_iter"].isna().any():
        missing = df.loc[df["closest_iter"].isna(), "merge"].unique()
        raise ValueError(f"No matching variant found for merges: {missing}")

    df["actual_tokens"] = df["closest_iter"] * bsz * SEQ_LEN
    return df


def lineplot(
    wa_df, no_decay_df, decay_df, 
    model_size,
    lr,
    bsz,
    checkpoint_run_name,
    *,
    ylabel=None,
    title=None,
    xlims=None,
    save_dir=None,
    show=True,
    display_ckpts=False,
    maximize=True,
):

    verify_cols(wa_df, decay_df)
    check_for_duplicates(wa_df, decay_df)

    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    
    # --- Preprocess ---

    wa_df = add_closest_iter(wa_df, checkpoint_run_name, bsz)
    no_decay_df = add_closest_iter(no_decay_df, checkpoint_run_name, bsz)

    decay_df = decay_df.sort_values("tokens_B")
    no_decay_df = no_decay_df.sort_values("actual_tokens")

    # --- Plot ---

    # Decay baseline
    ax.plot(
        decay_df['tokens_B'] * 1e9, 
        decay_df['score'], 
        color=COLOR_DECAY, 
        marker="*", 
        label="Decay", 
        linewidth=2
    )

    # No-decay baseline
    ax.plot(
        no_decay_df["actual_tokens"],
        no_decay_df["score"],
        color=COLOR_NO_DECAY,
        marker="*",
        label="No decay",
        linewidth=2,
    )

    # Merging schemes, without L=1 (no-decay)
    L_values = sorted(wa_df["merge_n_ckpts"].unique())
    colors = get_merge_palette(L_values)
    linestyles = {
        "mean": LS_MEAN, 
        "1-sqrt": LS_1_SQRT,
        "cosine": LS_COSINE,
    }

    for L in L_values:
        for weighting, linestyle in linestyles.items():
            scheme = wa_df[
                (wa_df["merge_n_ckpts"] == L) &
                (wa_df["merge_weighting"] == weighting)
            ].sort_values("actual_tokens")

            if scheme.empty:
                continue

            ax.plot(
                scheme["actual_tokens"],
                scheme["score"],
                color=colors[L],
                linestyle=linestyle,
                marker="o",
                label=f"L={L}, {weighting}",
            )
    
    # 60% recovery of decay performance relative to no-decay
    decay_by_D = decay_df.set_index("tokens_B")["score"]
    no_decay_by_D = no_decay_df.set_index("merge_tokens_B")["score"]
    recovery = no_decay_by_D + 0.60 * (decay_by_D - no_decay_by_D)

    ax.plot(
        [d * 1e9 for d in Ds_B],
        recovery.reindex(Ds_B),
        color="black",
        linestyle="--",
        marker="*",
        linewidth=1.5,
        label="70% recovery",
    )

    # Checkpoint markers
    if display_ckpts:
        iters = checkpoints_df.loc[checkpoints_df["run_name"] == checkpoint_run_name, "iters"].iloc[0]
        iters = [int(x.strip()) for x in iters.split(",")]
        
        checkpoint_tokens = [i * bsz * SEQ_LEN for i in iters]
        ckpt_color = "#FF4A4A"

        for token in checkpoint_tokens:
            ax.axvline(
                token,
                color=ckpt_color,
                alpha=0.2,
                linewidth=0.8,
                linestyle="--",
                zorder=0,
            )

    ax.set_xscale('log')
    # ax.set_xlim(3e9, 220e9)
    # ax.set_xticks(D_ticks)
    # ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: FORMAT_D(x)))
    
    xlims = xlims if xlims is not None else [3e9, 220e9]
    ax.set_xlim(xlims)
    D_ticks_filtered = [d for d in D_ticks if xlims[0] <= d <= xlims[1]]
    ax.set_xticks(D_ticks_filtered)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: FORMAT_D(x)))
    
    # ax.set_ylim(None, 2.8)

    ax.set_xlabel("Tokens")
    if ylabel:
        ax.set_ylabel(ylabel)

    if title:
        ax.set_title(title)
    else:
        ax.set_title(f"N={model_size}, lr={lr}, bsz={bsz}")
    
    legend_handles = [
        Line2D([], [], color="none", label=r"\textbf{Baselines}"),
        Line2D([], [], color=COLOR_DECAY, marker="*", label="  Decay"),
        Line2D([], [], color=COLOR_NO_DECAY, marker="*", label="  No-decay"),
        Line2D([], [], color="black", linestyle="--", marker="*", linewidth=1.5, label=r"  60\% gain recovery"),
    ]
    legend_handles += [
        Line2D([], [], color="none", label=""),
        Line2D([], [], color="none", label=r"\textbf{Merges}")
    ]
    legend_handles += [
        Patch(facecolor=colors[L], label=f"    L={L} ({FORMAT_SPAN(span_by_L[L])})")
        for L in L_values
    ]
    legend_handles += [
        Line2D([], [], color="black", linestyle=LS_MEAN,   label="    Mean"),
        Line2D([], [], color="black", linestyle=LS_1_SQRT, label="    1-sqrt"),
        Line2D([], [], color="black", linestyle=LS_COSINE, label="    Cosine"),
    ]
    if display_ckpts:
        legend_handles += [
            Line2D([], [], color="none", label=""),
            Line2D([], [], color=ckpt_color, linestyle="--", linewidth=1, label="Checkpoints"),
        ]

    ax.legend(handles=legend_handles, loc="upper left", frameon=True)

    ax.grid(alpha=0.2)
    # fig.tight_layout()

    if save_dir:
        save_path = Path(save_dir) / "lineplot.png"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=400, bbox_inches="tight")

    if show:
        plt.show()
