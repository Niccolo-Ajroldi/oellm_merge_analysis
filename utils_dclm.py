"""
Utilities to preprocewss DCLM-CORE-22 scores.
"""

import pandas as pd

# DCLM's "core 22 tasks" (v2) metric, 
# as computed in: https://github.com/mlfoundations/dclm/blob/main/eval/aggregated_metrics.py 
# (the `low_variance_datasets` list in `additional_aggregation.json`, 
# combined with the random baselines in `eval_meta_data.csv`).

# Each task's raw score is divided by `raw_scale` to bring it onto a [0, 1]
# scale, then "centered" against the accuracy of random guessing:
#   centered = (score - 0.01 * random_baseline) / (1 - 0.01 * random_baseline)
# Averaging the centered scores over these 22 tasks gives Core_v2.
CORE22_V2_TASKS = pd.DataFrame(
    [
        # task,                                                n_shot, random_baseline, raw_scale
        ("hellaswag",                                            0,  25.0,   1),
        ("hellaswag",                                           10,  25.0,   1),
        ("jeopardy",                                            10,   0.0,   1),
        ("bigbench_qa_wikidata_generate_until",                 10,   0.0,   1),
        ("arc_easy",                                            10,  25.0,   1),
        ("arc_challenge",                                       10,  25.0,   1),
        ("copa",                                                 0,  50.0,   1),
        ("commonsense_qa",                                      10,  40.3,   1),
        ("piqa",                                                10,  50.0,   1),
        ("openbookqa",                                           0,  25.0,   1),
        ("lambada_openai",                                       0,   0.0,   1),
        ("wsc273",                                                0,  50.0,   1),  
        ("winogrande",                                            0,  50.0,   1),
        ("bigbench_dyck_languages_generate_until",              10,   0.0,   1),
        ("agieval_lsat_ar",                                       3,  25.0,   1),  
        ("bigbench_cs_algorithms_generate_until",                10,   0.0,   1),
        ("bigbench_operators_generate_until",                    10,   0.0,   1),
        ("bigbench_repeat_copy_logic_generate_until",            10,   0.0,   1),
        ("squadv2",                                              10,   0.0, 100),  
        ("coqa",                                                  0,   0.0,   1),
        ("boolq",                                                10,  62.0,   1),
        ("bigbench_language_identification_multiple_choice",    10,  25.0,   1),
    ],
    columns=["task", "n_shot", "random_baseline", "raw_scale"],
)


def clean_scores(df, job_col):
    """Restrict to DCLM's "core 22" tasks and center each score against its
    task's random-guessing baseline (DCLM's Core_v2 metric).
    """

    expected_tasks = set(zip(CORE22_V2_TASKS["task"], CORE22_V2_TASKS["n_shot"]))

    for job, group in df.groupby(job_col):
        observed = set(zip(group["task"], group["n_shot"]))

        missing = expected_tasks - observed
        unexpected = observed - expected_tasks

        assert not unexpected, f"Job {job!r} contains unexpected tasks: {sorted(unexpected)}"

        duplicates = group.groupby(["task", "n_shot"]).size()
        duplicates = duplicates[duplicates > 1]
        assert duplicates.empty, f"Job {job!r} has duplicate task evaluations:\n{duplicates}"

        if missing:
            print(
                f"Keeping job {job!r} despite missing {len(missing)}/{len(expected_tasks)} "
                f"Core22 tasks (score averaged over the rest): {sorted(missing)}"
            )

    df = df.copy()

    df = df.merge(CORE22_V2_TASKS, on=["task", "n_shot"], how="inner")

    # Compute score
    
    # Rescale raw scores onto [0, 1] (only squadv2's f1 needs this: it's the
    # only core-22 task reported here on a 0-100 scale instead of 0-1).
    df["score"] = df["score"] / df["raw_scale"]

    # Sanity check: all raw scores should now lie in [0, 1].
    assert df["score"].between(0, 1).all(), df.loc[~df["score"].between(0, 1), ["task", "metric", "score"]]

    # Center scores against random-guessing performance, then clip to [0, 1]:
    # a sub-random task (raw acc below its random baseline) contributes 0
    # rather than a negative value, and a task at/above the ceiling contributes
    # 1, so the task-averaged score is a proper Core_v2 in [0, 1] and
    # 1 - score is a valid error. (DCLM's own Core_v2 definition does not clip;
    # we do, to keep this score consistent with the error-domain metric below.)
    baseline = df["random_baseline"] / 100
    df["score"] = ((df["score"] - baseline) / (1 - baseline)).clip(0.0, 1.0)

    return df.drop(columns=["random_baseline", "raw_scale"])


def avg_score(df, groupby_col):
    """Average across downstream tasks, for each `job_name`"""
    return (
        df.groupby(groupby_col, as_index=False)['score']
            .mean()
            .rename(columns={'score': 'avg_score'})
        )
