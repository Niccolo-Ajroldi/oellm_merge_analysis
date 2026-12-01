#!/bin/bash

# Download csv from LUMI.
# Before running:
#   `eval "$(ssh-agent -s)"` or `ssh-agent -c` if you are running fish
#   ssh-add ~/.ssh/id_ed25519_lumi

# Decay
SRC=/scratch/project_465002530/users/haider/ML_Evals/campaigns/dclm_core_22_dense_eng/results.csv
BASE_DST=/Users/nico/code/notebooks/oellm/wa/data

DEST=$BASE_DST/dclm_decays.csv

rsync niccolo@lumi:$SRC $DEST

# WA
SRC=/scratch/project_465002530/oellm-cli-shared-evals/niccolo/campaigns/dclm_core_22_wa_merges/results.csv
BASE_DST=/Users/nico/code/notebooks/oellm/wa/data

DEST=$BASE_DST/dclm_wa.csv

rsync niccolo@lumi:$SRC $DEST

