
#!/bin/bash

# Download csv from LUMI.
# Before running:
#   `eval "$(ssh-agent -s)"` or `ssh-agent -c` if you are using fish
#   ssh-add ~/.ssh/id_ed25519_lumi

# WA variant infos
SRC=/scratch/project_462001516/users/niccolo/wa/merges/HF/variants.csv
DST=/Users/nico/code/notebooks/oellm/wa/data/variants.csv

rsync niccolo@lumi:$SRC $DST

# Full trajectory checkpointing infos
SRC=/scratch/project_462001516/users/niccolo/wa/full_traj/Megatron/full_traj_iters.csv
DST=/Users/nico/code/notebooks/oellm/wa/data/full_traj_iters.csv

rsync niccolo@lumi:$SRC $DST
