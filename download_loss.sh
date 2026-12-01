
#!/bin/bash

# Download csv from LUMI.
# Before running:
#   `eval "$(ssh-agent -s)"` or `ssh-agent -c` if you are using fish
#   ssh-add ~/.ssh/id_ed25519_lumi

# WA
SRC=/scratch/project_462001516/users/niccolo/wa/results/eval_summary.csv
DST=/Users/nico/code/notebooks/oellm/wa/data/loss_wa.csv

rsync niccolo@lumi:$SRC $DST
