#!/usr/bin/env bash
# 激活本作业的 conda 环境：source env.sh
source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate project3
echo "conda env: $CONDA_DEFAULT_ENV ($(python --version 2>&1))"
