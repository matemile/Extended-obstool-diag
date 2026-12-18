#!/bin/bash
#SBATCH --job-name=obsdiag_satem
#SBATCH --qos=nf
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=obsdiag_satem.%j.out

module load python3/3.11.10-01
source /hpcperm/sbz/venv/obstool/.obsdiag-env/bin/activate
cd /hpcperm/sbz/venv/obstool
#python obsdiag_satem_unc.py --start 20261024 --end 20261124 \
#    --no-remove-cycle-mean --block-len 6 \
#    --outdir /ec/res4/scratch/sbz/thinning_sigmao/satem3 --nproc ${SLURM_CPUS_PER_TASK}
python obsdiag_satem_unc.py --start 20261015 --end 20261124 \
    --nboot 500 --block-len 6 --bin-width 50 \
    --outdir /ec/res4/scratch/sbz/thinning_sigmao/satem5 --nproc ${SLURM_CPUS_PER_TASK}
