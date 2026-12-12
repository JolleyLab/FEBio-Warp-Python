#!/bin/bash
# Survey the SCI cluster before building FEBio + FEBioCUDA.
# Run on the login node:  bash survey.sh > survey_login.txt 2>&1
# Then on an H200 node:   sbatch survey.sh   (output: survey_<jobid>.txt)
#SBATCH --job-name=febio-survey
#SBATCH --account=common
#SBATCH --partition=general-gpu
#SBATCH --constraint=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=survey_%j.txt

section() { echo; echo "===== $* ====="; }

section host;      hostname; date; uname -a; cat /etc/os-release 2>/dev/null | head -3; ldd --version 2>&1 | head -1
section cpu;       lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket|NUMA node\(s\)'; free -g | head -2
section gpu;       nvidia-smi 2>&1 | head -20
section slurm;     sacctmgr -n show association where user=$USER format=Account,Partition,QOS 2>&1
                   sinfo -p general-gpu -N -o '%12N %8t %.4c %.8m %30f %G' 2>&1
section modules;   (module avail 2>&1 || echo "no module command") | grep -iE 'cuda|cudss|gcc|intel|mkl|oneapi|cmake|python|apptainer|singularity' | head -60
section tools;     for t in gcc g++ cmake nvcc python3 apptainer singularity git; do printf '%-12s ' $t; (command -v $t && $t --version 2>&1 | head -1) || echo missing; done
section cuda_dirs; ls -d /usr/local/cuda* /opt/nvidia* /opt/intel* 2>/dev/null
section storage;   df -h $HOME /scratch* 2>/dev/null; echo "HOME=$HOME"
