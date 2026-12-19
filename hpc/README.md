# hpc/

The SLURM scripts used for every GPU run of the thesis, on the HPC@PoliTO cluster (partition
with NVIDIA A40 48 GB). They are here so that what ran is on record, and as a starting point:
on another cluster the partition, the account and the scratch paths need adapting.

- `tesi.def` is the Apptainer definition of the container every job runs in; it installs
  `requirements-lock.txt`.
- `env.sh` sets the environment shared by the jobs; `setup.sh` prepares a fresh account.
- `*.sbatch` are single jobs (TAPT, fine-tuning, self-training, final evaluation, XAI);
  `catena_*.sh` submit chains of jobs with their dependencies.

Comments are in Italian, like the rest of the code.
