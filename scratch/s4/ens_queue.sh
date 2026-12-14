#!/bin/zsh
# round 4 (tag ens): run the remaining model jobs one after another (one heavy process at a time)
cd "<项目目录>"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 POLARS_MAX_THREADS=2
wait_load() { while [ $(sysctl -n vm.loadavg | awk '{print int($2)}') -gt 12 ]; do sleep 10; done; }
job() { wait_load; echo "$(date +%H:%M:%S) start $*"; uv run python "$@"; echo "$(date +%H:%M:%S) end $* (exit $?)"; }
job r4_ens_lr.py 20,30 m_s1 splinelin > scratch/s4/ens_log_spll.txt 2>&1
job r4_ens_lgb.py base r60 > scratch/s4/ens_log_lgb_base_r60.txt 2>&1
job r4_ens_cat.py 2 > scratch/s4/ens_log_cat.txt 2>&1
job r4_ens_lgb.py base all m_s1 2 > scratch/s4/ens_log_lgb_base_all_e2.txt 2>&1
job r4_ens_lgb.py big r60 m_s1 2 > scratch/s4/ens_log_lgb_big_r60_e2.txt 2>&1
echo QUEUE DONE
