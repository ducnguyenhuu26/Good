P=../../.venv/Scripts/python.exe
lane() { for j in "$@"; do set -- $j; TOC_EXTRA=$1 TOC_TRAJ=$2 $P train.py $3 $4 20 wide 2 > $5/$3.$4.log 2>&1; done; }
N=../../results/toc_nonaffine; T=../../results/toc_traj
lane "1 0 affine 0 $N" "1 0 affine 1 $N" "0 1 affine 0 $T" &
lane "1 0 nonlin 0 $N" "1 0 nonlin 1 $N" "0 1 nonlin 0 $T" &
lane "1 0 mono 0 $N" "0 1 mono 0 $T" &
wait
