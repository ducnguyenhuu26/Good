P=../../.venv/Scripts/python.exe; R=../../results/toc
lane() { for j in "$@"; do set -- $j; $P train.py $1 $2 $3 $4 $5 > $R/$1.$4.$2.log 2>&1; done; }
lane "affine 1 20 wide 2" "affine 2 20 wide 2" "affine 0 20 narrow 2" &
lane "nonlin 1 20 wide 2" "nonlin 2 20 wide 2" "nonlin 0 20 narrow 2" &
lane "mono 1 20 wide 2" "mono 2 20 wide 2" "monochain 0 20 wide 2" &
wait
