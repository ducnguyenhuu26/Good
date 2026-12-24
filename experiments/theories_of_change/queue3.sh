P=../../.venv/Scripts/python.exe; R=../../results; export TOC_STEPS=4000
run() { mkdir -p $R/toc$1; TOC_WORLDS=$2 TOC_H=$3 $P train.py $4 0 0 wide 2 > $R/toc$1/$4.0.log 2>&1; }
run _w300 300 128 affine & run _w300 300 128 nonlin & run _w300 300 128 mono & wait
run _w1200 1200 128 affine & run _w1200 1200 128 nonlin & run _h256 0 256 affine & wait
