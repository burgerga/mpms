#!/bin/bash
for i in 0.17760 0.32900 0.48900 0.70000 1.07100 1.75000 3.02800 5.28500 9.12000

do
	echo "running $i"
	time ./particles 0 `expr "0.1*$i" | bc` 1024 > out/out_${i//\./_}.log
done
