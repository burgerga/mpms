#!/bin/bash
file=out/timing.log
rm -f $file
for i in 1024 10240 102400 1024000
do
	echo "running $i" | tee -a $file
	for j in {1..3}
	do
		echo $j
		./particles 0 0.9 $i | grep 'acctime' >> $file
	done
done
