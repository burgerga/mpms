#!/bin/bash
for i in 1024000
do
	echo "running $i" | tee -a out/timing.log
	for j in {1..3}
	do
		echo $j
		(time ./particles 0 10 $i) 1> /dev/null 2>> out/timing.log
	done
done
