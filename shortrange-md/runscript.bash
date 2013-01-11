#!/bin/bash
for i in {1..10}
do
	echo "running $i"
	./particles 0 `expr "0.1*$i" | bc` 1024 > out${i}.log
done
