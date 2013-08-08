#!/bin/bash
for i in {1..9}
do
	echo "running $i" 
	./particles_comp 0 0 1024 
	mv eqnst.txt eqnst${i}.txt
done
