#!/bin/bash
fname=eqnst.txt
rm $fname
echo `date`
for i in {1..10}
do
	./particles 0 `expr "0.1*$i" | bc`
done
echo `date`
