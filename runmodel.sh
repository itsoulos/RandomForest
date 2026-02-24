## SCRIPT TO EXECUTE THE RandomForest

## DATAPATH: the location of datasets
DATAPATH=~/Desktop/ERGASIES/FeatureConstruction2/datasets/tenfolding/

## PROGRAM: The name of the executable
PROGRAM=./RandomForest

## DATAFILE: the name of the used dataset
DATAFILE=$1

SEED=1
if [ -z $2 ] 
then
	SEED="1"
else
	SEED=$2
fi

## train_file:   The path to the train file
## test_file:    The path to the test file.
## tree_ntrees:  Number of decision trees (default 100)
## tree_maxdepth: Maximum depth for trees (default 12)
## tree_minsamples: Minimum samples for each tree (default 5)
DATAPARAMS="--tree_ntrees=100 --tree_maxdepth=12 --tree_minsamples=5 --train_file=$DATAPATH/$DATAFILE.train --test_file=$DATAPATH/$DATAFILE.test"
## Execute the program
$PROGRAM $DATAPARAMS
