#!/bin/bash

# Script to run a prediction from a IMS image that has
# DAPI, laminin, and colopn as channel 0, 1, 2 respectively
# Either add this folder to PYTHONPATH or run 1 directory up


# Arguments:
# $1: IMS file name (without extension)
# $2: Results directory (optional, default is current directory)
# $3: Weights directory
# $4: IMS file directory (make same as HDF5 file directory)

# Which GPU to use
gpu="0"

## 1.) Convert from IMS to HDF5 (if not done already)
# Directory to place HDF5 file from IMS
ims_file="$4/$1.ims"
hdf5_file="$4/$1.hdf5"
echo $hdf5_file
if [ ! -f $hdf5_file ]; then
	echo "Making new HDF5 File"
	python make_new_hdf5.py $1 $4
fi


# Weight file locations
mk_weights="$3/mk_weights.h5"
bodipy_weights="$3/bodipy_weights.h5"
cd105_weights="$3/cd105_weights.h5"
sca1_weights="$3/sca1_weights.h5"
enmc_weights="$3/enmc_weights.h5"

# Result locations
result_dir="$2/$1"
mkdir -p $result_dir
mk_output="$result_dir/mk_pred.ims"
bodipy_output="$result_dir/bodipy_pred.ims"
cd105_output="$result_dir/cd105_pred.ims"
sca1_output="$result_dir/sca1_pred.ims"
enmc_output="$result_dir/enmc_pred.ims"


# Predict each single channel
python -m deepticy.predict_from_ims.predict_single_channel $mk_weights $hdf5_file $mk_output $gpu
python -m deepticy.predict_from_ims.predict_single_channel $bodipy_weights $hdf5_file $bodipy_output $gpu
python -m deepticy.predict_from_ims.predict_single_channel $cd105_weights $hdf5_file $cd105_output $gpu
python -m deepticy.predict_from_ims.predict_single_channel $sca1_weights $hdf5_file $sca1_output $gpu
python -m deepticy.predict_from_ims.predict_single_channel $enmc_weights $hdf5_file $enmc_output $gpu

# Create a Z-projection to visualize result quickly
python -m deepticy.predict_from_ims.make_2d $mk_output
python -m deepticy.predict_from_ims.make_2d $bodipy_output
python -m deepticy.predict_from_ims.make_2d $cd105_output
python -m deepticy.predict_from_ims.make_2d $sca1_output
python -m deepticy.predict_from_ims.make_2d $enmc_output

# Adjust the IMS file metadata dimensions manually to match the original IMS metadata
python -m deepticy.predict_from_ims.adjust_dims $ims_file $result_dir


