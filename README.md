# DeepTICy
Code accompanying DeepTICy including methods to train and predict
from Imaris IMS files of full bone.

## Prediction
predict_from_ims/predict_all_channels.sh runs prediction from a single bone
.ims file with the channels DAPI, Laminin, ColOpn in that order (channels 0, 1, 2).

## Training
training_scripts/ contains the training python scripts used to run each channel. For
each channel we pre-sampled the 256x256x64 voxel channels across all images (except
the held out test sample). These pre-sampled images were saved on disk in a compressed
format to increase speed. Since data was on NAS, it was faster to move and decompress
images than to load in all images or sample on the fly during training.

./other_scripts/ contains scripts for sampling (generate_data_sampling.py)

