"""
Method to sample data for a specific model from images. This creates a folder
where we place pre-sampled images for training so that training does not require
loading the entire dataset into memory. This is useful for large datasets.
This code is used to generate data for a UNet model.

The parameters dict has some parameters to set
SAVE_DATA_DIR: scratch directory to save the sampled images to
RESULT_DIR: directory to save the results to
"""
import os
import numpy as np
import blosc
from datetime import datetime
from random import randint


from data_utils.utils import *
from data_utils.data_dicts import *
from data_utils.data_preprocess import importImages, sample_read_compress

#############################################


# Parameters
parameters = {"MODEL" : "UNet_CustomRegression",
              "IMAGE_SET" : 'MK',
              "TARGET_NAMES" : 'mk',
              "INPUT_CHANNEL_NAMES" : ('dapi', 'colopn'),
              #######################################################
              # Hyperparameters
              "MIN_IMG_CUTOFF" : 0, # on 0-255 values below this get 0
              "MASK_THRESHOLD" : 0, # When making output binary this is threshold
              "LOSS_FUNCTION" : 'tanimoto_loss', # 'tanimoto_loss', #'mse'
              "LOSS_ARGS" : (2.0,0.00),
              "STEPS_PER_EPOCH" : 15000,
              "EPOCHS" : 50,
              "BATCH_SIZE" : 2,
              "AUGMENT_DATA" : True,
              "STANDARDIZE_DATA" : True,
              "INPUT_TRANSFORMATION" : None,
              "IMG_DIMS" : (1,256,256),
              # UNet Specific Arguments
              "MODEL_ARGS" : {"INITIAL_LAYERS" : 32,
                              "DEPTH" : 4,
                              "PADDING" : True,
                              "POOL_SIZES" : ([1,2,2],[1,2,2],[2,2,2],[2,2,2],[2,2,2])
                             },
              "GPUS" : 1,
              "DATA_DIR" : None, #"./scratch_bodipy", # location to get presampled data from
              "SAVE_DATA_DIR" : "scratch_data/scratch_mk2d", #Put directory to save the generated data
              "STREAM_DATA" : True, # Make true to load batches on the fly instead of all at once in memory (if don't have a lot of memory)
              "RESULT_DIR" : "results3D/",
              "SAVE_WEIGHTS" : True,
              "SCENARIO_ID" : 'mk_2d'}

#####
#############################################
#############################################
# Setting up parameters
parameters["INPUT_DIM"] = parameters['IMG_DIMS']

input_dim = tuple(parameters["INPUT_DIM"])
input_names = parameters['INPUT_CHANNEL_NAMES']
target_names = parameters['TARGET_NAMES']

if type(input_names) is tuple or type(input_names) is list:
    num_inputs = len(input_names)
else:
    num_inputs = 1

if type(target_names) is tuple or type(target_names) is list:
    parameters['MODEL_ARGS']['NCLASSES'] = len(target_names)
else:
    parameters['MODEL_ARGS']['NCLASSES'] = 1


# Based on Target Names assign folders and images
img_dict = image_dict_ref[parameters['IMAGE_SET']]
img_dir = img_dict['fn']
training_images = img_dict['training_images']

parameters['IMG_DIR'] = img_dir


batch_size = parameters['BATCH_SIZE']


save_file_dir = parameters['SAVE_DATA_DIR']
stream = parameters['STREAM_DATA']



### Saving
# File Name and Result Name
if type(target_names) is tuple or type(target_names) is list:
    result_name = '_'.join(target_names) + datetime.now().strftime('_%Y%m%d_%H%M%S')
else:
    result_name = target_names + datetime.now().strftime('_%Y%m%d_%H%M%S')

path = parameters['RESULT_DIR'] + result_name

parameters['RESULT_NAME'] = result_name
parameters['PATH'] = path

target_dim = input_dim
parameters["TARGET_DIM"] = target_dim

###########################################
###########################################

# Import data and create generator
img_list = importImages(img_dir, parameters['INPUT_CHANNEL_NAMES'],
                        parameters['TARGET_NAMES'],training_images)


try:
    augment = parameters['AUGMENT_DATA']
except NameError:
    augment = False

ninputs = len(img_list[0]['input_map'])
ntargets = len(img_list[0]['target_map'])
steps_per_epoch = parameters['STEPS_PER_EPOCH']
tot_samples = batch_size * steps_per_epoch


# Preallocated arrays to pull data in - faster for decompression
input_np = np.zeros((input_dim[0], input_dim[1], input_dim[2], ninputs), dtype = 'uint8')
target_np = np.zeros((target_dim[0], target_dim[1], target_dim[2], ntargets), dtype = 'uint8')


sample_list = [None] * tot_samples
img_dict = {}

# If generating data (options 1,2)
print("Generating Samples From Data")
if not os.path.exists(save_file_dir+'/input'):
    os.makedirs(save_file_dir+'/input')
if not os.path.exists(save_file_dir+'/target'):
    os.makedirs(save_file_dir+'/target')
img_fn = open(save_file_dir+'/img_list.txt', 'w')

for i in range(tot_samples):
    compr_sample = sample_read_compress(img_list, (input_dim, target_dim), augment=augment)

    sample_list[i] = compr_sample

    img_fn.write(str(i) + ', ' + str(compr_sample['img_num']) + '\n')
    img_fn.flush()
    f_in = open(save_file_dir+'/input/'+str(i)+'.in', 'wb')
    f_in.write(compr_sample['in'])
    f_in.close()
    f_out = open(save_file_dir+'/target/'+str(i)+'.out', 'wb')
    f_out.write(compr_sample['out'])
    f_out.close()

    if np.mod(i+1, 10) == 0:
        print(str(i+1) + ' of ' + str(tot_samples) + " images sampled", flush = True)

img_fn.close()
