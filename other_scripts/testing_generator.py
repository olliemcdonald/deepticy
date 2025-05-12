"""
For testing purposes of the generator class
"""
import os
import numpy as np
os.environ["CUDA_VISIBLE_DEVICES"]="0"

parameters = {"MODEL" : "UNet_CustomRegression",
              "IMAGE_SET" : 'MK',
              "TARGET_NAMES" : 'mk_depth', #('cd105', 'sca1'),
              "INPUT_CHANNEL_NAMES" : ('dapi', 'colopn'),
              #######################################################
              # Hyperparameters
              "MIN_IMG_CUTOFF" : 0, # on 0-255 values below this get 0
              "MASK_THRESHOLD" : 0, # When making output binary this is threshold
              "LOSS_FUNCTION" : 'tanimoto_loss', #'mse'
              "LOSS_ARGS" : (2.0,0.00),
              "DATA_DIR" : None, # location to get presampled data from
              "STEPS_PER_EPOCH" : 20000,
              "EPOCHS" : 3,
              "BATCH_SIZE" : 2,
              "AUGMENT_DATA" : True,
              "STANDARDIZE_DATA" : True,
              "INPUT_TRANSFORMATION" : None,
              "IMG_DIMS" : (64,64,64),
              # UNet Specific Arguments
              "MODEL_ARGS" : {"INITIAL_LAYERS" : 32,
                              "DEPTH" : 4,
                              "PADDING" : True,
                              "POOL_SIZES" : ([1,1,1],[2,2,2],[2,2,2],[2,2,2])
                             },
              "GPUS" : 1,
              "RESULT_DIR" : "./results3D/",
              "SAVE_WEIGHTS" : True,
              "SAVE_DATA_DIR" : "./scratch_mk_64/", #Put directory to save the generated data
              "STREAM_DATA" : True, # Make true to load batches on the fly instead of all at once in memory (if don't have a lot of memory)
              "SCENARIO_ID" : 'mk_depth_final'}

from datetime import datetime
import os

#from tensorflow.keras.utils import multi_gpu_model

from data_utils.data_preprocess import *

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
# If parallel gpu then double batch size
if parameters['GPUS'] > 1:
    batch_size = batch_size * parameters['GPUS']

load_data_dir = parameters['DATA_DIR']
if load_data_dir is not None:
    assert('img_list.txt' in os.listdir(load_data_dir))
    assert('input' in os.listdir(load_data_dir))
    assert('target' in os.listdir(load_data_dir))
    samples_in = os.listdir(load_data_dir + '/input')
    n_samples_in = len(samples_in)
    samples_out = os.listdir(load_data_dir + '/target')
    n_samples_out = len(samples_out)
    with open(load_data_dir + '/img_list.txt', 'r') as fn:
        sample_list = [samp[0] for samp in fn.readlines()]
        num_samples = len(sample_list)
    for i in sample_list:
        assert(i + '.in' in samples_in)
        assert(i + '.out' in samples_out)
    parameters['STEPS_PER_EPOCH'] = num_samples // batch_size

save_data_dir = parameters['SAVE_DATA_DIR']
stream = parameters['STREAM_DATA']


# Run once to get target dimensions
target_dim = input_dim
parameters["TARGET_DIM"] = target_dim

# Import data and create generator
img_list = importImages(img_dir, parameters['INPUT_CHANNEL_NAMES'],
                        parameters['TARGET_NAMES'],training_images)

img_gen = ImageGeneratorSampler(img_list, input_dim, target_dim,
                               batch_size = batch_size,
                               parameters = parameters,
                               randomize=True,
                               load_file_dir = load_data_dir,
                               save_file_dir = save_data_dir,
                               stream = stream)
