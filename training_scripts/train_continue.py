# Continuation of training from a previously trained model with checkpoints
import os
os.environ["CUDA_VISIBLE_DEVICES"]="1"
import numpy as np
from src.train_unet import train_unet_preloaded
from src.predict import predict_and_plot
#############################################
def merge(img, img_map):
    #return np.stack([img[:,:,img_map['dapi']], np.amax(img[:,:,[img_map['colopn'],img_map['laminin']]],2)], axis = -1)
    return np.expand_dims(np.amax(img[:,:,[img_map['colopn'],img_map['laminin']]],2), axis = -1)

# Parameters
parameters = {"MODEL" : "UNet_CustomRegression",
              "IMAGE_SET" : 'Vasc',
              "TARGET_NAMES" : 'cd105',
              "INPUT_CHANNEL_NAMES" : ('dapi', 'laminin'),
              #######################################################
              # Hyperparameters
              "MIN_IMG_CUTOFF" : 0, # on 0-255 values below this get 0
              "MASK_THRESHOLD" : 0, # When making output binary this is threshold
              "LOSS_FUNCTION" : 'tanimoto_loss', # 'tanimoto_loss', #'mse'
              "LOSS_ARGS" : (2.0,0.00),
              "STEPS_PER_EPOCH" : 15000,
              "EPOCHS" : 9,
              "BATCH_SIZE" : 2,
              "AUGMENT_DATA" : True,
              "STANDARDIZE_DATA" : True,
              "INPUT_TRANSFORMATION" : None,
              "IMG_DIMS" : (64,256,256),
              # UNet Specific Arguments
              "MODEL_ARGS" : {"INITIAL_LAYERS" : 32,
                              "DEPTH" : 4,
                              "PADDING" : True,
                              "POOL_SIZES" : ([1,2,2],[1,2,2],[2,2,2],[2,2,2],[2,2,2])
                             },
              "GPUS" : 1,
              "DATA_DIR" : "./scratch_cd105", #None, # location to get presampled data from
              "SAVE_DATA_DIR" : None, #"./scratch_cs/", #Put directory to save the generated data
              "STREAM_DATA" : True, # Make true to load batches on the fly instead of all at once in memory (if don't have a lot of memory)
              "RESULT_DIR" : "./results3D/",
              "SAVE_WEIGHTS" : 'all',
              "SCENARIO_ID" : 'cd105_continue'}

#####
model, parameters = train_unet_preloaded(parameters, model_weights_fn ="./results3D/cd105_20211108_102527/weights/weights.41.hdf5", verbose=2)

predict_and_plot(model, parameters, sliding_window_size=parameters['TARGET_DIM'], verbose=1000, downsample=0)
