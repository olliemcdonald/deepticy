#Current example to try training a model along with prediction
import os
import numpy as np
from src.train_unet import train_unet
from src.predict import predict_and_plot
# os.environ["CUDA_VISIBLE_DEVICES"]="0"

#############################################
def merge(img, img_map):
    #return np.stack([img[:,:,img_map['dapi']], np.amax(img[:,:,[img_map['colopn'],img_map['laminin']]],2)], axis = -1)
    return np.expand_dims(np.amax(img[:,:,[img_map['colopn'],img_map['laminin']]],2), axis = -1)

# Parameters
parameters = {"MODEL" : "UNet_CustomRegression",
              "IMAGE_SET" : 'Vasc',
              "TARGET_NAMES" : ('cd105', 'sca1'),
              "INPUT_CHANNEL_NAMES" : ('dapi', 'laminin'),
              #######################################################
              # Hyperparameters
              "MIN_IMG_CUTOFF" : 0, # on 0-255 values below this get 0
              "MASK_THRESHOLD" : 0, # When making output binary this is threshold
              "LOSS_FUNCTION" : 'tanimoto_loss', #'mse'
              "LOSS_ARGS" : (2.0,0.00),
              "STEPS_PER_EPOCH" : 10000,
              "EPOCHS" : 50,
              "BATCH_SIZE" : 2,
              "AUGMENT_DATA" : True,
              "STANDARDIZE_DATA" : False,
              "INPUT_TRANSFORMATION" : None,
              "IMG_DIMS" : (1,256,256),
              # UNet Specific Arguments
              "MODEL_ARGS" : {"INITIAL_LAYERS" : 32,
                              "DEPTH" : 4,
                              "PADDING" : True,
                              "POOL_SIZES" : ([1,2,2],[1,2,2],[1,2,2],[1,2,2],[1,2,2])
                             },
              "GPUS" : 1,
              "DATA_DIR" : "./data/3D/",
              "RESULT_DIR" : "./results3D/",
              "SAVE_WEIGHTS" : True,
              "SCENARIO_ID" : 'cd105sca1_2d_final'}

#####
model, parameters = train_unet(parameters, verbose=2)

predict_and_plot(model, parameters, sliding_window_size=parameters['TARGET_DIM'], verbose=1000, downsample=0)
