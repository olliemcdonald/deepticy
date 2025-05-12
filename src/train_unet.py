from datetime import datetime
import os
import json

from tensorflow.keras import optimizers, callbacks
from tensorflow import zeros
import tensorflow as tf

from data_utils.data_preprocess import *
from nn.loss import losses

gpus = tf.config.experimental.list_physical_devices('GPU')
for gpu in gpus:
  tf.config.experimental.set_memory_growth(gpu, True)

# For mixed precision (maybe faster)
#from tensorflow.keras import mixed_precision
#mixed_precision.set_global_policy('mixed_float16')

#############################################
### Defining additional parameters
def train_unet(parameters, verbose = 0):
    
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
        
            
        
    ### Saving
    # File Name and Result Name
    if type(target_names) is tuple or type(target_names) is list:
        result_name = '_'.join(target_names) + datetime.now().strftime('_%Y%m%d_%H%M%S')
    else:
        result_name = target_names + datetime.now().strftime('_%Y%m%d_%H%M%S')
        
    path = parameters['RESULT_DIR'] + result_name
    
    parameters['RESULT_NAME'] = result_name
    parameters['PATH'] = path

    #############################################
    # Running the script

    ## custom loss function definition
    myloss = loss_fn_dict_ref[parameters['LOSS_FUNCTION']]
    try:
        my_loss = myloss(parameters['LOSS_ARGS'])
    except KeyError:
        my_loss = myloss()


    ## Model Definition
    initial_lr = 0.001
    model_arch = model_ref[parameters["MODEL"]]
    model = model_arch(parameters = parameters["MODEL_ARGS"])
    
    model.compile(optimizer=optimizers.Adam(lr=initial_lr, beta_1=0.9, beta_2=0.999),
                  loss=my_loss, metrics=['accuracy'])


    # Run once to get target dimensions
    tf_target_dim = model(zeros((1, input_dim[0], input_dim[1], input_dim[2], num_inputs))).shape
    target_dim = (tf_target_dim[1], tf_target_dim[2], tf_target_dim[3])
    parameters["TARGET_DIM"] = target_dim

    ###########################################
    ###########################################
    # SAVE PARAMETERS
    ### Training Results - create path and save weights
    if not os.path.exists(path):
        os.makedirs(path)

    # Save parameters
    params_fn = path + '/params.json'
    params_to_save = dict(parameters)
    for key in params_to_save.keys():
        if callable(params_to_save[key]):
            try:
                params_to_save[key] = params_to_save[key].__name__
            except:
                del params_to_save[key]
            
    # Dump parameters into json
    with open(params_fn, 'w') as f:
        json.dump(params_to_save, f)
    
    # Callback to reduce learning rate after every 3 epochs after the first 5 epochs
    def lr_scheduler(epoch, lr):
        if epoch < 6:
            return lr
        else:
            drop_rate = 0.75
            epochs_drop = 3.0
            return initial_lr * tf.math.pow(drop_rate, tf.math.floor(epoch / epochs_drop))
        
    learning_rate_callback = callbacks.LearningRateScheduler(lr_scheduler)
    model_callback = [learning_rate_callback]
    
    # Set up callback to save weights along the way
    model_checkpoint_callback = None
    if parameters['SAVE_WEIGHTS'] == 'all':
        weights_folder = path + '/weights'
        if not os.path.exists(weights_folder):
            os.makedirs(weights_folder)
        checkpoint_filepath = weights_folder + '/weights.{epoch:02d}.hdf5'
        
        model_checkpoint_callback = callbacks.ModelCheckpoint(
            filepath=checkpoint_filepath,
            save_weights_only=True,
            #monitor='val_acc',
            #mode='max',
            save_best_only=False)
    elif parameters['SAVE_WEIGHTS'] == True:
        model_fn = path + '/' + result_name + '.hdf5'
        model_checkpoint_callback = callbacks.ModelCheckpoint(
            filepath=model_fn,
            save_weights_only=True,
            #monitor='val_acc',
            #mode='max',
            save_best_only=False)
    
    model_callback = model_callback + [model_checkpoint_callback]
        
    ###########################################
    ###########################################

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

    
    # Train model
    model.fit(img_gen,
              steps_per_epoch=parameters['STEPS_PER_EPOCH'],
              epochs=parameters['EPOCHS'],
              verbose=verbose,
              shuffle=False,
              callbacks=model_callback,
              use_multiprocessing=False,
              max_queue_size=10)
    
    return model, parameters


#############################################
### Defining additional parameters
def train_unet_multigpu(parameters, verbose = 0):
    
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
        
            
        
    ### Saving
    # File Name and Result Name
    if type(target_names) is tuple or type(target_names) is list:
        result_name = '_'.join(target_names) + datetime.now().strftime('_%Y%m%d_%H%M%S')
    else:
        result_name = target_names + datetime.now().strftime('_%Y%m%d_%H%M%S')
        
    path = parameters['RESULT_DIR'] + result_name
    
    parameters['RESULT_NAME'] = result_name
    parameters['PATH'] = path

    #############################################
    # Running the script

    ## custom loss function definition
    myloss = loss_fn_dict_ref[parameters['LOSS_FUNCTION']]
    try:
        my_loss = myloss(parameters['LOSS_ARGS'])
    except KeyError:
        my_loss = myloss()


    ## Model Definition
    mirrored_strategy = tf.distribute.MirroredStrategy(devices=["/gpu:0", "/gpu:1"])
    with mirrored_strategy.scope():
        model_arch = model_ref[parameters["MODEL"]]
        model = model_arch(parameters = parameters["MODEL_ARGS"])
    
    model.compile(optimizer=optimizers.Adam(lr=0.0001, beta_1=0.9, beta_2=0.999),
                      loss=my_loss, metrics=['accuracy'])


    # Run once to get target dimensions
    tf_target_dim = model(zeros((1, input_dim[0], input_dim[1], input_dim[2], num_inputs))).shape
    target_dim = (tf_target_dim[1], tf_target_dim[2], tf_target_dim[3])
    parameters["TARGET_DIM"] = target_dim

    ###########################################
    ###########################################
    # SAVE PARAMETERS
    ### Training Results - create path and save weights
    if not os.path.exists(path):
        os.makedirs(path)

    # Save parameters
    params_fn = path + '/params.json'
    params_to_save = dict(parameters)
    for key in params_to_save.keys():
        if callable(params_to_save[key]):
            try:
                params_to_save[key] = params_to_save[key].__name__
            except:
                del params_to_save[key]
            
    # Dump parameters into json
    with open(params_fn, 'w') as f:
        json.dump(params_to_save, f)
    
    # Set up callback to save weights along the way
    if parameters['SAVE_WEIGHTS'] == 'all':
        weights_folder = path + '/weights'
        if not os.path.exists(weights_folder):
            os.makedirs(weights_folder)
        checkpoint_filepath = weights_folder + '/weights.{epoch:02d}.hdf5'
        
        model_checkpoint_callback = callbacks.ModelCheckpoint(
            filepath=checkpoint_filepath,
            save_weights_only=True,
            #monitor='val_acc',
            #mode='max',
            save_best_only=False)
        model_callback = [model_checkpoint_callback]
    elif parameters['SAVE_WEIGHTS'] == True:
        model_fn = path + '/' + result_name + '.hdf5'
        model_checkpoint_callback = callbacks.ModelCheckpoint(
            filepath=model_fn,
            save_weights_only=True,
            #monitor='val_acc',
            #mode='max',
            save_best_only=False)
        model_callback = [model_checkpoint_callback]
    else:
        model_callback = None
        
    ###########################################
    ###########################################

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

    
    # Train model
    model.fit(img_gen,
              steps_per_epoch=parameters['STEPS_PER_EPOCH'],
              epochs=parameters['EPOCHS'],
              verbose=verbose,
              shuffle=False,
              callbacks=model_callback,
              use_multiprocessing=False,
              max_queue_size=10)
    
    return model, parameters




#############################################
### training with loading in a previous set of weights
def train_unet_preloaded(parameters, model_weights_fn, verbose = 0):
    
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
        
            
        
    ### Saving
    # File Name and Result Name
    if type(target_names) is tuple or type(target_names) is list:
        result_name = '_'.join(target_names) + datetime.now().strftime('_%Y%m%d_%H%M%S')
    else:
        result_name = target_names + datetime.now().strftime('_%Y%m%d_%H%M%S')
        
    path = parameters['RESULT_DIR'] + result_name
    
    parameters['RESULT_NAME'] = result_name
    parameters['PATH'] = path

    #############################################
    # Running the script

    ## custom loss function definition
    myloss = loss_fn_dict_ref[parameters['LOSS_FUNCTION']]
    try:
        my_loss = myloss(parameters['LOSS_ARGS'])
    except KeyError:
        my_loss = myloss()


    ## Model Definition
    model_arch = model_ref[parameters["MODEL"]]
    model = model_arch(parameters = parameters["MODEL_ARGS"])
    
    model.compile(optimizer=optimizers.Adam(lr=0.0001, beta_1=0.9, beta_2=0.999),
                  loss=my_loss, metrics=['accuracy'])


    # Run once to get target dimensions
    tf_target_dim = model(zeros((1, input_dim[0], input_dim[1], input_dim[2], num_inputs))).shape
    target_dim = (tf_target_dim[1], tf_target_dim[2], tf_target_dim[3])
    parameters["TARGET_DIM"] = target_dim

    ###########################################
    ###########################################
    # SAVE PARAMETERS
    ### Training Results - create path and save weights
    if not os.path.exists(path):
        os.makedirs(path)

    # Save parameters
    params_fn = path + '/params.json'
    params_to_save = dict(parameters)
    for key in params_to_save.keys():
        if callable(params_to_save[key]):
            try:
                params_to_save[key] = params_to_save[key].__name__
            except:
                del params_to_save[key]
            
    # Dump parameters into json
    with open(params_fn, 'w') as f:
        json.dump(params_to_save, f)
    
    # Set up callback to save weights along the way
    # Set up callback to save weights along the way
    if parameters['SAVE_WEIGHTS'] == 'all':
        weights_folder = path + '/weights'
        if not os.path.exists(weights_folder):
            os.makedirs(weights_folder)
        checkpoint_filepath = weights_folder + '/weights.{epoch:02d}_v2.hdf5'
        
        model_checkpoint_callback = callbacks.ModelCheckpoint(
            filepath=checkpoint_filepath,
            save_weights_only=True,
            #monitor='val_acc',
            #mode='max',
            save_best_only=False)
        model_callback = [model_checkpoint_callback]
    elif parameters['SAVE_WEIGHTS'] == True:
        model_fn = path + '/' + result_name + '_v2.hdf5'
        model_checkpoint_callback = callbacks.ModelCheckpoint(
            filepath=model_fn,
            save_weights_only=True,
            #monitor='val_acc',
            #mode='max',
            save_best_only=False)
        model_callback = [model_checkpoint_callback]
    else:
        model_callback = None
        
    ###########################################
    ###########################################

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

    
    model.load_weights(model_weights_fn)

    # Train model
    model.fit(img_gen,
              steps_per_epoch=parameters['STEPS_PER_EPOCH'],
              epochs=parameters['EPOCHS'],
              verbose=verbose,
              shuffle=False,
              callbacks=model_callback,
              use_multiprocessing=False,
              max_queue_size=10)
    
    return model, parameters
