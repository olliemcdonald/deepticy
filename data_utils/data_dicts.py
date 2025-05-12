"""
This module just contains locations and names of the files used for training the different
models along with references to different loss functions and model architectures for easy
switching during experimenting.
"""
from models import unet
from nn.loss.losses import *
from tensorflow.keras import losses as keras_losses

image_dict_ref = {'Vasc' : {'fn' : './data/3D/vasc',
                            'training_images' : ['190310KK_st4.hdf5',
                                                 '190325KK_st5.hdf5',
                                                 '190402KK_st1.hdf5',
                                                 '190402KK_st2.hdf5',
                                                 '190402KK_st3.hdf5',
                                                 '190402KK_st4.hdf5',
                                                 '190429KK_st5.hdf5',
                                                 '210320KK_st1.hdf5',
                                                 '210320KK_st2.hdf5',
                                                 '210320KK_st3.hdf5',
                                                 '210320KK_st4.hdf5',
                                                 '210320KK_st5.hdf5',
                                                 '210320KK_st6.hdf5',
                                                 '210320KK_st7.hdf5'],
                            'test_image' : ['190429KK_st6.hdf5']
                       },
                  'Bone' : {'fn' : './data/3D/bone',
                            'training_images' : ['190325KK_st8.hdf5',
                                                 '190402KK_st5.hdf5',
                                                 '190402KK_st6.hdf5',
                                                 '190402KK_st7.hdf5'],
                            'test_image' : ['190415KK_st7.hdf5']
                           },
                  'MK' : {'fn' : './data/3D/mk',
                            'training_images' : ['190310KK_st3.hdf5',
                                                 '190310KK_st2.hdf5',
                                                 '190310KK_st1.hdf5',
                                                 '190325KK_st4.hdf5',
                                                 '190415KK_st2.hdf5',
                                                 '190429KK_st3.hdf5',
                                                 '210607KK_st2.hdf5',
                                                 '210607KK_st3.hdf5',
                                                 '210607KK_st4.hdf5',
                                                 '210607KK_st5.hdf5',
                                                 '210607KK_st6.hdf5',
                                                 '210607KK_st7.hdf5',
                                                 ],
                            'test_image' : ['190318KK_st2.hdf5']
                           },
                  'BODIPY' : {'fn' : './data/3D/vasc',
                            'training_images' : ['190402KK_st1.hdf5',
                                                 '190402KK_st2.hdf5',
                                                 '190402KK_st3.hdf5',
                                                 '190402KK_st4.hdf5',
                                                 '190429KK_st5.hdf5',
                                                 '210320KK_st1.hdf5',
                                                 '210320KK_st2.hdf5',
                                                 '210320KK_st3.hdf5',
                                                 '210320KK_st4.hdf5',
                                                 '210320KK_st5.hdf5',
                                                 '210320KK_st6.hdf5',
                                                 '210320KK_st7.hdf5'],
                            'test_image' : ['190429KK_st6.hdf5']
                           },
                  'GFP' : {'fn' : './data/3D/gfp',
                          'training_images' : ['200728KK_st2.hdf5',
                                               '200901KK_st2.hdf5',
                                               '210518KK_st10.hdf5',
                                               '200901KK_st1.hdf5',
                                               '200901KK_st3.hdf5',
                                               '210518KK_st11.hdf5',
                                               '210518KK_st1.hdf5'],
                          'test_image' : ['210518KK_st12.hdf5']
                         },
                  'ENDOMUCIN' : {'fn' : './data/3D/enmc',
                            'training_images' : ['210806KK_st1.hdf5',
                                                 '210806KK_st2.hdf5',
                                                 '210806KK_st3.hdf5',
                                                 '210806KK_st4.hdf5',
                                                 '210806KK_st5.hdf5',
                                                 '210806KK_st6.hdf5',
                                                 '210806KK_st7.hdf5',
                                                 '210806KK_st8.hdf5',
                                                 '210806KK_st9.hdf5',
                                                 '210806KK_st10.hdf5',
                                                 '210806KK_st12.hdf5'],
                            'test_image' : ['210806KK_st11.hdf5']
                           },
                 }


loss_fn_dict_ref = {'focal_loss'    : focal_loss,
                    'dice_loss'     : dice_loss,
                    'tanimoto_loss' : tanimoto_loss,
                    'tanimoto_mean_loss' : tanimoto_mean_loss,
                    'tversky_loss'  : tversky_loss,
                    'bce_dice_loss' : bce_dice_loss,
                    'mse'           : keras_losses.MeanSquaredError}


model_ref = {'UNet_Core' : unet.UNet_Core,
             'UNet_Classic' : unet.UNet_Classic,
             'UNet_CustomPooling' : unet.UNet_CustomPooling,
             'UNet_CustomSegmentation' : unet.UNet_CustomSegmentation,
             'UNet_CustomRegression' : unet.UNet_CustomRegression,
             'UNet2D_CustomSegmentation' : unet.UNet2D_CustomSegmentation,
             'UNet2D_CustomRegression' : unet.UNet2D_CustomRegression}
