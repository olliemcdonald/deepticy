from tensorflow.keras import layers
from tensorflow import nn


class Conv3DNormed(layers.Layer):
    """
        Convenience wrapper layer for 3D convolutions
        with Batch Normalization layer
        All other keywords are the same as layers.Conv2D
    """

    def __init__(self,  channels, kernel_size, strides=(1, 1, 1),
                 padding="valid", dilation_rate=(1, 1, 1), activation=None,
                 data_format="channels_last", **kwargs):
        super(Conv3DNormed, self).__init__()

        if data_format=="channels_last":
            self.axis=-1
        else:
            self.axis=1

        self.conv3d = layers.Conv3D(channels, kernel_size = kernel_size,
                                    strides= strides,
                                    padding=padding,
                                    dilation_rate= dilation_rate,
                                    activation=activation,
                                    use_bias=False,
                                    data_format=data_format,
                                    **kwargs)

        self.norm_layer = layers.BatchNormalization(axis=self.axis)


    def call(self,_x):

        x = self.conv3d(_x)
        x = self.norm_layer(x)

        return x


class Conv3DNormx2(layers.Layer):
    """
    Wrapper for 3D Convolution, ReLU, and BatchNormalization
    Note: ResUNET-a performs convolutions in downsample with relu first
    """


    def __init__(self,  channels, kernel_size, strides=(1, 1, 1),
                 dilation_rate=(1, 1, 1), activation=None,
                 data_format="channels_last", padding="valid", **kwargs):
        super(Conv3DNormx2, self).__init__()

        if data_format=="channels_last":
            self.axis=-1
        else:
            self.axis=1

        self.conv3d_1 = layers.Conv3D(channels, kernel_size = kernel_size,
                                      strides= strides,
                                      padding=padding,
                                      dilation_rate= dilation_rate,
                                      activation=activation,
                                      #use_bias=False,
                                      data_format=data_format,
                                      **kwargs)

        self.norm_1 = layers.BatchNormalization(axis=self.axis)

        self.conv3d_2 = layers.Conv3D(channels, kernel_size = kernel_size,
                                      strides= strides,
                                      padding=padding,
                                      dilation_rate= dilation_rate,
                                      activation=activation,
                                      #use_bias=False,
                                      data_format=data_format,
                                      **kwargs)

        self.norm_2 = layers.BatchNormalization(axis=self.axis)


    def call(self,_x):

        x = self.conv3d_1(_x)
        x = self.norm_1(x)
        x = nn.relu(x)

        x = self.conv3d_2(x)
        x = self.norm_2(x)
        x = nn.relu(x)


        return x


class TConv3DNorm(layers.Layer):
    """
    Wrapper for 3D Transpose Convolution, and BatchNormalization
    """


    def __init__(self,  channels, kernel_size, strides=(2,2,2),
                 dilation_rate=(1, 1, 1), activation=None,
                 data_format="channels_last", padding="same", **kwargs):
        super(TConv3DNorm, self).__init__()

        if data_format=="channels_last":
            self.axis=-1
        else:
            self.axis=1

        self.tconv2d = layers.Conv3DTranspose(channels, kernel_size = kernel_size,
                                    strides= strides,
                                    padding=padding,
                                    dilation_rate= dilation_rate,
                                    activation=activation,
                                    #use_bias=False,
                                    data_format=data_format,
                                    **kwargs)

        self.norm = layers.BatchNormalization(axis=self.axis)


    def call(self,_x):

        x = self.tconv2d(_x)
        x = self.norm(x)
        x = nn.relu(x)

        return x
