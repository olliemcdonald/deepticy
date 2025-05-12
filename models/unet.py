# UNet Model and Compilation
from tensorflow.keras import Model, layers, Input
from tensorflow import nn, concat

from nn.layers.conv3Dnormed import Conv3DNormx2, TConv3DNorm
from nn.layers.stitch import stitch3D

# basic 3d unet
# Note depth at 5 means middle layer will have _nfilters_init * 2^4
class UNet_Core(Model):
    """
    Basic UNet implementation with
    Max Pooling for Downsampling and Transpose Convolutions for Upsampling
    Depth is number of layers down middle piece is so depth-1 blocks on each
        side and image will get reduced by 2^(depth-1)
    Number of filters in middle channel will be 2^(depth-1)*initial filters
    """
    def __init__(self, parameters, data_format="channels_last", **kwargs):
        super(UNet_Core, self).__init__()


        self.NClasses = parameters['NCLASSES']
        self.nfilters = parameters['INITIAL_LAYERS']
        self.depth = parameters['DEPTH'] - 1
        self.data_format=data_format

        # Depth is number of Conv3DNormx2 Layers on each side including middle
        # set self.depth to depth-1 to build sides up
        
        if parameters['PADDING']:
            self.padding="same"
        else:
            self.padding="valid"
            
        if self.data_format=="channels_last":
            self.axis=-1
        else:
            self.axis=1
        

        # UNet Downsampling Loop
        self.downconvs = []
        self.maxpools = []
        for i in range(self.depth):
            self.downconvs+=[Conv3DNormx2(channels = self.nfilters * 2**i,
                                        kernel_size=(3,3,3),
                                        strides=(1,1,1),
                                        dilation_rate=(1,1,1),
                                        padding=self.padding,
                                        data_format=self.data_format)]

            self.maxpools+=[layers.MaxPooling3D(pool_size = (2,2,2),
                                                data_format=self.data_format)]


        # Dropout at final loop later - can do outside of loop
        self.drop1 = layers.Dropout(rate = 0.5)

        # Final Down Convolutional Layer
        self.final_downconv = Conv3DNormx2(channels = self.nfilters * 2**self.depth,
                                         kernel_size = (3,3,3),
                                         strides=(1,1,1),
                                         dilation_rate=(1,1,1),
                                         padding=self.padding,
                                         data_format=self.data_format)
        # Dropout after final layer
        self.drop2 = layers.Dropout(rate = 0.5)


        # Upsampling Side
        self.upsamps = []
        self.upconvs = []
        for i in range(self.depth):
            self.upsamps+=[TConv3DNorm(channels = self.nfilters * 2**(self.depth-i-1),
                                       kernel_size=(3,3,3),
                                       strides=(2,2,2),
                                       dilation_rate=(1,1,1),
                                       padding="same",
                                       data_format=self.data_format)]
            
            self.upconvs+=[Conv3DNormx2(channels = self.nfilters * 2**(self.depth-i-1),
                                      kernel_size=(3,3,3),
                                      strides=(1,1,1),
                                      dilation_rate=(1,1,1),
                                      padding=self.padding,
                                      data_format=self.data_format)]


        self.seg_classes = layers.Conv3D(filters = self.NClasses,
                                  kernel_size = (1,1,1),
                                  strides=(1,1,1),
                                  dilation_rate=(1,1,1),
                                  padding="same",
                                  #use_bias = False,
                                  data_format=self.data_format)


    def call(self, input_):
        x1 = input_
        #print(x1.shape)
        # Down Sampling Side - 1st Block
        dconvs = [self.downconvs[0](x1)]
        #print(dconvs[0].shape)
        pools = [self.maxpools[0](dconvs[0])]
        #print(pools[0].shape)


        # Down Sampling Side - Intermediate Blocks
        for i in range(1,self.depth-1):
            dconvs+=[self.downconvs[i](pools[i-1])]
            #print(dconvs[i].shape)
            pools+=[self.maxpools[i](dconvs[i])]
            #print(pools[i].shape)
        
        # Last layer has dropout first
        dconvs+=[self.downconvs[self.depth-1](pools[self.depth-2])]
        drop1 = self.drop1(dconvs[self.depth-1])
        pools+=[self.maxpools[self.depth-1](drop1)]

        # Middle - Final Block
        #print("middle")
        dconv_final = self.final_downconv(pools[self.depth-1])
        #print(dconv_final.shape)
        drop2 = self.drop2(dconv_final)
        #print(d2.shape)

        #print("up")
        # Upsampling - 1st Block
        tconvs = [self.upsamps[0](drop2)]
        #print(tconvs[0].shape)
        concats = [stitch3D(dconvs[self.depth-1], tconvs[0], axis=self.axis)]
        uconvs = [self.upconvs[0](concats[0])]
        #print(uconvs[0].shape)

        # Upsampling - All later blocks
        for i in range(1,self.depth):
            tconvs+=[self.upsamps[i](uconvs[i-1])]
            #print(tconvs[i].shape)
            concats+=[stitch3D(dconvs[self.depth-i-1], tconvs[i], axis=self.axis)]
            uconvs+=[self.upconvs[i](concats[i])]
            #print(uconvs[i].shape)

        # Segmentation
        logits = self.seg_classes(uconvs[self.depth-1])
        #print(logits.shape)

        # Return sigmoid / softmax depending on outputs
        return logits
        #return self.ChannelAct(logits)



class UNet_Classic(Model):    
    """
    Classic UNet implementation with a binary output
    """

    def __init__(self, parameters, data_format="channels_last", **kwargs):
        super(UNet_Classic, self).__init__()
        
        self.NClasses = parameters['NCLASSES']
        self.data_format = data_format
        self.unet = UNet_Core(parameters, self.data_format, **kwargs)
        
        # Last activation, customization for binary results
        if ( self.NClasses == 1):
            self.ChannelAct = nn.sigmoid
        else:
            def Softmax(x):
                return nn.softmax(x, self.axis)
            self.ChannelAct = Softmax
    
    def call(self, input_):
        logits = self.unet(input_)
        return self.ChannelAct(logits)




class UNet_CustomPooling(Model):
    """
    Basic UNet implementation with
    Max Pooling for Downsampling and Transpose Convolutions for Upsampling
    Depth is number of layers down middle piece is so depth-1 blocks on each
        side and image will get reduced by 2^(depth-1)
    Number of filters in middle channel will be 2^(depth-1)*initial filters
    """
    def __init__(self, parameters, data_format="channels_last", **kwargs):
        super(UNet_CustomPooling, self).__init__()


        self.NClasses = parameters['NCLASSES']
        self.nfilters = parameters['INITIAL_LAYERS']
        self.data_format=data_format
        
        self.pool_sizes = parameters['POOL_SIZES']
        self.depth = len(self.pool_sizes)

        # Depth is number of Conv3DNormx2 Layers on each side including middle
        # set self.depth to depth-1 to build sides up
        
        if parameters['PADDING']:
            self.padding="same"
        else:
            self.padding="valid"
            
        if self.data_format=="channels_last":
            self.axis=-1
        else:
            self.axis=1
        

        # UNet Downsampling Loop
        self.downconvs = []
        self.maxpools = []
        layer_ind = 0
        for i in range(self.depth):
            self.downconvs+=[Conv3DNormx2(channels = self.nfilters * 2**i,
                                          kernel_size=(3,3,3),
                                          strides=(1,1,1),
                                          dilation_rate=(1,1,1),
                                          padding=self.padding,
                                          data_format=self.data_format)]

            self.maxpools+=[layers.MaxPooling3D(pool_size = self.pool_sizes[layer_ind],
                                                data_format=self.data_format)]
            layer_ind += 1


        # Dropout at final loop later - can do outside of loop
        self.drop1 = layers.Dropout(rate = 0.5)

        # Final Down Convolutional Layer
        self.final_downconv = Conv3DNormx2(channels = self.nfilters * 2**self.depth,
                                         kernel_size = (3,3,3),
                                         strides=(1,1,1),
                                         dilation_rate=(1,1,1),
                                         padding=self.padding,
                                         data_format=self.data_format)
        # Dropout after final layer
        self.drop2 = layers.Dropout(rate = 0.5)


        # Upsampling Side
        self.upsamps = []
        self.upconvs = []
        layer_ind -= 1
        for i in range(self.depth):
            self.upsamps+=[TConv3DNorm(channels = self.nfilters * 2**(self.depth-i-1),
                                       kernel_size=(3,3,3),
                                       strides=self.pool_sizes[layer_ind],
                                       dilation_rate=(1,1,1),
                                       padding="same",
                                       data_format=self.data_format)]
            
            self.upconvs+=[Conv3DNormx2(channels = self.nfilters * 2**(self.depth-i-1),
                                      kernel_size=(3,3,3),
                                      strides=(1,1,1),
                                      dilation_rate=(1,1,1),
                                      padding=self.padding,
                                      data_format=self.data_format)]
            layer_ind -= 1


        self.seg_classes = layers.Conv3D(filters = self.NClasses,
                                  kernel_size = (1,1,1),
                                  strides=(1,1,1),
                                  dilation_rate=(1,1,1),
                                  padding="same",
                                  #use_bias = False,
                                  data_format=self.data_format)


    def call(self, input_):
        x1 = input_
        #print(x1.shape)
        # Down Sampling Side - 1st Block
        dconvs = [self.downconvs[0](x1)]
        #print(dconvs[0].shape)
        pools = [self.maxpools[0](dconvs[0])]
        #print(pools[0].shape)


        # Down Sampling Side - Intermediate Blocks
        for i in range(1,self.depth-1):
            dconvs+=[self.downconvs[i](pools[i-1])]
            #print(dconvs[i].shape)
            pools+=[self.maxpools[i](dconvs[i])]
            #print(pools[i].shape)
        
        # Last layer has dropout first
        dconvs+=[self.downconvs[self.depth-1](pools[self.depth-2])]
        drop1 = self.drop1(dconvs[self.depth-1])
        pools+=[self.maxpools[self.depth-1](drop1)]

        # Middle - Final Block
        #print("middle")
        dconv_final = self.final_downconv(pools[self.depth-1])
        #print(dconv_final.shape)
        drop2 = self.drop2(dconv_final)
        #print(drop2.shape)

        #print("up")
        # Upsampling - 1st Block
        tconvs = [self.upsamps[0](drop2)]
        #print(tconvs[0].shape)
        concats = [stitch3D(dconvs[self.depth-1], tconvs[0], axis=self.axis)]
        uconvs = [self.upconvs[0](concats[0])]
        #print(uconvs[0].shape)

        # Upsampling - All later blocks
        for i in range(1,self.depth):
            tconvs+=[self.upsamps[i](uconvs[i-1])]
            #print(tconvs[i].shape)
            concats+=[stitch3D(dconvs[self.depth-i-1], tconvs[i], axis=self.axis)]
            uconvs+=[self.upconvs[i](concats[i])]
            #print(uconvs[i].shape)

        # Segmentation
        logits = self.seg_classes(uconvs[self.depth-1])
        #print(logits.shape)

        # Return sigmoid / softmax depending on outputs
        return logits
        #return self.ChannelAct(logits)
        
        
class UNet_CustomSegmentation(Model):    
    """
    Classic UNet implementation with a binary output
    """

    def __init__(self, parameters, data_format="channels_last", **kwargs):
        super(UNet_CustomSegmentation, self).__init__()
        
        self.NClasses = parameters['NCLASSES']
        self.data_format = data_format
        self.unet = UNet_CustomPooling(parameters, self.data_format, **kwargs)
        
        if parameters['PADDING']:
            self.padding="same"
        else:
            self.padding="valid"
            
        if self.data_format=="channels_last":
            self.axis=-1
        else:
            self.axis=1
        
        # Last activation, customization for binary results
        if ( self.NClasses == 1):
            self.ChannelAct = nn.sigmoid
        else:
            def Softmax(x):
                return nn.softmax(x, self.axis)
            self.ChannelAct = Softmax
    
    def call(self, input_):
        logits = self.unet(input_)
        return self.ChannelAct(logits)
    
    
class UNet_CustomRegression(Model):    
    """
    Classic UNet implementation with a binary output
    """

    def __init__(self, parameters, data_format="channels_last", **kwargs):
        super(UNet_CustomRegression, self).__init__()
        
        self.NClasses = parameters['NCLASSES']
        self.data_format = data_format
        self.unet = UNet_CustomPooling(parameters, self.data_format, **kwargs)
        
        if parameters['PADDING']:
            self.padding="same"
        else:
            self.padding="valid"
            
        if self.data_format=="channels_last":
            self.axis=-1
        else:
            self.axis=1
        
        # Last activation, customization for binary results
        self.ChannelAct = nn.sigmoid
    
    def call(self, input_):
        logits = self.unet(input_)
        return self.ChannelAct(logits)
    
    
    
class UNet_Diagnostic_NoConnections(Model):
    """
    Basic UNet implementation with
    Max Pooling for Downsampling and Transpose Convolutions for Upsampling
    Depth is number of layers down middle piece is so depth-1 blocks on each
        side and image will get reduced by 2^(depth-1)
    Number of filters in middle channel will be 2^(depth-1)*initial filters
    """
    def __init__(self, parameters, data_format="channels_last", **kwargs):
        super(UNet_Diagnostic_NoConnections, self).__init__()


        self.NClasses = parameters['NCLASSES']
        self.nfilters = parameters['INITIAL_LAYERS']
        self.data_format=data_format
        
        self.pool_sizes = parameters['POOL_SIZES']
        self.depth = len(self.pool_sizes)

        # Depth is number of Conv3DNormx2 Layers on each side including middle
        # set self.depth to depth-1 to build sides up
        
        if parameters['PADDING']:
            self.padding="same"
        else:
            self.padding="valid"
            
        if self.data_format=="channels_last":
            self.axis=-1
        else:
            self.axis=1
        

        # UNet Downsampling Loop
        self.downconvs = []
        self.maxpools = []
        layer_ind = 0
        for i in range(self.depth):
            self.downconvs+=[Conv3DNormx2(channels = self.nfilters * 2**i,
                                          kernel_size=(3,3,3),
                                          strides=(1,1,1),
                                          dilation_rate=(1,1,1),
                                          padding=self.padding,
                                          data_format=self.data_format)]

            self.maxpools+=[layers.MaxPooling3D(pool_size = self.pool_sizes[layer_ind],
                                                data_format=self.data_format)]
            layer_ind += 1


        # Final Down Convolutional Layer
        self.final_downconv = Conv3DNormx2(channels = self.nfilters * 2**self.depth,
                                         kernel_size = (3,3,3),
                                         strides=(1,1,1),
                                         dilation_rate=(1,1,1),
                                         padding=self.padding,
                                         data_format=self.data_format)

        # Upsampling Side
        self.upsamps = []
        self.upconvs = []
        layer_ind -= 1
        for i in range(self.depth):
            self.upsamps+=[TConv3DNorm(channels = self.nfilters * 2**(self.depth-i-1),
                                       kernel_size=(3,3,3),
                                       strides=self.pool_sizes[layer_ind],
                                       dilation_rate=(1,1,1),
                                       padding="same",
                                       data_format=self.data_format)]
            
            self.upconvs+=[Conv3DNormx2(channels = self.nfilters * 2**(self.depth-i-1),
                                      kernel_size=(3,3,3),
                                      strides=(1,1,1),
                                      dilation_rate=(1,1,1),
                                      padding=self.padding,
                                      data_format=self.data_format)]
            layer_ind -= 1


        self.seg_classes = layers.Conv3D(filters = self.NClasses,
                                  kernel_size = (1,1,1),
                                  strides=(1,1,1),
                                  dilation_rate=(1,1,1),
                                  padding="same",
                                  #use_bias = False,
                                  data_format=self.data_format)


    def call(self, input_):
        x1 = input_
        print(x1.shape)
        # Down Sampling Side - 1st Block
        dconvs = [self.downconvs[0](x1)]
        print(dconvs[0].shape)
        pools = [self.maxpools[0](dconvs[0])]
        print(pools[0].shape)


        # Down Sampling Side - Intermediate Blocks
        for i in range(1,self.depth-1):
            dconvs+=[self.downconvs[i](pools[i-1])]
            print(dconvs[i].shape)
            pools+=[self.maxpools[i](dconvs[i])]
            print(pools[i].shape)
        
        # Last layer has dropout first
        dconvs+=[self.downconvs[self.depth-1](pools[self.depth-2])]
        pools+=[self.maxpools[self.depth-1](dconvs[self.depth-1])]

        # Middle - Final Block
        print("middle")
        dconv_final = self.final_downconv(pools[self.depth-1])
        print(dconv_final.shape)

        print("up")
        # Upsampling - 1st Block
        tconvs = [self.upsamps[0](dconv_final)]
        print(tconvs[0].shape)
        uconvs = [self.upconvs[0](tconvs[0])]
        print(uconvs[0].shape)

        # Upsampling - All later blocks
        for i in range(1,self.depth):
            tconvs+=[self.upsamps[i](uconvs[i-1])]
            print(tconvs[i].shape)
            uconvs+=[self.upconvs[i](tconvs[i])]
            print(uconvs[i].shape)

        # Segmentation
        logits = self.seg_classes(uconvs[self.depth-1])
        print(logits.shape)

        # Return sigmoid / softmax depending on outputs
        return logits
        #return self.ChannelAct(logits)




class UNet2D_CustomPooling(Model):
    """
    Basic UNet implementation with
    Max Pooling for Downsampling and Transpose Convolutions for Upsampling
    Depth is number of layers down middle piece is so depth-1 blocks on each
        side and image will get reduced by 2^(depth-1)
    Number of filters in middle channel will be 2^(depth-1)*initial filters
    """
    def __init__(self, parameters, data_format="channels_last", **kwargs):
        super(UNet2D_CustomPooling, self).__init__()


        self.NClasses = parameters['NCLASSES']
        self.nfilters = parameters['INITIAL_LAYERS']
        self.data_format=data_format
        
        self.pool_sizes = parameters['POOL_SIZES']
        self.depth = len(self.pool_sizes)

        # Depth is number of Conv3DNormx2 Layers on each side including middle
        # set self.depth to depth-1 to build sides up
        
        if parameters['PADDING']:
            self.padding="same"
        else:
            self.padding="valid"
            
        if self.data_format=="channels_last":
            self.axis=-1
        else:
            self.axis=1
        

        # UNet Downsampling Loop
        self.downconvs = []
        self.maxpools = []
        layer_ind = 0
        for i in range(self.depth):
            self.downconvs+=[Conv3DNormx2(channels = self.nfilters * 2**i,
                                          kernel_size=(1,3,3),
                                          strides=(1,1,1),
                                          dilation_rate=(1,1,1),
                                          padding=self.padding,
                                          data_format=self.data_format)]

            self.maxpools+=[layers.MaxPooling3D(pool_size = (1, self.pool_sizes[layer_ind][1], self.pool_sizes[layer_ind][2]),
                                                data_format=self.data_format)]
            layer_ind += 1


        # Dropout at final loop later - can do outside of loop
        self.drop1 = layers.Dropout(rate = 0.5)

        # Final Down Convolutional Layer
        self.final_downconv = Conv3DNormx2(channels = self.nfilters * 2**self.depth,
                                         kernel_size = (1,3,3),
                                         strides=(1,1,1),
                                         dilation_rate=(1,1,1),
                                         padding=self.padding,
                                         data_format=self.data_format)
        # Dropout after final layer
        self.drop2 = layers.Dropout(rate = 0.5)


        # Upsampling Side
        self.upsamps = []
        self.upconvs = []
        layer_ind -= 1
        for i in range(self.depth):
            self.upsamps+=[TConv3DNorm(channels = self.nfilters * 2**(self.depth-i-1),
                                       kernel_size=(1,3,3),
                                       strides=(1, self.pool_sizes[layer_ind][1], self.pool_sizes[layer_ind][2]),
                                       dilation_rate=(1,1,1),
                                       padding="same",
                                       data_format=self.data_format)]
            
            self.upconvs+=[Conv3DNormx2(channels = self.nfilters * 2**(self.depth-i-1),
                                      kernel_size=(1,3,3),
                                      strides=(1,1,1),
                                      dilation_rate=(1,1,1),
                                      padding=self.padding,
                                      data_format=self.data_format)]
            layer_ind -= 1


        self.seg_classes = layers.Conv3D(filters = self.NClasses,
                                  kernel_size = (1,1,1),
                                  strides=(1,1,1),
                                  dilation_rate=(1,1,1),
                                  padding="same",
                                  #use_bias = False,
                                  data_format=self.data_format)


    def call(self, input_):
        x1 = input_
        #print(x1.shape)
        # Down Sampling Side - 1st Block
        dconvs = [self.downconvs[0](x1)]
        #print(dconvs[0].shape)
        pools = [self.maxpools[0](dconvs[0])]
        #print(pools[0].shape)


        # Down Sampling Side - Intermediate Blocks
        for i in range(1,self.depth-1):
            dconvs+=[self.downconvs[i](pools[i-1])]
            #print(dconvs[i].shape)
            pools+=[self.maxpools[i](dconvs[i])]
            #print(pools[i].shape)
        
        # Last layer has dropout first
        dconvs+=[self.downconvs[self.depth-1](pools[self.depth-2])]
        drop1 = self.drop1(dconvs[self.depth-1])
        pools+=[self.maxpools[self.depth-1](drop1)]

        # Middle - Final Block
        #print("middle")
        dconv_final = self.final_downconv(pools[self.depth-1])
        #print(dconv_final.shape)
        drop2 = self.drop2(dconv_final)
        #print(drop2.shape)

        #print("up")
        # Upsampling - 1st Block
        tconvs = [self.upsamps[0](drop2)]
        #print(tconvs[0].shape)
        concats = [stitch3D(dconvs[self.depth-1], tconvs[0], axis=self.axis)]
        uconvs = [self.upconvs[0](concats[0])]
        #print(uconvs[0].shape)

        # Upsampling - All later blocks
        for i in range(1,self.depth):
            tconvs+=[self.upsamps[i](uconvs[i-1])]
            #print(tconvs[i].shape)
            concats+=[stitch3D(dconvs[self.depth-i-1], tconvs[i], axis=self.axis)]
            uconvs+=[self.upconvs[i](concats[i])]
            #print(uconvs[i].shape)

        # Segmentation
        logits = self.seg_classes(uconvs[self.depth-1])
        #print(logits.shape)

        # Return sigmoid / softmax depending on outputs
        return logits
        #return self.ChannelAct(logits)
        
        
class UNet2D_CustomSegmentation(Model):    
    """
    Classic UNet implementation with a binary output
    """

    def __init__(self, parameters, data_format="channels_last", **kwargs):
        super(UNet2D_CustomSegmentation, self).__init__()
        
        self.NClasses = parameters['NCLASSES']
        self.data_format = data_format
        self.unet = UNet2D_CustomPooling(parameters, self.data_format, **kwargs)
        
        if parameters['PADDING']:
            self.padding="same"
        else:
            self.padding="valid"
            
        if self.data_format=="channels_last":
            self.axis=-1
        else:
            self.axis=1
        
        # Last activation, customization for binary results
        if ( self.NClasses == 1):
            self.ChannelAct = nn.sigmoid
        else:
            def Softmax(x):
                return nn.softmax(x, self.axis)
            self.ChannelAct = Softmax
    
    def call(self, input_):
        logits = self.unet(input_)
        return self.ChannelAct(logits)
    

class UNet2D_CustomRegression(Model):    
    """
    Classic UNet implementation with a binary output
    """

    def __init__(self, parameters, data_format="channels_last", **kwargs):
        super(UNet2D_CustomRegression, self).__init__()
        
        self.NClasses = parameters['NCLASSES']
        self.data_format = data_format
        self.unet = UNet2D_CustomPooling(parameters, self.data_format, **kwargs)
        
        if parameters['PADDING']:
            self.padding="same"
        else:
            self.padding="valid"
            
        if self.data_format=="channels_last":
            self.axis=-1
        else:
            self.axis=1
        
        # Last activation, customization for binary results
        self.ChannelAct = nn.sigmoid
    
    def call(self, input_):
        logits = self.unet(input_)
        return self.ChannelAct(logits)
    