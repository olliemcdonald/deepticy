# Dice Loss
from tensorflow.keras import losses as keras_losses
from tensorflow import math, convert_to_tensor, constant

# Focal Loss (Reduces effect of correctly classified pixels)
class focal_loss(keras_losses.Loss):
    """

    Parameters
    ----------
    y_true : binary tensor that will be converted to float
    y_pred : float tensor
    args: tuple of arguments (gamma, alpha)
    reduction: type of reduction to use to get to scalar
    gamma : float
    alpha : float

    Returns
    -------
    loss : float scalar

    """
    def __init__(self, args = (2.0, 0.25), reduction=keras_losses.Reduction.AUTO, name="Focal_Loss"):
        super(focal_loss, self).__init__(reduction=reduction)

        # Make sure args has 2 arguments
        if not isinstance(args, (list, tuple)):
            raise ValueError('Wrong Loss Function Arguments. Use tuple of correct length')
        if len(args) != 2:
            raise ValueError('Loss Function Argument Length Doesn\' match Loss Function.')

        self.gamma = constant(args[0])
        self.alpha = constant(args[1])

    def call(self, y_true, y_pred):
        y_pred = convert_to_tensor(y_pred)
        y_true = convert_to_tensor(y_true, dtype=y_pred.dtype)
        # in following: first summand when y_true = 1 and 2nd when y_true = 0
        loss =  -1.0 * (self.alpha * math.pow(1.0 - y_pred, self.gamma) * math.log(y_pred) * y_true + (1 - self.alpha) * math.pow(y_pred, self.gamma) * math.log(1.0 - y_pred) * (1.0 - y_true))
        return loss



class dice_loss(keras_losses.Loss):
    """

    Parameters
    ----------
    y_true : binary tensor
        true image.
    y_pred : binary tensor with same shape as y_true
        predicted image.
    args: tuple of arguments (power, smooth)
        power : float
            power for standardization in denominator. The default is 2.0.
        smooth : float, optional
            smoothing value to prevent nan. The default is 0.0.

    Returns
    -------
    loss : float scalar

    """
    def __init__(self, args = (2.0, 0.01), name="dice_loss"):
        super(dice_loss, self).__init__()

        # Make sure args has 2 arguments
        if not isinstance(args, (list, tuple)):
            raise ValueError('Wrong Loss Function Arguments. Use tuple of correct length')
        if len(args) != 2:
            raise ValueError('Loss Function Argument Length Doesn\' match Loss Function.')

        self.power = constant(args[0])
        self.smooth = constant(args[1])

    def call(self, y_true, y_pred):
        y_pred = convert_to_tensor(y_pred)
        y_true = convert_to_tensor(y_true, dtype=y_pred.dtype)
        num = math.reduce_sum(2. * (y_true * y_pred))
        denom = math.reduce_sum(math.pow(y_true, self.power) + math.pow(y_pred, self.power))
        coeff = (num + self.smooth) / (denom + self.smooth)
        return 1 - coeff


class tanimoto_loss(keras_losses.Loss):
    """

    Parameters
    ----------
    y_true : binary tensor
        true image.
    y_pred : binary tensor with same shape as y_true
        predicted image.
    args: tuple of arguments (power, smooth)
        power : float
            power for standardization in denominator. The default is 2.0.
        smooth : float, optional
            smoothing value to prevent nan. The default is 0.0.

    Returns
    -------
    loss : float scalar

    """
    def __init__(self, args = (2.0, 0.00), name="tanimoto_loss"):
        super(tanimoto_loss, self).__init__()

        # Make sure args has 2 arguments
        if not isinstance(args, (list, tuple)):
            raise ValueError('Wrong Loss Function Arguments. Use tuple of correct length')
        if len(args) != 2:
            raise ValueError('Loss Function Argument Length Doesn\' match Loss Function.')

        self.power = constant(args[0])
        self.smooth = constant(args[1])

    def call(self, y_true, y_pred):
        y_pred = convert_to_tensor(y_pred)
        y_true = convert_to_tensor(y_true, dtype=y_pred.dtype)

        num = math.reduce_sum((y_true * y_pred))
        denom = math.reduce_sum(math.pow(y_true, self.power) + math.pow(y_pred, self.power)) - num
        num_comp = math.reduce_sum(((1 - y_true) * (1 - y_pred)))
        denom_comp = math.reduce_sum(math.pow((1 - y_true), self.power) + math.pow((1 - y_pred), self.power)) - num_comp
        coeff = (((num + self.smooth) / (denom + self.smooth)) + ((num_comp + self.smooth) / (denom_comp + self.smooth))) / 2.0
        return 1 - coeff
    
    
class tanimoto_mean_loss(keras_losses.Loss):
    """

    Parameters
    ----------
    y_true : binary tensor
        true image.
    y_pred : binary tensor with same shape as y_true
        predicted image.
    args: tuple of arguments (power, smooth)
        power : float
            power for standardization in denominator. The default is 2.0.
        smooth : float, optional
            smoothing value to prevent nan. The default is 0.0.

    Returns
    -------
    loss : float scalar

    """
    def __init__(self, args = (2.0, 0.00), name="tanimoto_mean_loss"):
        super(tanimoto_mean_loss, self).__init__()

        # Make sure args has 2 arguments
        if not isinstance(args, (list, tuple)):
            raise ValueError('Wrong Loss Function Arguments. Use tuple of correct length')
        if len(args) != 2:
            raise ValueError('Loss Function Argument Length Doesn\' match Loss Function.')

        self.power = constant(args[0])
        self.smooth = constant(args[1])

    def call(self, y_true, y_pred):
        y_pred = convert_to_tensor(y_pred)
        y_true = convert_to_tensor(y_true, dtype=y_pred.dtype)

        num = math.reduce_sum((y_true * y_pred), axis=(1,2,3))
        denom = math.reduce_sum(math.pow(y_true, self.power) + math.pow(y_pred, self.power), axis=(1,2,3)) - num
        num_comp = math.reduce_sum(((1 - y_true) * (1 - y_pred)), axis=(1,2,3))
        denom_comp = math.reduce_sum(math.pow((1 - y_true), self.power) + math.pow((1 - y_pred), self.power), axis=(1,2,3)) - num_comp
        coeff = (((num + self.smooth) / (denom + self.smooth)) + ((num_comp + self.smooth) / (denom_comp + self.smooth))) / 2.0
        return 1 - math.reduce_mean(coeff)



class tversky_loss(keras_losses.Loss):
    """

    Parameters
    ----------
    y_true : binary tensor
        true image.
    y_pred : binary tensor with same shape as y_true
        predicted image.
    args: tuple of arguments (beta, smooth)
        beta : float
        smooth : float, optional
            smoothing value to prevent nan. The default is 0.01.

    Returns
    -------
    loss : float scalar

    """
    def __init__(self, args = (0.5, 0.01), name="tversky_loss"):
        super(tversky_loss, self).__init__()

        # Make sure args has 2 arguments
        if not isinstance(args, (list, tuple)):
            raise ValueError('Wrong Loss Function Arguments. Use tuple of correct length')
        if len(args) != 2:
            raise ValueError('Loss Function Argument Length Doesn\' match Loss Function.')

        self.beta = constant(args[0])
        self.smooth = constant(args[1])

    def call(self, y_true, y_pred):
        y_pred = convert_to_tensor(y_pred)
        y_true = convert_to_tensor(y_true, dtype=y_pred.dtype)
        num = math.reduce_sum(y_true * y_pred)
        denom = math.reduce_sum(y_true * y_pred + self.beta * (1 - y_true) * y_pred + (1 - self.beta) * y_true * (1 - y_pred))
        loss = 1 - (num + self.smooth) / (denom + self.smooth)
        return loss


# Sum of Binary Cross Entropy and Dice Coefficient
class bce_dice_loss(keras_losses.Loss):
    def __init__(self, args = (2.0, 0.01), from_logits=False, label_smoothing=0,
                 reduction=keras_losses.Reduction.AUTO,name="bce_dice_loss"):
        super(bce_dice_loss, self).__init__()


        # Make sure args has 2 arguments
        if not isinstance(args, (list, tuple)):
            raise ValueError('Wrong Loss Function Arguments. Use tuple of correct length')
        if len(args) != 2:
            raise ValueError('Loss Function Argument Length Doesn\' match Loss Function.')

        self.args = args
        self.bce = keras_losses.BinaryCrossentropy(from_logits=from_logits,
                                                   label_smoothing=label_smoothing,
                                                   reduction=reduction)
        self.dl = dice_loss(args=self.args)


    def call(self, y_true, y_pred):
        return self.bce(y_true, y_pred) + self.dl(y_true, y_pred)