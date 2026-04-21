import torch


class ModelParam:

    def __init__(self, batch, layer, lr, seed, rho, epoch, save=False, epoch_inner=10, dtype=torch.float32):
        self.batch, self.layer = batch, layer
        self.lr = lr
        self.seed = seed
        self.rho, self.epoch = rho, epoch
        self.save = save
        self.epoch_inner = epoch_inner
        self.dtype = dtype
