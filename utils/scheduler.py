from torch import nn
from torch.optim.lr_scheduler import CyclicLR as TorchCyclicLR


class CyclicLR(TorchCyclicLR):
    def state_dict(self):
        state = super().state_dict()
        # PyTorch 1.12 stores a bound method that also serializes the optimizer.
        state.pop("scale_fn", None)
        return state

    def load_state_dict(self, state_dict):
        state = state_dict.copy()
        state.pop("scale_fn", None)
        super().load_state_dict(state)


def set_bn_momentum_default(bn_momentum):
    def fn(m):
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.momentum = bn_momentum

    return fn

class BNMomentumScheduler(object):
    def __init__(self, model, bn_lambda, last_epoch=-1, setter=set_bn_momentum_default):
        if not isinstance(model, nn.Module):
            raise RuntimeError(
                "Class '{}' is not a PyTorch nn Module".format(type(model).__name__)
            )

        self.model = model
        self.setter = setter
        self.lmbd = bn_lambda

        self.step(last_epoch + 1)
        self.last_epoch = last_epoch

    def step(self, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1

        self.last_epoch = epoch
        self.model.apply(self.setter(self.lmbd(epoch)))
