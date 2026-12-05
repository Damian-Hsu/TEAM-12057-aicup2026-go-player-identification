"""Start derived CNN training with CUDA hidden before importing PyTorch."""
import os
import sys


def main():
    if 'torch' in sys.modules:raise RuntimeError('Use python -m tools.training.cnn_derived_cpu in a new process')
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    from .cnn_derived import main as train
    train(sys.argv[1:],device='cpu')


if __name__=='__main__':main()
