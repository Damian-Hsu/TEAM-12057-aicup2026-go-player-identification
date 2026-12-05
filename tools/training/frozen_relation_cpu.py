"""Start CPU-only frozen-library relation training before importing PyTorch."""
import os
import sys

if 'torch' in sys.modules:raise RuntimeError('Start this CPU launcher in a fresh Python process')
os.environ['CUDA_VISIBLE_DEVICES']='-1'

from .frozen_relation import main

if __name__=='__main__':main(device='cpu')
