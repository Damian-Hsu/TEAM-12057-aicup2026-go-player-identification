"""Hide CUDA before importing the source mean trainer."""
import os

os.environ['CUDA_VISIBLE_DEVICES']='-1'

from .metric_encoder import main

if __name__=='__main__':main(default_device='cpu')
