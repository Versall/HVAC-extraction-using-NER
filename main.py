import sys
import torch
import pandas as pd
import numpy as np
import fitz
import pdfplumber
import transformers
import sklearn
import datasets
import evaluate
import seqeval
import accelerate
import cv2
import pytesseract
import pdf2image
import PIL
import matplotlib
import seaborn
import openpyxl
import streamlit

print("Python       :", sys.version)
print("PyTorch      :", torch.__version__)
print("Pandas       :", pd.__version__)
print("NumPy        :", np.__version__)
print("Transformers :", transformers.__version__)
print("Scikit-learn :", sklearn.__version__)
print("OpenCV       :", cv2.__version__)
print("CUDA         :", torch.cuda.is_available())

print("\nAll Python dependencies successfully imported.")