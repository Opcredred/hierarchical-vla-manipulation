"""Model code (Python 3.8 compatible; used for training on Windows and evaluation in WSL).

text.py      frozen pretrained sentence encoder (all-MiniLM-L6-v2) with a string cache
vision.py    pretrained DINOv2 ViT with partial fine-tuning and token pooling
executor.py  low-level executor: images + proprio + sub-goal text -> action chunk + done
"""
