# Train a small lip reader yourself

This folder trains a model from zero on the [GRID corpus](https://zenodo.org/records/3625687) (CC BY 4.0) with PyTorch: 3D convolutions,
a 2-layer two-way LSTM and CTC loss. It is separate from the main app, which uses much larger pretrained models. Use it to learn how
lip reading is trained, or as a starting point for your own data.

- **Fair test:** no person is ever in two groups. Some people are for training, others pick the best epoch (`val`), and others are used
  once at the end (`test`).
- **Repeatable:** fixed random seeds, one settings file (`config.py`), and a checkpoint after every epoch.
- **Training extras:** learning-rate warm-up and slow-down, early stopping (`--patience`), and TensorBoard logs in `runs/<name>/tensorboard`.

## Easiest way: Kaggle

Upload `kaggle_lip_reading.ipynb`, turn on GPU T4 x2 and Internet, and run all cells.

## On your own computer (NVIDIA GPU strongly advised)

```bash
cd training
pip install torch mediapipe matplotlib tensorboard
python preprocess.py --preset starter --delete-zips
python train.py --preset starter
python evaluate.py --name starter
tensorboard --logdir runs
```

## Results

<!-- results -->
Not trained yet. `python evaluate.py` replaces this line with the real numbers.
<!-- /results -->
