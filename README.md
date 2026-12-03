<div align="center">

# C2C

### Cough to COVID-19 Detection in BHI 2023 Data Challenge

[![arXiv](https://img.shields.io/badge/arXiv-2311.00364-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2311.00364)
[![IEEE BHI 2023](https://img.shields.io/badge/IEEE_BHI-2023-4b44ce.svg)](https://arxiv.org/abs/2311.00364)
[![1st Place](https://img.shields.io/badge/🏆_Data_Challenge-1st_Place-f2b01e.svg)](https://arxiv.org/abs/2311.00364)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)

**Woo-Jin Chung, Miseul Kim, Hong-Goo Kang**<br>
Team Audio Alchemists

</div>

This repo is the official PyTorch implementation of **["C2C: Cough to COVID-19 Detection in BHI 2023 Data Challenge"](https://arxiv.org/abs/2311.00364)**, the 🏆 **1st place** winning paper of the **IEEE BHI 2023 COVID-19 Sensor Informatics Data Challenge**.

> [!NOTE]
> The model is built on a pre-trained **wav2vec 2.0** encoder loaded through `fairseq`.
> Set the wav2vec 2.0 checkpoint path in `train.py`, and the json / metadata paths in `dataset.py`, before training.

## 🛠️ Dependencies

```bash
pip install torch torchaudio fairseq librosa soundfile numpy pandas scikit-learn pkbar
```

## 📂 Data Preparation

**1. Split each recording into individual coughs**

```bash
python pre_processing.py --input_dir /path/to/challenge/audio --save_dir /path/to/save/cough/segments
```

**2. Build the json file lists**

```bash
python make_dataset_json.py /path/to/train/cough/segments > /path/to/json/train_cough.json
python make_dataset_json.py /path/to/test/cough/segments  > /path/to/json/test_cough.json
```

## 🚀 Training

```bash
python train.py --checkpoint_path /path/to/save/checkpoint --config config.json
```

## 📁 Repository Structure

| File | Description |
|---|---|
| `model.py` | wav2vec 2.0–based cough classifier |
| `pre_processing.py` | Energy-based cough segmentation |
| `make_dataset_json.py` | Builds the json file lists for the dataset |
| `dataset.py`, `augment.py` | Data loading and augmentation |
| `train.py`, `scheduler.py` | Training script and LR scheduler |
| `config.json` | Training configuration |

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@article{chung2023c2c,
  author={Woo-Jin Chung and Miseul Kim and Hong-Goo Kang},
  title={{C2C: Cough to COVID-19 Detection in BHI 2023 Data Challenge}},
  journal={arXiv preprint arXiv:2311.00364},
  year={2023}
}
```
