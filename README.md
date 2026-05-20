# Face-Voice Conversion

Zero-shot voice conversion driven by a **face image**. Given a source speech utterance and a target person's face, the model synthesizes the source's spoken content rendered in a voice that matches the target face — without ever hearing the target speaker.

Based on the ACM MM 2023 paper [*Face-Driven Zero-Shot Voice Conversion with Memory-based Face-Voice Alignment*](https://arxiv.org/pdf/2309.09470), using [VQMIVC](https://github.com/Wendison/VQMIVC) as the content/F0 backbone and [ParallelWaveGAN](https://github.com/kan-bayashi/ParallelWaveGAN) as the mel-spectrogram vocoder.

![pipeline](image.jpg)

## What's in this repo

```
.
├── configs/zero_shot_facevc.ini   # main experiment config (paths, model dims, losses, optim)
├── Experiment/                    # training / inference loops, dispatched via the EXPERIMENTS registry
├── models/
│   ├── face_encoder.py            # face embedding encoders (MLP / self-attention)
│   ├── speech_encoder.py          # speech embedding encoder
│   ├── facevoice_encoder.py       # memory-network face <-> voice alignment
│   ├── vqmivc_encoder.py          # VQ-VAE content encoder + CPC + log-F0 encoder
│   ├── vqmivc_decoder.py          # autoregressive mel decoder
│   └── vqmivc_mi_estimators.py    # CLUB mutual-information minimizers
├── src/                           # dataset, logger, warmup scheduler
├── Tools/preprocess/              # LRS3 video -> wav, mel, log-F0, face & speaker embeddings
├── run_shell/                     # convenience scripts: train.sh, inference.sh
├── output/                        # demo waveform + Kaldi feats
├── train.py                       # entry point: loads config, runs experiment.run_experiment()
├── inference.py                   # entry point: runs experiment.run_inference()
└── inference1.ipynb               # exploratory inference notebook
```

The pipeline at a glance: a pretrained VQMIVC encoder gives speaker-independent **content** + **log-F0** features from the source speech; a learnable **memory bank** is addressed by a face embedding to recall a target-speaker embedding; the VQMIVC decoder generates the target mel from `(content, lf0, face-recalled spk emb)`; ParallelWaveGAN turns the mel into a waveform.

![mel](loggmel1.jpg)

## Setup

```bash
# Python 3.8+ recommended
pip install torch torchaudio numpy scipy soundfile resampy pyworld \
            kaldiio matplotlib tqdm tensorboardX
pip install parallel-wavegan   # vocoder
```
## [Presentation link](https://docs.google.com/presentation/d/1OuF48EmuTnH8mHO2nMa9b_Z6TnsJ7QxGctC-rOO6LPg/edit?usp=sharing)
## How to run

### 1. Preprocess data
Put the LRS3 corpus under `Dataset/LRS3/` (path set in `configs/zero_shot_facevc.ini`), then:

```bash
python Tools/preprocess/extract_wav_from_video.py   # video -> wav
python Tools/preprocess/extract_wav_feature.py      # wav -> mel + log-F0
python Tools/preprocess/extract_face_feature.py     # face embeddings
python Tools/preprocess/extract_spk_emb.py          # speaker embeddings
```

### 2. Train
Download the pretrained VQMIVC checkpoint from the [VQMIVC release](https://drive.google.com/drive/folders/1u8xAJdJEQ3MKfTDSks1xFkTcR2CXdfAd?usp=sharing) and place it under `pretrained/` so the path matches `pretrain_model_path` in `configs/zero_shot_facevc.ini`. Then:

```bash
./run_shell/train.sh
```

### 3. Inference
Preprocess your source/target samples the same way (the demo IDs are in `test_src_speakers.txt` and `test_tar_speakers.txt`), download the pretrained FVMVC checkpoint from [here](https://drive.google.com/file/d/1jgTCIa-78SRm6J3uxaah6DdQe4frtUeX/view?usp=drive_link), and run:

```bash
./run_shell/inference.sh
```

A reference demo output is included at `output/demo_gen.wav`. You can also explore inference interactively in `inference1.ipynb`.



