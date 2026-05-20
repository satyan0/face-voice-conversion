# Face-Voice Conversion

Zero-shot voice conversion driven by a **face image**. Given a source speech utterance and a target person's face, the model synthesizes the source's spoken content rendered in a voice that matches the target face — without ever hearing the target speaker.

This implementation is based on the ACM MM 2023 paper [*Face-Driven Zero-Shot Voice Conversion with Memory-based Face-Voice Alignment*](https://arxiv.org/pdf/2309.09470) (Sheng et al., 2023), with the [VQMIVC](https://github.com/Wendison/VQMIVC) backbone for content/F0 disentanglement and [ParallelWaveGAN](https://github.com/kan-bayashi/ParallelWaveGAN) as the mel-spectrogram vocoder.

![pipeline](image.jpg)

---

## How it works

1. **Content / F0 disentanglement** — a pretrained VQMIVC encoder produces speaker-independent content codes and log-F0 features from the source mel-spectrogram.
2. **Face-voice memory alignment** — a learnable memory bank stores `slot_size` voice prototypes. A face embedding addresses this memory via cosine similarity and recalls a target-speaker embedding. The corresponding speech-side memory is jointly trained so face-recalled and speech-recalled embeddings agree.
3. **Mixed supervision** — during training the decoder is exposed to both the ground-truth speaker embedding and the face-recalled pseudo embedding, mitigating train/inference mismatch.
4. **Synthesis** — the VQMIVC autoregressive decoder generates the target mel-spectrogram from `(content, log-F0, face-recalled speaker embedding)`, which ParallelWaveGAN converts to a waveform.

---

## Repository layout

```
.
├── configs/                 # experiment .ini files
│   └── zero_shot_facevc.ini
├── Experiment/              # training / inference loops dispatched via EXPERIMENTS registry
│   ├── experiment_memory_vqmivc_pretrain_pseudo.py
│   └── experiment_tools.py
├── models/                  # neural network modules
│   ├── face_encoder.py            # MLP / self-attention encoders over face embeddings
│   ├── speech_encoder.py          # speech embedding encoder
│   ├── facevoice_encoder.py       # memory-network face <-> voice alignment
│   ├── vqmivc_encoder.py          # VQ-VAE content encoder + CPC loss + lf0 encoder
│   ├── vqmivc_decoder.py          # autoregressive mel decoder
│   ├── vqmivc_mi_estimators.py    # CLUB mutual-information minimizers
│   └── basic_layers.py
├── src/
│   ├── dataset.py           # FaceSpeech_dataset
│   ├── logger.py
│   └── scheduler.py         # WarmupScheduler
├── Tools/
│   ├── preprocess/          # LRS3 video → wav, mel, log-F0, face & speaker embeddings
│   ├── modify_config.py
│   └── lrs3_speakers.txt
├── run_shell/
│   ├── train.sh
│   └── inference.sh
├── output/                  # demo artifacts (kept in repo)
├── train.py                 # entry point — loads config and runs experiment.run_experiment()
├── inference.py             # entry point — runs experiment.run_inference()
├── inference1.ipynb         # exploratory inference notebook
├── test_src_speakers.txt
└── test_tar_speakers.txt
```

> **Note.** The original [VQMIVC](https://github.com/Wendison/VQMIVC) repository is *not* vendored here. Install it (or use its pretrained weights, see below) when you need to retrain the content backbone from scratch. The mel-spectrogram example produced by this system looks like:
>
> ![mel](loggmel1.jpg)

---

## Setup

```bash
# Python 3.8+ recommended
pip install torch torchaudio numpy scipy soundfile resampy pyworld \
            kaldiio matplotlib tqdm tensorboardX
```

Install the vocoder separately:

```bash
pip install parallel-wavegan   # https://github.com/kan-bayashi/ParallelWaveGAN
```

---

## Data preparation

The model is trained on the [LRS3](https://www.robots.ox.ac.uk/~vgg/data/lip_reading/lrs3.html) corpus.

```bash
# 1. extract wav from LRS3 video
python Tools/preprocess/extract_wav_from_video.py

# 2. extract mel + log-F0 from wav
python Tools/preprocess/extract_wav_feature.py

# 3. extract face embeddings
python Tools/preprocess/extract_face_feature.py

# 4. extract speaker embeddings
python Tools/preprocess/extract_spk_emb.py
```

Place LRS3 under `Dataset/LRS3/` (the path is set in `configs/zero_shot_facevc.ini`).

---

## Training

1. Download the pretrained VQMIVC checkpoint from the [original VQMIVC release](https://drive.google.com/drive/folders/1u8xAJdJEQ3MKfTDSks1xFkTcR2CXdfAd?usp=sharing) and place it in `pretrained/`. The path must match `pretrain_model_path` in the config.
2. Adjust `configs/zero_shot_facevc.ini` (GPU, batch size, paths, loss weights).
3. Launch training:

```bash
./run_shell/train.sh
```

Key hyper-parameters (in `configs/zero_shot_facevc.ini`):

| Group | Setting | Default |
|---|---|---|
| memory | `slot_size` × `slot_channel_size` | 96 × 256 |
| losses | `lambda_spk_emb_recall` / `lambda_address_recall` / `lambda_diff_rec` | 1 / 10 / 0.2 |
| MI | `mi_weight`, `mi_iters` | 0.01, 5 |
| optim | warmup 10 ep, max LR 2.5e-4, milestones 800/1200/1600 | |

---

## Inference

1. Preprocess source and target samples as in *Data preparation*. The sample IDs used in the demo live in `test_src_speakers.txt` and `test_tar_speakers.txt`.
2. Download the pretrained FVMVC checkpoint from the [release linked in the paper](https://drive.google.com/file/d/1jgTCIa-78SRm6J3uxaah6DdQe4frtUeX/view?usp=drive_link).
3. Run:

```bash
./run_shell/inference.sh
```

A demo waveform (`output/demo_gen.wav`) and Kaldi-formatted features (`output/feats.Urdu12.{ark,scp}`) are included for reference.

You can also explore inference interactively in `inference1.ipynb`.

---

## Citation

If you use this code, please cite the original paper:

```bibtex
@inproceedings{sheng2023facedriven,
  author    = {Sheng, Zheng-Yan and Ai, Yang and Chen, Yan-Nian and Ling, Zhen-Hua},
  title     = {Face-Driven Zero-Shot Voice Conversion with Memory-Based Face-Voice Alignment},
  booktitle = {Proceedings of the 31st ACM International Conference on Multimedia},
  year      = {2023},
  pages     = {8443--8452},
  doi       = {10.1145/3581783.3613825}
}
```

## Acknowledgements

- Voice conversion backbone: [VQMIVC](https://github.com/Wendison/VQMIVC)
- Vocoder: [ParallelWaveGAN](https://github.com/kan-bayashi/ParallelWaveGAN)
- Original reference implementation by the paper authors (demo & weights linked above).
