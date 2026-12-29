# Plan: a voice from a face

**Current stage: 4, train the mapper. First try passed 2 of 3 checks; the scale-up is next.** Last updated 2026-12-29.

## Goal

A demo that takes recorded speech and re-speaks it in a new voice:

- **Zero-shot:** the voice is guessed from a face photo alone.
- **One-shot:** the voice comes from a face photo plus one short clip of the person.

It must run on free Colab or Kaggle GPUs, with no large model trained from scratch.

**What to expect:** a face says something about a voice, but not everything. Zero-shot aims for a voice that *suits* the face, not a copy of the person's real voice. One-shot should get much closer, because it hears the person.

## How it works

```
face photo -> CLIP (frozen) -> small mapper (the only part we train) -> voice vector
                                                                           |
recorded speech ------------------> Chatterbox (frozen) <------------------+
                                         |                  + real clip (one-shot only)
                                    new speech
```

## Decisions already made

| Decision | Reason |
|---|---|
| Voice model: Chatterbox | Best of the systems tested, and confirmed by listening |
| Face model: CLIP ViT-L/14 | Told people apart well (AUC 0.97). The repo's FaceNet was trained on VGGFace2, which overlaps our data |
| Data: VoxCeleb2, matched by speaker ID | Passed 5 of 6 checks on 50 people |
| Train only the mapper | Fits a free GPU |
| The old FVMVC code stays as it is | New work goes in new files |

## Stages

Each stage has to pass before the next one starts.

| # | Stage | Output | GPU time | Status |
|---|---|---|---|---|
| 1 | Choose the voice model | `01_backbone_test.ipynb` | - | Done |
| 2 | Check the data on 50 people | `02_data_check.ipynb` | - | Done |
| 3 | Prepare 1,100 people | `03_prepare_data.ipynb`, cached vectors | 53 minutes | Done |
| 4 | Train the mapper | `04_train_mapper.ipynb`, mapper weights | none, 5 minutes on CPU | **2 of 3 passed, scale-up next** |
| 5 | Test the voices | `05_test_voices.ipynb`, results table | about 1 hour (guess) | |
| 6 | Build the demo | `app.py`, `06_demo.ipynb` | - | |
| 7 | Finish | README, results, limits | - | |

### Stage 3: prepare the data

- 1,100 people, half men and half women: **800 to train, 100 to tune, 200 to test**. No person appears in two groups.
- The 50 people already looked at can only go in the training group.
- Up to 6 face clips and 10 voice clips per person, from as many different recordings as possible.
- Drop side-on, blurry and tiny faces, and voice clips that are too short or too quiet.
- Keep only the vectors, in private storage. Save progress in parts, so a Colab disconnect doesn't lose the run.

**Pass:** at least 95% of people keep 3 or more faces and 3 or more voice clips, the voice AUC is at least 0.90, and no person is in two groups.

### Stage 4: train the mapper

- A small network from CLIP face vector to Chatterbox's 192-number voice vector.
- Loss: be close to the person's real voice, and closer to it than to other people's voices.
- At most 12 settings, compared on the 100 tuning people. The best one is run with 3 random seeds.
- The 200 test people are used **once**, after the settings are fixed.

Compared against a random voice, the average voice, and the average voice for that gender. The last one matters most: beating it shows the mapper learned more than gender.

**Pass**, on the 200 test people:

| Check | Pass mark |
|---|---|
| Closer to the real voice than the average for that gender | 95% range of the gain is above 0 |
| Picks the right voice out of two of the same gender (chance is 50%) | 95% range is above 50% |
| Voices differ from face to face | At least half the spread of real voices |

**If it fails:** scale up once, to about 5,000 people (roughly 5 hours of GPU time, split over sessions), keeping the same 200 test people. This second look at them will be reported. If it still fails, go on to the demo, but describe zero-shot only by what passed, for example "a voice matching the apparent gender".

### Stage 5: test the voices

- Generate speech for 50 of the test people, both zero-shot and one-shot, and for the comparison voices.
- One-shot is tested with 2, 5 and 10 second clips, with and without the face. **If the face adds nothing, we say so, and one-shot uses the clip alone.**
- Repeat zero-shot on about 100 people from TalkVid, a separate dataset, to check that it isn't only working on VoxCeleb.

| Check | Pass mark |
|---|---|
| Words still understandable (word error rate) | 6% or lower |
| Zero-shot closer to the real voice than the average for that gender | 95% range of the gain is above 0 |
| One-shot closer to the real voice than zero-shot | 95% range of the gain is above 0 |
| Sounds natural to you, listening blind | At least 8 of 10 clips |

**If it fails:** a zero-shot similarity failure follows the stage 4 fallback. For an understanding or naturalness failure, fix the audio handling once and retest. The voice model does not change.

### Stage 6: build the demo

- A Gradio page: add a photo, record or upload speech, optionally add a short clip, and press Generate.
- It reports clearly when there is no face, more than one face, or a clip that is too short.
- Chatterbox's audio watermark stays on. Uploads are not kept. Users confirm they have permission to use the photo and voice.
- It runs from Colab with a temporary link.

**Pass:** it works from a fresh Colab session, both modes run on 5 photos not used before, and a 10 second clip takes under 30 seconds.

### Stage 7: finish

README with setup steps, the results table including anything that failed, the limits, and the licences of the data and models.

## What is needed from you

| When | What |
|---|---|
| Before sharing anything | Official VoxCeleb access: https://cn01.mmai.io/keyreq/voxceleb |
| Stage 3 | Allow Colab to save the vectors to your Google Drive |
| Stage 5 | About 10 minutes of blind listening |
| Stage 6 | A few photos and clips of people who agreed to be used |

## Rules for sticking to the plan

1. One stage at a time, in order.
2. Pass marks are not changed after seeing results. A miss is reported as a miss.
3. Nothing is tuned on the test people.
4. New ideas go under "Later", not into the current stage.
5. Any change to this plan needs your OK and a line in the change log.
6. No paid compute. Kaggle is the backup if Colab runs out.
7. Faces, audio and vectors of real people stay private.

## Later, not now

Typed text instead of recorded speech, Urdu and other languages, permanent hosting, fine-tuning Chatterbox itself.

## Results so far

**Stage 1**, 20 speakers and 40 conversions per system. Closeness: 0% is a stranger, 100% is another clip of the same person.

| System | Closeness | Right person out of 20 | Word error rate |
|---|---|---|---|
| Chatterbox with a real clip | 77% | 100% | 3.7% |
| Chatterbox, voice vector only | 55% | 90% | 3.7% |
| FreeVC | 36% | 65% | 3.2% |
| OpenVoice V2 | 35% | 45% | 3.7% |

The 55% was reached with vectors from *real* voices, so zero-shot will probably land below it. The weak spot was turning high voices into low ones (60% right person).

**Stage 2**, 50 people. Passed: usable faces 100%, usable voices 100%, voice AUC 0.96, face AUC 0.97, face and gender label agreement 100%. Missed: pitch and gender label agreement, 84% against 85%. A follow-up added afterwards found that the voice vectors matched the label for all 50.

**Stage 3**, 1,100 people. All four checks passed.

| Check | Result | Pass mark |
|---|---|---|
| People with 3+ good faces | 100% | 95% |
| People with 3+ good voice clips | 100% | 95% |
| Voices tell people apart across recordings (AUC) | 0.969 | 0.90 |
| People in more than one group | 0 | 0 |

- Saved: 6,599 face vectors and 10,834 voice vectors (30 MB), in `MyDrive/face_voice/stage3`. No images or audio.
- Every person has at least 5 faces and 4 voice clips. Groups are 800 / 100 / 200, half men and half women.
- One pair, `id01178` (tuning) and `id02948` (training), looks and sounds alike and could be one person under two IDs. Neither is a test person, so both were kept.
- The video files don't say which recording a clip came from, so faces are spread across each person's clips but not confirmed to be from different recordings.

**Stage 4, first try**, 800 training people, scored once on the 200 test people. Two checks passed and one failed, so the stage has not passed.

| Check | Result | Pass mark | |
|---|---|---|---|
| Closer to the real voice than the average for that gender | +0.023 (95% range +0.018 to +0.028) | above 0 | Pass |
| Right voice out of two of the same gender | 66.8% (64.5% to 69.1%) | above 50% | Pass |
| Spread compared with real voices | 0.12 | 0.50 | **Fail** |

- Similarity to the real voice: random voice 0.411, average voice 0.644, average for that gender 0.705, mapper 0.728, one real clip 0.774.
- All three seeds agree (matching 66.8% to 67.7%, spread 0.12 to 0.14), and men and women score about the same.
- None of the 12 settings got above a spread of 0.20 on the tuning people. Chosen: two-layer network, no "closer than other people" loss, strong regularisation.
- Follow-up on the tuning people only, added after seeing the result:

| Training people | Gain | Right voice out of two | Spread |
|---|---|---|---|
| 100 | 0.002 | 57% | 0.06 |
| 200 | 0.007 | 60% | 0.10 |
| 400 | 0.015 | 63% | 0.11 |
| 800 | 0.022 | 66% | 0.12 |

- So more people still helps the first two checks, but spread rises slowly. Pushing the voices further from the average reaches the spread mark, but at 800 people it makes them worse than the gender average (spread 0.57, gain -0.030).

## Change log

- 2026-12-29: stage 4 scale-up adds a "stretch" setting, which pushes each voice further from the average voice for its gender. Approved after the first try missed the spread mark. It is chosen on the tuning people, the limit of 12 settings still applies, and the pass marks and the 200 test people stay the same. This will be the second and last look at the test people.
- 2026-12-29: plan written. The test group is 200 people rather than the 100 suggested earlier, because 100 is too few to detect a small effect reliably.
