# Audio noise: diagnosis and what to do about it

## What the noise is

Measured on four raw recordings and five saved clips from this station (July to November 2026):

- **It is electrical interference, not hiss.** Each mains-powered recording carries 53 to 91 steady, narrow tones above 180 Hz, up to 28 dB above the noise around them. Together they sound like a buzz or static.
- **Most tones are mains harmonics.** They sit on (mostly odd) multiples of the grid frequency, which measured between 49.94 and 50.05 Hz, and reach 6.5 kHz in July and about 3.4 kHz in November. That is the range birds sing in.
- **A second family is not mains.** Tones spaced about 125 Hz apart drift between 124.6 and 125.8 Hz from one recording to the next, so they come from something with its own oscillator, such as a switching power supply.
- **The tones change strength in steps** during a recording, a few times per 15 seconds.
- **80 to 99% of the energy is below 180 Hz**: rumble and the mains fundamental.
- **The 17 August recording is almost clean**: 17 weak tones, none more than 8 dB above the noise. If that was the power bank test, it confirms the interference arrives through the power path.

Two things that are not the problem:

- Recording level. Peaks are only -20 to -40 dBFS, but both BirdNET models gave the same scores at any gain.
- Stereo. Both channels are identical, so the microphone is mono.

One thing worth checking separately: no recording contains anything above roughly 7 to 8 kHz. The capture path may really run at 16 kHz and be upsampled to 48 kHz, which would hide high-pitched species. Compare `cat /proc/asound/card*/stream0` with `pactl list sources | grep -i 'sample spec'`.

## What filtering does to detection

Tested with the real models on these recordings, and on a public soundscape mixed with the station noise:

| Audio given to BirdNET | V3 | V2.4 |
|---|---|---|
| Fixed notches every 50 Hz up to 2 kHz (previous code) | Recall 71% instead of 82% at 5 dB signal-to-noise; four times as many noise-only windows scoring 0.25 or more | A real blackbird dropped from 0.80 to 0.03 |
| 180 Hz high-pass only | No consistent change in recall | Recall 33% instead of 60% |
| Adaptive tone removal | No gain in recall, more noise-only windows scoring 0.25 or more | No gain |
| Unfiltered | Reference | Reference |

The notch comb removed 5 to 13 dB of everything between 1 and 2 kHz, missed every tone above 2 kHz, and could not follow tones that drift. The high-pass hurts V2.4 because that model scales each 3 second chunk to its own peak.

**So BirdNET now analyses the unfiltered recording.** No filter made detection better.

## What the software does now

- **Nothing is filtered.** BirdNET analyses the recording as recorded, and the saved clips and spectrograms are cut from it unchanged.
- **BirdNET V3 no longer accepts species it has no location data for.** About 800 classes (Amazon river dolphin, narwhal, Pacific island endemics) were allowed everywhere. None of them is on the Belgian list.
- **Every detection is confirmed in a moved window, with every model.** See the next section.

A noise filter for the saved clips and their spectrograms was added in late November 2026 and removed again in December. It subtracted the steady tones and everything below 180 Hz, which took 6 to 7 dB of the noise above 180 Hz out of the clips, but it changed nothing about what BirdNET detects.

The real fix is at the source.

## False detections

Nine wrong detections from 30 November (three barn owls and a night heron in daylight, three ravens, a hooded crow, a house cricket; confidence 0.70 to 0.88) were analysed with both models:

- **They are not caused by the buzz.** Every clip contains a real sound, and V3 gives the same wrong species on the cleaned clip. Filtering the audio cannot remove them.
- **Four of the nine depend on the exact 3 second window.** Moved half a second, the score collapses (0.69 to 0.05, 0.71 to 0.17). Real birds keep their score: 139 of 139 real detections stayed above 0.7 times the threshold in a moved window.
- **The other five are stable mistakes.** The model keeps calling the sound a barn owl or a raven wherever the window is, and V2.4 agrees on the barn owls. The hooded crow is a real crow that V3 scores about equally as hooded and carrion crow.

What was tried and does not separate wrong from real detections: the confidence value, the score of the human, music and vehicle classes, agreement with V2.4, and the half-silent last chunk of each recording.

So every detection is checked again in a window half a second earlier and half a second later, and kept only if the species reaches 0.7 times `CONFIDENCE` in one of them. Dropped detections are logged as `Not confirmed when the window is moved`. The check was added for V3 on 30 November, removed on 16 December, and put back the same day for all models.

What it costs, as measured:

| | V3 | V2.4 |
|---|---|---|
| Real detections kept | 139 of 139 | 15 of 17 |
| Wrong detections dropped | 5 of 10 | 1 of 3 |

- **V2.4 loses some real birds.** Its scores change much more when the window moves. A real blackbird from this station scored 0.80, then 0.01 and 0.31 in the moved windows, and is dropped. The V2.4 numbers are from a small sample, and its three wrong detections came from a public soundscape mixed with station noise, not from the station itself.
- **Extra model runs.** One for most detections, two for those that are dropped. On recordings full of birds that was about 40% more for V3, so check that the analysis log does not report a growing backlog.
- **Stable mistakes pass.** To relax or tighten the check, change `CONFIRM_SCORE_FRACTION` in `scripts/utils/analysis.py`.

For the stable mistakes, the tools are per species:

- **The exclude list** (*Tools*, *Excluded Species List*) is the precise one. Hooded crow and house cricket are on neither `model/leuven-birds.txt` nor `model/be-birds.txt`.
- **`SF_THRESH`** only helps for species the location model finds unlikely. At Leuven in late November it rates hooded crow 0.21 and house cricket 0.15, so 0.25 removes both while keeping the 30 common local birds that were checked, but it also drops 54 of the 231 species of the Leuven list that are allowed at 0.03. It cannot remove raven (0.89) or barn owl (0.88), which rate like blackcap and tawny owl.
- **`CONFIDENCE`** does not help here: the wrong detections scored as high as the real ones.

## Fixing the source

In order of how well the evidence supports them:

1. **Break the power path.** A USB isolator between the Pi and the microphone, or a different and better power supply for the Pi. The near-clean 17 August recording points here.
2. **Keep the microphone cable away from power supplies and mains cables**, and use a shielded cable. Mains harmonics up to several kHz are typical of pickup from a switching supply.
3. **Find the 125 Hz source.** Unplug nearby supplies and chargers one at a time and watch whether the tones at about 1255 and 1380 Hz disappear from the report below.

## Measuring it

```bash
~/BirdNET-Pi/birdnet/bin/python3 ~/BirdNET-Pi/scripts/noise_report.py ~/BirdSongs/StreamData/*.wav
```

For each recording this prints the share of energy below 180 Hz, the number of steady tones and how many are mains harmonics, the strongest tones, and the noise level above 180 Hz. Run it before and after a hardware change; fewer and weaker tones means the change worked. Recordings are deleted once analysed, so copy a few out of `StreamData` first if you want to compare later.

Reference values from this station:

| Recording | Steady tones | Strongest | Noise above 180 Hz |
|---|---|---|---|
| 12 July, mains | 83 and 91 | +24 and +28 dB | -70 dBFS |
| 17 August | 17 | +8 dB | -52 dBFS (wind or handling) |
| 29 November, mains | 53 | +25 dB | -65 dBFS |
