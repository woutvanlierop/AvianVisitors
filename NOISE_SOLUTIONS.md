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

- **Saved clips and their spectrograms are cleaned** (`EXTRACTION_NOISE_FILTER=1`, or *Noise Filter for Extractions* in the advanced settings). Steady tones are located in each recording, tracked as they change, and subtracted, and everything below 180 Hz is removed. A call louder than the tone it crosses passes unchanged. On the mains-powered recordings this removes 6 to 7 dB of the noise above 180 Hz and most of the visible lines.
- **The live spectrogram is not filtered**, so it keeps showing what the microphone delivers.
- **BirdNET V3 no longer accepts species it has no location data for.** About 800 classes (Amazon river dolphin, narwhal, Pacific island endemics) were allowed everywhere. None of them is on the Belgian list.

The clip filter hides the interference; it does not make the microphone hear better. Faint birds under the buzz stay faint. The real fix is at the source.

## Fixing the source

In order of how well the evidence supports them:

1. **Break the power path.** A USB isolator between the Pi and the microphone, or a different and better power supply for the Pi. The near-clean 17 August recording points here.
2. **Keep the microphone cable away from power supplies and mains cables**, and use a shielded cable. Mains harmonics up to several kHz are typical of pickup from a switching supply.
3. **Find the 125 Hz source.** Unplug nearby supplies and chargers one at a time and watch whether the tones at about 1255 and 1380 Hz disappear from the report below.

## Measuring it

```bash
~/BirdNET-Pi/birdnet/bin/python3 ~/BirdNET-Pi/scripts/noise_report.py ~/BirdSongs/StreamData/*.wav
```

For each recording this prints the share of energy below 180 Hz, the number of steady tones and how many are mains harmonics, the strongest tones, and the noise level before and after the clip filter. Run it before and after a hardware change; fewer and weaker tones means the change worked. Recordings are deleted once analysed, so copy a few out of `StreamData` first if you want to compare later.

Reference values from this station:

| Recording | Steady tones | Strongest | Noise above 180 Hz |
|---|---|---|---|
| 12 July, mains | 83 and 91 | +24 and +28 dB | -70 dBFS |
| 17 August | 17 | +8 dB | -52 dBFS (wind or handling) |
| 29 November, mains | 53 | +25 dB | -65 dBFS |

## If odd detections remain

These were not tested here, but they are the settings that decide what gets through:

- `CONFIDENCE`: raise it to drop marginal detections.
- `SF_THRESH`: raise it to allow only species that are likely at your location and time of year.
- The exclude list, for a species that keeps being reported wrongly.
