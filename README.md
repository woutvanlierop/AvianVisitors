# AvianVisitors

*A live bird collage from your window.*

See it running at [bird.onethreenine.net](https://bird.onethreenine.net).

<img alt="avianvisitors collage" src="docs/thumb.png" />

---

## BOM

| Qty | Description | Price | Link | Notes |
|-----|-------------|-------|------| ----- |
| 1 | Raspberry Pi (4B / 5 / 3A+ / Zero 2W) | ~$25-80 | [Amazon](https://amzn.to/43yLDZJ) | [See note for 512 MB Pis](https://github.com/mcguirepr89/BirdNET-Pi/wiki/RPi0W2-Installation-Guide) |
| 1 | Micro SD Card (≥32 GB) | ~$10 | [Amazon](https://amzn.to/4eGy7te) | |
| 1 | USB lavalier microphone | $16.95 | [Amazon](https://amzn.to/4vLSaMK) | |
| 1 | Pi power supply | ~$10 | - | |

Optional: a [Gemini API key](https://aistudio.google.com/apikey) to restyle illustrations, an [eBird API key](https://ebird.org/api/keygen) to filter species by region.

### Kits

I offer the bird mic and the wall frame as separate electronics kits. I put up a store for some of my open-source projects and will soon be able to offer kits cheaper than buying all the components individually, once I start buying in bulk.

- [Bird mic kit](https://theodore.net/store/avian-mic/)
- [Frame kit](https://theodore.net/store/avian-visitors/)

---

## 1. Flash the SD card

Use [Raspberry Pi Imager](https://www.raspberrypi.com/software/). Pick Raspberry Pi OS Lite (64-bit). In the customisation dialog set:

- Username
- WiFi SSID + password
- Hostname: `birdnet`
- Enable SSH with password auth

Plug the USB mic into the Pi. Place the capsule in a window or mount it outside. Boot.

---

## 2. Run the installer

Installer assumes passwordless sudo (Raspberry Pi OS Lite default - if you've tightened it, run `sudo raspi-config` -> *System Options* -> restore the default first).

```bash
ssh <your-username>@birdnet.local
curl -s https://raw.githubusercontent.com/woutvanlierop/AvianVisitors/avian-visitors/newinstaller.sh | bash
```

Clones this fork, installs BirdNET-Pi, symlinks the AvianVisitors overlay into the Caddy web root. Takes 20-40 minutes. Reboots when done.

Collage: `http://birdnet.local/`. Stock BirdNET-Pi UI: `http://birdnet.local/index.php`. The menu button in the top right opens an admin overlay with settings, system, log, and tool panels.

### Optional: BirdNET V3

On a 64-bit Pi, install the runtime and the official V3.0.1 pruned acoustic and geographic models:

```bash
~/BirdNET-Pi/birdnet/bin/python3 -m pip install 'onnxruntime>=1.20,<2' resampy
~/BirdNET-Pi/birdnet/bin/python3 ~/BirdNET-Pi/scripts/install_birdnet_v3.py
```

The pruned acoustic model is approximately 72 MB; allow at least 300 MB of free space for downloads and extracted models. It is smaller than the full model but may give different scores. Then select `BirdNET+_V3.0_Global_12K_FP16` in the BirdNET-Pi settings and update settings. V2.4 remains available. V3 is more computationally demanding; check the analysis service and tune the confidence threshold on your device. BirdWeather uploads are disabled for V3 until its API algorithm identifier is verified. Existing detections are not reanalyzed.

If V3 was already selected before updating, stop `birdnet_analysis`, run the installation commands above, then start `birdnet_analysis` again. The existing V3 setting now loads the pruned model. The previously downloaded full model remains on disk and is no longer used.

V3 non-animal sound classes are excluded from detections. When analysis starts, existing non-animal detections are moved to the `excluded_non_animal_detections` table in the database; their recording files are not deleted. Jackdaw detections using `Coloeus monedula` are grouped with existing `Corvus monedula` detections using the latter name for compatibility.

About 800 V3 classes are unknown to the geographic model (remote island endemics, marine mammals, tropical insects and frogs). They are treated as absent at your location instead of always allowed; add a species to the whitelist if you do want it detected.

Each V3 detection is checked again in a window half a second earlier and later, and dropped when the species does not come close to the confidence threshold in either. This removes false detections that depend on the exact 3 second window, at the cost of one or two extra model runs per detection. See [NOISE_SOLUTIONS.md](NOISE_SOLUTIONS.md#false-detections).

The V3 model weights are licensed under Apache 2.0 and accompanied by an [acceptable use policy](https://github.com/birdnet-team/birdnet-V3.0-dev/blob/main/ACCEPTABLE_USE.md). See the [official model release](https://zenodo.org/records/24362980) for details.

### Electrical noise

The clips and spectrograms saved with each detection are cleaned: rumble below 180 Hz and steady electrical tones (mains buzz, USB whine) are removed. Switch this off with *Noise Filter for Extractions* in the advanced settings (`EXTRACTION_NOISE_FILTER=0`). The audio BirdNET analyzes is never filtered, because filtering it lowered detection quality in tests, and the live spectrogram keeps showing the raw microphone signal.

To measure how much interference the microphone picks up, for example before and after a hardware change:

```bash
~/BirdNET-Pi/birdnet/bin/python3 ~/BirdNET-Pi/scripts/noise_report.py ~/BirdSongs/StreamData/*.wav
```

See [NOISE_SOLUTIONS.md](NOISE_SOLUTIONS.md) for how to read the report and what to do about the source.

---

## 3. (Optional) Restyle the illustrations

The repo ships with 498 bundled illustrations (249 species, perched + flight). To restyle them or generate a set for your own region:

```bash
pip install -r ~/BirdNET-Pi/avian/scripts/requirements.txt
export GEMINI_API_KEY='your-key'  # image generation requires billing enabled

# generate on a cream ground, cut the ground off, rebuild the collage masks
python3 ~/BirdNET-Pi/avian/scripts/pregen.py --labels ~/BirdNET-Pi/model/labels.txt --force
python3 ~/BirdNET-Pi/avian/scripts/cutout.py
python3 ~/BirdNET-Pi/avian/scripts/build_masks.py
```

Filter to your region with `--ebird-region US-CA` (needs `EBIRD_API_KEY`). The full pipeline, prompt, reference images, and per-species tuning live in [`avian/scripts/README.md`](avian/scripts/README.md). Style lives in [`prompt.template.md`](avian/scripts/prompt.template.md).

---

## 4. (Optional) Forward off your LAN

See [`avian/forwarding/`](avian/forwarding/) for three independent recipes:

- **Cloudflare Tunnel** for a public HTTPS URL.
- **Home Assistant REST sensor** that exposes the latest detection.
- **MQTT bridge** that publishes every new detection.

---

## Repo layout

```
avian/                  # everything we add to BirdNET-Pi
├── frontend/           # static HTML/JS/CSS for the collage
├── assets/             # 498 bundled illustrations + photo-cutout fallbacks
├── api/                # PHP shims served by BirdNET-Pi's PHP-FPM
├── scripts/            # generate -> cutout -> masks pipeline + prompt
└── forwarding/         # optional HA / MQTT / Cloudflare configs
frame/                  # optional e-ink wall display
```

Everything outside `avian/` and `frame/` is upstream BirdNET-Pi.

---

## Wall frame

An optional e-ink frame mirrors the last 24h of birds onto a panel by your window. Build it from [`frame/`](frame/README.md). It can run off your own BirdNET mic, or standalone from BirdWeather data for any ZIP code with no mic at all.

---

## License

CC-BY-NC-SA-4.0, inherited from [BirdNET-Pi](https://github.com/Nachtzuster/BirdNET-Pi/blob/main/LICENSE). Non-commercial use only. See the [BirdNET-Pi README](https://github.com/Nachtzuster/BirdNET-Pi/blob/main/README.md) for full Cornell attribution.

---

- [Fork this repository](https://github.com/Twarner491/AvianVisitors/fork)
- [Watch this repo](https://github.com/Twarner491/AvianVisitors/subscription)
- [Create issue](https://github.com/Twarner491/AvianVisitors/issues/new)
