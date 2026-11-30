import logging
import os
import time

import librosa
import numpy as np

from .classes import Detection, ParseFileName
from .helpers import get_settings, get_language, get_v3_non_animal_names, canonical_species_name, V3_MODEL, v3_week
from .models import get_model

log = logging.getLogger(__name__)

MODEL = None

# A detection is confirmed when the species still reaches this fraction of CONFIDENCE in a window
# moved this many seconds earlier or later.
CONFIRM_SHIFT_SECONDS = 0.5
CONFIRM_SCORE_FRACTION = 0.7


def loadCustomSpeciesList(path):
    species_list = []
    if os.path.isfile(path):
        with open(path, 'r') as csfile:
            species_list = [canonical_species_name(line.strip().split('_')[0]) for line in csfile.readlines()]

    return species_list


def splitSignal(sig, rate, overlap, seconds=3.0, minlen=1.5):
    # Split signal with overlap
    sig_splits = []
    for i in range(0, len(sig), int((seconds - overlap) * rate)):
        split = sig[i:i + int(seconds * rate)]

        # End of signal?
        if len(split) < int(minlen * rate):
            break

        # Signal chunk too short? Fill with zeros.
        if len(split) < int(rate * seconds):
            temp = np.zeros((int(rate * seconds)))
            temp[:len(split)] = split
            split = temp

        sig_splits.append(split)

    return sig_splits


def readAudioData(path, overlap, sample_rate, chunk_duration):
    log.info('READING AUDIO DATA...')

    # Open file with librosa (uses ffmpeg or libav)
    # The signal is analysed unfiltered on purpose, see utils/audio_filter.py.
    sig, rate = librosa.load(path, sr=sample_rate, mono=True, res_type='kaiser_fast')

    # Split audio into chunks
    chunks = splitSignal(sig, rate, overlap, seconds=chunk_duration)

    log.info('READING DONE! READ %d CHUNKS.', len(chunks))

    return sig, chunks


def shiftedChunk(sig, start, shift, length):
    """Return length samples of sig beginning at start + shift; outside the recording is silence."""
    begin = start + shift
    chunk = np.zeros(length)
    part = sig[max(begin, 0):max(begin + length, 0)]
    offset = max(-begin, 0)
    chunk[offset:offset + len(part)] = part
    return chunk


def confirmDetections(model, sig, start, prediction, threshold):
    """
    Remove detections from the prediction of the chunk at sample start that do not survive moving the window.

    A call keeps its score when the window moves half a second, because it is still inside the window in at
    least one direction. A score that depends on the exact framing collapses; on this station that separated
    false detections from real ones for BirdNET V3.
    """
    unconfirmed = {name: score for name, score in prediction if score >= threshold}
    length = int(model.chunk_duration * model.sample_rate)
    shift = int(CONFIRM_SHIFT_SECONDS * model.sample_rate)

    for direction in (-shift, shift):
        if not unconfirmed:
            break
        scores = dict(model.predict(shiftedChunk(sig, start, direction, length)))
        unconfirmed = {name: score for name, score in unconfirmed.items()
                       if scores.get(name, 0.0) < CONFIRM_SCORE_FRACTION * threshold}

    for name, score in unconfirmed.items():
        log.info('Not confirmed when the window is moved %.1f s, dropped: %s %.2f', CONFIRM_SHIFT_SECONDS, name, score)
    return [entry for entry in prediction if entry[0] not in unconfirmed]


def analyzeAudioData(sig, chunks, overlap, lat, lon, week):
    detections = []
    conf = get_settings()
    model = load_global_model()

    start = time.time()
    log.info('ANALYZING AUDIO...')

    model.set_meta_data(lat, lon, week)
    predicted_species_list = [canonical_species_name(name) for name in model.get_species_list()]

    # Parse every chunk
    for chunk in chunks:
        p = model.predict(chunk)
        log.debug("PPPPP: %s", p)
        detections.append(p)

    labeled = {}
    pred_start = 0.0
    step = int((model.chunk_duration - overlap) * model.sample_rate)
    for index, p in enumerate(filter_humans(detections)):
        # Measured for V3 only; the same check cost V2.4 real detections.
        if conf['MODEL'] == V3_MODEL:
            p = confirmDetections(model, sig, index * step, p, conf.getfloat('CONFIDENCE'))

        # Save timestamp and result
        pred_end = pred_start + model.chunk_duration
        labeled[str(pred_start) + ';' + str(pred_end)] = p

        pred_start = pred_end - overlap

    log.info('DONE! Time %.2f SECONDS', time.time() - start)
    return labeled, predicted_species_list


def filter_humans(predictions):
    conf = get_settings()
    priv_thresh = conf.getfloat('PRIVACY_THRESHOLD')
    human_cutoff = max(10, int(6000 * priv_thresh / 100.0))
    log.debug("HUMAN-CUTOFF AT: %d", human_cutoff)
    try:
        if conf.getint('EXTRACTION_LENGTH') > 9:
            log.warning("EXTRACTION_LENGTH is set to %d. Privacy filter might miss human sound, "
                        "if you care about privacy, set EXTRACTION_LENGTH to below 9 or leave empty.", conf.getint('EXTRACTION_LENGTH'))
    except ValueError:
        pass

    # mask for humans
    human_mask = [False] * len(predictions)
    for i, prediction in enumerate(predictions):
        if conf['MODEL'] == V3_MODEL:
            human_cutoff = max(10, int(len(prediction) * priv_thresh / 100.0))
        for p in prediction[:human_cutoff]:
            if 'Human' in p[0] or p[0] == 'Homo sapiens':
                human_mask[i] = True
                break

    # mask for predictions that have a human neighbour
    human_neighbour_mask = [False] * len(predictions)
    for i, _ in enumerate(human_mask):
        if i != 0 and human_mask[i - 1]:
            human_neighbour_mask[i] = True
        if i != len(human_mask) - 1 and human_mask[i + 1]:
            human_neighbour_mask[i] = True

    non_animal = set()
    if conf['MODEL'] == V3_MODEL:
        non_animal = get_v3_non_animal_names()
    clean_detections = []
    for prediction, human, has_human_neighbour in zip(predictions, human_mask, human_neighbour_mask):
        if human or has_human_neighbour:
            log.debug('Overwriting prediction %s', prediction[0])
            prediction = [('Human_Human', 0.0)]
        else:
            prediction = [entry for entry in prediction if entry[0] not in non_animal][:10]
        clean_detections.append(prediction)

    return clean_detections


def load_global_model():
    global MODEL
    if MODEL is None:
        log.info('LOADING MODEL...')
        MODEL = get_model()
        log.info('LOADING DONE!')

    return MODEL


def run_analysis(file):
    include_list = loadCustomSpeciesList(os.path.expanduser("~/BirdNET-Pi/include_species_list.txt"))
    exclude_list = loadCustomSpeciesList(os.path.expanduser("~/BirdNET-Pi/exclude_species_list.txt"))
    whitelist_list = loadCustomSpeciesList(os.path.expanduser("~/BirdNET-Pi/whitelist_species_list.txt"))

    conf = get_settings()
    model = load_global_model()
    names = get_language(conf['DATABASE_LANG'])

    # Read audio data & handle errors
    try:
        sig, chunks = readAudioData(file.file_name, conf.getfloat('OVERLAP'), model.sample_rate, model.chunk_duration)
    except (NameError, TypeError) as e:
        log.error("Error with the following info: %s", e)
        return []

    # Process audio data and get detections
    week = v3_week(file.file_date) if conf['MODEL'] == V3_MODEL else file.week
    raw_detections, predicted_species_list = analyzeAudioData(sig, chunks, conf.getfloat('OVERLAP'),
                                                              conf.getfloat('LATITUDE'), conf.getfloat('LONGITUDE'), week)
    confident_detections = []
    for time_slot, entries in raw_detections.items():
        if not entries:
            continue
        sci_name, confidence = entries[0]
        log.info('%s-(%s_%s, %s)', time_slot, sci_name, names.get(sci_name, sci_name), confidence)
        for sci_name, confidence in entries:
            if confidence >= conf.getfloat('CONFIDENCE'):
                sci_name = canonical_species_name(sci_name)
                com_name = names.get(sci_name, sci_name)
                if sci_name not in include_list and len(include_list) != 0:
                    log.warning("Excluded as INCLUDE_LIST is active but this species is not in it: %s %s", sci_name, com_name)
                elif sci_name in exclude_list and len(exclude_list) != 0:
                    log.warning("Excluded as species in EXCLUDE_LIST: %s %s", sci_name, com_name)
                elif sci_name not in predicted_species_list and len(predicted_species_list) != 0 and sci_name not in whitelist_list:
                    log.warning("Excluded as below Species Occurrence Frequency Threshold: %s %s", sci_name, com_name)
                else:
                    d = Detection(
                        file.file_date,
                        time_slot.split(';')[0],
                        time_slot.split(';')[1],
                        sci_name,
                        com_name,
                        confidence,
                    )
                    confident_detections.append(d)
    return confident_detections


if __name__ == '__main__':
    conf = get_settings()
    model = conf['MODEL']
    test_files = ['../tests/testdata/2024-02-24-birdnet-16:19:37.wav']
    results = [{
        "BirdNET_6K_GLOBAL_MODEL": [
            {"confidence": 0.9894, 'sci_name': 'Pica pica'},
            {"confidence": 0.9779, 'sci_name': 'Pica pica'},
            {"confidence": 0.9943, 'sci_name': 'Pica pica'}],
        "BirdNET_GLOBAL_6K_V2.4_Model_FP16": [
            {"confidence": 0.912, 'sci_name': 'Pica pica'},
            {"confidence": 0.9316, 'sci_name': 'Pica pica'},
            {"confidence": 0.8857, 'sci_name': 'Pica pica'}],
        "Perch_v2": [
            {"confidence": 0.9641, 'sci_name': 'Pica pica'},
            {"confidence": 0.9609, 'sci_name': 'Pica pica'},
            {"confidence": 0.9468, 'sci_name': 'Pica pica'}],
        "BirdNET-Go_classifier_20250916": [
            {"confidence": 0.9123, 'sci_name': 'Pica pica'},
            {"confidence": 0.9317, 'sci_name': 'Pica pica'},
            {"confidence": 0.8861, 'sci_name': 'Pica pica'}],
    }]

    for sample, expected in zip(test_files, results):
        file = ParseFileName(os.path.expanduser(sample))
        detections = run_analysis(file)
        assert (len(detections) == len(expected[model]))
        for det, this_det in zip(detections, expected[model]):
            assert (det.confidence == this_det['confidence'])
            assert (det.scientific_name == this_det['sci_name'])
    print('ok')
