import sys
import types
import unittest
import os
import sqlite3
import tempfile
from contextlib import closing
from datetime import datetime
from unittest.mock import Mock, patch

import numpy as np

from scripts.utils.analysis import analyzeAudioData, filter_humans, run_analysis, splitSignal
from scripts.utils.helpers import V3_MODEL, V3_MODEL_FILE, canonical_species_name, get_language, v3_week
from scripts.utils.models import BirdNetV3, BirdNetV3Geo
from scripts.utils.db import migrate_detection_names
from scripts import recover_history
from tests.helpers import Settings


class TestBirdNetV3(unittest.TestCase):
    def test_predict_uses_probability_output_and_32khz_audio(self):
        session = Mock()
        session.get_inputs.return_value = [types.SimpleNamespace(name='audio')]
        session.run.return_value = [np.array([[0.2, 0.8]], dtype=np.float32)]
        runtime = types.SimpleNamespace(InferenceSession=Mock(return_value=session))
        with patch.dict(sys.modules, {'onnxruntime': runtime}), patch(
            'scripts.utils.models.get_model_labels', return_value=['First bird', 'Second bird']
        ):
            model = BirdNetV3(1.0)
            result = model.predict(np.ones(96000))

        self.assertEqual(model.sample_rate, 32000)
        self.assertEqual(os.path.basename(runtime.InferenceSession.call_args.args[0]), V3_MODEL_FILE)
        self.assertEqual(V3_MODEL_FILE, 'BirdNET+_V3.0_Global_12K_FP16_pruned.onnx')
        self.assertEqual(result[0][0], 'Second bird')
        self.assertAlmostEqual(result[0][1], 0.8)
        output_names, inputs = session.run.call_args.args
        self.assertEqual(output_names, ['predictions'])
        self.assertEqual(inputs['audio'].shape, (1, 96000))

    def test_silence_is_not_inferred(self):
        session = Mock()
        session.get_inputs.return_value = [types.SimpleNamespace(name='audio')]
        runtime = types.SimpleNamespace(InferenceSession=Mock(return_value=session))
        with patch.dict(sys.modules, {'onnxruntime': runtime}), patch(
            'scripts.utils.models.get_model_labels', return_value=['Bird']
        ):
            model = BirdNetV3(1.0)
            self.assertEqual(model.predict(np.zeros(96000)), [('Bird', 0.0)])
        session.run.assert_not_called()

    def test_sensitivity_scales_probabilities_without_second_sigmoid(self):
        session = Mock()
        session.get_inputs.return_value = [types.SimpleNamespace(name='audio')]
        session.run.return_value = [np.array([[0.8]], dtype=np.float32)]
        runtime = types.SimpleNamespace(InferenceSession=Mock(return_value=session))
        with patch.dict(sys.modules, {'onnxruntime': runtime}), patch(
            'scripts.utils.models.get_model_labels', return_value=['Bird']
        ):
            model = BirdNetV3(1.5)
            result = model.predict(np.ones(96000))
        self.assertAlmostEqual(result[0][1], 2 / 3, places=5)

    def test_v3_language_prefers_translation_then_existing_then_english(self):
        settings = Settings.with_defaults()
        settings['MODEL'] = V3_MODEL
        rows = [
            {'scientific_name': 'Pica pica', 'common_name_nl': 'Ekster', 'common_name': 'Magpie'},
            {'scientific_name': 'New bird', 'common_name_nl': '', 'common_name': 'New Bird'},
        ]
        with patch('scripts.utils.helpers._load_settings', return_value=settings), patch(
            'scripts.utils.helpers.get_v3_labels', return_value=rows
        ):
            names = get_language('nl')
        self.assertEqual(names['Pica pica'], 'Ekster')
        self.assertEqual(names['New bird'], 'New Bird')

    def test_geo_joins_by_id_and_excludes_uncovered_classes(self):
        geo = BirdNetV3Geo.__new__(BirdNetV3Geo)
        geo._threshold = 0.1
        geo._ids = ['second', 'first']
        geo._labels = [
            {'birdnet_id': 'first'}, {'birdnet_id': 'second'}, {'birdnet_id': 'uncovered'}
        ]
        geo._session = Mock()
        geo._session.get_inputs.return_value = [types.SimpleNamespace(name='location')]
        geo._session.run.return_value = [np.array([[0.01, 0.9]], dtype=np.float32)]
        geo.set_meta_data(50.0, 5.0, 20)
        result = geo.get_species_list_details(['First', 'Second', 'Uncovered'])
        self.assertEqual([label for _, label in result], ['First'])
        np.testing.assert_array_equal(geo._session.run.call_args.args[1]['location'], [[50, 5, 20]])

    def test_v3_human_label_is_filtered(self):
        settings = Settings.with_defaults()
        settings['MODEL'] = V3_MODEL
        with patch('scripts.utils.helpers._load_settings', return_value=settings):
            result = filter_humans([[('Homo sapiens', 0.9), ('Bird', 0.8)]])
        self.assertEqual(result, [[('Human_Human', 0.0)]])

    def test_non_animal_labels_are_removed_after_privacy_check(self):
        settings = Settings.with_defaults()
        settings['MODEL'] = V3_MODEL
        labels = [{'scientific_name': 'Music', 'taxon_group': 'Music'},
                  {'scientific_name': 'Siren', 'taxon_group': 'Anthropogenic'},
                  {'scientific_name': 'Bird', 'taxon_group': 'Aves'}]
        predictions = [[('Music', 0.99), ('Siren', 0.98), ('Bird', 0.9)],
                       [('Music', 0.99), ('Homo sapiens', 0.8), ('Bird', 0.7)]]
        with patch('scripts.utils.helpers._load_settings', return_value=settings), patch(
            'scripts.utils.helpers.get_v3_labels', return_value=labels
        ):
            result = filter_humans(predictions)
        self.assertEqual(result, [[('Human_Human', 0.0)], [('Human_Human', 0.0)]])
        with patch('scripts.utils.helpers._load_settings', return_value=settings), patch(
            'scripts.utils.helpers.get_v3_labels', return_value=labels
        ):
            result = filter_humans([predictions[0]])
        self.assertEqual(result, [[('Bird', 0.9)]])

    def test_v3_privacy_threshold_uses_the_v3_class_count(self):
        settings = Settings.with_defaults()
        settings['MODEL'] = V3_MODEL
        settings['PRIVACY_THRESHOLD'] = 1
        prediction = [('Bird ' + str(index), 0.9) for index in range(100)]
        prediction.append(('Homo sapiens', 0.1))
        prediction.extend([('Bird ' + str(index), 0.0) for index in range(101, 11000)])
        with patch('scripts.utils.helpers._load_settings', return_value=settings):
            result = filter_humans([prediction])
        self.assertEqual(result, [[('Human_Human', 0.0)]])

    def test_v3_week_uses_four_weeks_per_month(self):
        self.assertEqual(v3_week(datetime(2026, 1, 31)), 4)
        self.assertEqual(v3_week(datetime(2026, 2, 1)), 5)
        self.assertEqual(v3_week(datetime(2026, 12, 31)), 48)

    def test_jackdaw_names_share_existing_identity(self):
        self.assertEqual(canonical_species_name('Coloeus monedula'), 'Corvus monedula')
        self.assertEqual(canonical_species_name('Corvus monedula'), 'Corvus monedula')
        self.assertEqual(canonical_species_name('Coloeus dauuricus'), 'Coloeus dauuricus')

    def test_wren_names_share_existing_identity(self):
        self.assertEqual(canonical_species_name('Nannus troglodytes'), 'Troglodytes troglodytes')
        self.assertEqual(canonical_species_name('Troglodytes troglodytes'), 'Troglodytes troglodytes')
        self.assertEqual(canonical_species_name('Nannus hiemalis'), 'Nannus hiemalis')

    def test_jackdaw_detection_matches_old_range_and_list_names(self):
        settings = Settings.with_defaults()
        settings['MODEL'] = V3_MODEL
        file = types.SimpleNamespace(file_name='test.wav', file_date=datetime(2026, 5, 1))
        with patch('scripts.utils.helpers._load_settings', return_value=settings), patch(
            'scripts.utils.analysis.loadCustomSpeciesList', side_effect=[['Corvus monedula'], [], []]
        ), patch('scripts.utils.analysis.load_global_model', return_value=types.SimpleNamespace(
            sample_rate=32000, chunk_duration=3
        )), patch('scripts.utils.analysis.get_language', return_value={'Corvus monedula': 'Kauw'}), patch(
            'scripts.utils.analysis.readAudioData', return_value=([], [])
        ), patch('scripts.utils.analysis.analyzeAudioData', return_value=(
            {'0;3': [('Coloeus monedula', 0.9)]}, ['Corvus monedula']
        )):
            detections = run_analysis(file)
        self.assertEqual([(item.scientific_name, item.common_name) for item in detections],
                         [('Corvus monedula', 'Kauw')])

    def test_wren_detection_matches_old_range_and_list_names(self):
        settings = Settings.with_defaults()
        settings['MODEL'] = V3_MODEL
        file = types.SimpleNamespace(file_name='test.wav', file_date=datetime(2026, 5, 1))
        with patch('scripts.utils.helpers._load_settings', return_value=settings), patch(
            'scripts.utils.analysis.loadCustomSpeciesList', side_effect=[['Troglodytes troglodytes'], [], []]
        ), patch('scripts.utils.analysis.load_global_model', return_value=types.SimpleNamespace(
            sample_rate=32000, chunk_duration=3
        )), patch('scripts.utils.analysis.get_language', return_value={'Troglodytes troglodytes': 'Winterkoning'}), patch(
            'scripts.utils.analysis.readAudioData', return_value=([], [])
        ), patch('scripts.utils.analysis.analyzeAudioData', return_value=(
            {'0;3': [('Nannus troglodytes', 0.9)]}, ['Troglodytes troglodytes']
        )):
            detections = run_analysis(file)
        self.assertEqual([(item.scientific_name, item.common_name) for item in detections],
                         [('Troglodytes troglodytes', 'Winterkoning')])

    def analyze(self, sig, score, model=V3_MODEL):
        """Run analyzeAudioData on sig with a model that scores 'Bird' as score(chunk) at 10 samples per second."""
        settings = Settings.with_defaults()
        settings['MODEL'] = model
        fake = types.SimpleNamespace(sample_rate=10, chunk_duration=3, set_meta_data=Mock(), get_species_list=Mock(
            return_value=[]), predict=Mock(side_effect=lambda chunk: [('Bird', score(chunk)), ('Other', 0.1)]))
        with patch('scripts.utils.helpers._load_settings', return_value=settings), patch(
            'scripts.utils.helpers.get_v3_labels', return_value=[]
        ), patch('scripts.utils.analysis.load_global_model', return_value=fake):
            labeled, _ = analyzeAudioData(sig, splitSignal(sig, 10, 0.0), 0.0, 50.0, 5.0, 20)
        return [dict(entries).get('Bird') for entries in labeled.values()], fake.predict.call_count

    def test_detection_that_depends_on_the_exact_window_is_dropped(self):
        sig = np.zeros(90)
        sig[30] = 1.0

        def framing_artifact(chunk):
            return 0.9 if chunk[0] == 1.0 else 0.0
        scores, calls = self.analyze(sig, framing_artifact)
        self.assertEqual(scores, [0.0, None, 0.0])
        # three chunks, and both shifted windows for the one chunk with a candidate
        self.assertEqual(calls, 5)

        scores, calls = self.analyze(sig, framing_artifact, model='BirdNET_GLOBAL_6K_V2.4_Model_FP16')
        self.assertEqual((scores, calls), ([0.0, 0.9, 0.0], 3))

    def test_call_is_confirmed_anywhere_in_the_recording(self):
        def call_in_window(chunk):
            return 0.9 if chunk.max() == 1.0 else 0.0
        # middle of a chunk, and the first and last sample of the recording where only silence lies beyond
        for position, expected in ((45, [0.0, 0.9, 0.0]), (0, [0.9, 0.0, 0.0]), (89, [0.0, 0.0, 0.9])):
            sig = np.zeros(90)
            sig[position] = 1.0
            scores, _ = self.analyze(sig, call_in_window)
            self.assertEqual(scores, expected, position)

    def test_weaker_score_in_shifted_window_still_confirms(self):
        sig = np.zeros(90)
        sig[30] = 1.0

        def score(chunk):
            return 0.9 if chunk[0] == 1.0 else 0.5 if chunk.max() == 1.0 else 0.0
        self.assertEqual(self.analyze(sig, score)[0], [0.0, 0.9, 0.0])

    def test_existing_detections_are_merged_and_non_animals_archived_once(self):
        with tempfile.TemporaryDirectory() as directory:
            database = os.path.join(directory, 'birds.db')
            with closing(sqlite3.connect(database)) as con, con:
                con.execute('CREATE TABLE detections (Sci_Name TEXT, Com_Name TEXT, File_Name TEXT)')
                con.executemany('INSERT INTO detections VALUES (?, ?, ?)', [
                    ('Corvus monedula', 'Kauw', 'old.wav'),
                    ('Coloeus monedula', 'Kauw', 'new.wav'),
                    ('Troglodytes troglodytes', 'Winterkoning', 'old-wren.wav'),
                    ('Nannus troglodytes', 'Winterkoning', 'new-wren.wav'),
                    ('Siren', 'Siren', 'siren.wav'),
                    ('Pica pica', 'Ekster', 'magpie.wav'),
                ])
            with patch('scripts.utils.db.DB_PATH', database), patch(
                'scripts.utils.db.MODEL_PATH', directory
            ), patch('scripts.utils.db.V3_LABELS', 'labels.csv'), patch(
                'scripts.utils.db.get_v3_non_animal_names', return_value={'Siren'}
            ):
                open(os.path.join(directory, 'labels.csv'), 'w').close()
                migrate_detection_names()
                migrate_detection_names()
            with closing(sqlite3.connect(database)) as con:
                rows = con.execute('SELECT Sci_Name, File_Name FROM detections ORDER BY File_Name').fetchall()
                archived = con.execute('SELECT Sci_Name, File_Name FROM excluded_non_animal_detections').fetchall()
            self.assertEqual(rows, [('Pica pica', 'magpie.wav'), ('Troglodytes troglodytes', 'new-wren.wav'),
                                    ('Corvus monedula', 'new.wav'), ('Troglodytes troglodytes', 'old-wren.wav'),
                                    ('Corvus monedula', 'old.wav')])
            self.assertEqual(archived, [('Siren', 'siren.wav')])

    def test_recovery_skips_non_animal_and_normalizes_jackdaw(self):
        with tempfile.TemporaryDirectory() as directory:
            database = os.path.join(directory, 'birds.db')
            with closing(sqlite3.connect(database)) as con, con:
                con.execute('CREATE TABLE detections (Date, Time, Sci_Name, Com_Name, Confidence, Lat, Lon, '
                            'Cutoff, Week, Sens, Overlap, File_Name)')
            open(os.path.join(directory, 'labels.csv'), 'w').close()
            detections = [
                {'date': '2026-05-01', 'time': '10:00:00', 'common_name': 'Kauw', 'file_name': 'jackdaw.wav'},
                {'date': '2026-05-01', 'time': '10:01:00', 'common_name': 'Siren', 'file_name': 'siren.wav'},
            ]
            with patch.object(recover_history, 'DB_PATH', database), patch.object(
                recover_history, 'MODEL_PATH', directory
            ), patch.object(recover_history, 'V3_LABELS', 'labels.csv'), patch.object(
                recover_history, 'get_v3_non_animal_names', return_value={'Siren'}
            ), patch.object(recover_history, 'extract_scientific_name', side_effect=['Coloeus monedula', 'Siren']):
                recover_history.recover_database(detections)
            with closing(sqlite3.connect(database)) as con:
                rows = con.execute('SELECT Sci_Name, File_Name FROM detections').fetchall()
            self.assertEqual(rows, [('Corvus monedula', 'jackdaw.wav')])