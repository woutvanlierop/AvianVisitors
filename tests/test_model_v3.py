import sys
import types
import unittest
import os
from datetime import datetime
from unittest.mock import Mock, patch

import numpy as np

from scripts.utils.analysis import filter_humans
from scripts.utils.helpers import V3_MODEL, V3_MODEL_FILE, get_language, v3_week
from scripts.utils.models import BirdNetV3, BirdNetV3Geo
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

    def test_geo_joins_by_id_and_preserves_uncovered_classes(self):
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
        result = geo.get_species_list_details(['First', 'Second', 'Sound'])
        self.assertEqual([label for _, label in result], ['Sound', 'First'])
        np.testing.assert_array_equal(geo._session.run.call_args.args[1]['location'], [[50, 5, 20]])

    def test_v3_human_label_is_filtered(self):
        settings = Settings.with_defaults()
        settings['MODEL'] = V3_MODEL
        with patch('scripts.utils.helpers._load_settings', return_value=settings):
            result = filter_humans([[('Homo sapiens', 0.9), ('Bird', 0.8)]])
        self.assertEqual(result, [[('Human_Human', 0.0)]])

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