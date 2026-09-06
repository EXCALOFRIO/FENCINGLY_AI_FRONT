from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from fencingly_v2 import clip_quality as CQ, training_recipe as R, colab_workflow as CW, dataset as D

try:
    import optuna
except ImportError:  # la busqueda de hiperparametros es opcional; entrenar no la necesita.
    optuna = None

from portable_colab_fixtures import sample


def two_light_sample(name, split='val', y=0, audio=False):
    value = sample(name, split=split, y=y)
    value['lights'][-4:, :2] = 1
    value['row'].update(n_valid_lights=2, first_light='left', dt_ms=20.0,
                        touch_lights={'red_L': .4, 'green_R': .42, 'white_L': None, 'white_R': None})
    value['meta']['n_valid_lights'] = 2
    if audio:
        value['audio'] = np.tile(np.arange(7, dtype=np.float32), (len(value['lights']), 1))
        value['meta']['has_audio'] = True
    return value


class SignalQualityTests(unittest.TestCase):
    def test_inconsistent_light_metadata_is_blocking_not_an_assumed_right_signal(self):
        base = {'status': 'ok', 'weapon': 'foil', 'touch': 'right', 'flag': 'ok', 'n_valid_lights': 1}
        cases = [dict(base, touch_lights={}), dict(base, touch_lights={'red_L': .1, 'green_R': .2}),
                 dict(base, n_valid_lights=1.5, touch_lights={'green_R': .2}),
                 dict(base, n_valid_lights=True, touch_lights={'green_R': .2}),
                 dict(base, touch_lights={'green_R': False}), dict(base, touch_lights=['green_R'])]
        for row in cases:
            with self.subTest(row=row):
                result = CQ.label_checks(row)
                self.assertTrue(set(result['label_issues']) & CQ.BLOCKING)
                score, flags = CQ.quality_score({**row, **result, 'f0': 0, 'f1': 30, 'fps': 30, 'coverage_L': 1, 'coverage_R': 1})
                self.assertEqual(score, 0)

    def test_first_light_is_not_priority_for_two_light_reference(self):
        row = two_light_sample('right-wins', y=1)['row']
        result = CQ.label_checks(row)
        self.assertNotIn('label_1light_mismatch', result['label_issues'])
        self.assertFalse(set(result['label_issues']) & CQ.BLOCKING)
        self.assertEqual(result['lit_side'], 'both')

    def test_white_light_is_not_a_second_valid_light(self):
        row = {'status': 'ok', 'weapon': 'foil', 'touch': 'right', 'flag': 'ok', 'n_valid_lights': 1,
               'touch_lights': {'red_L': None, 'green_R': .2, 'white_L': .1, 'white_R': None}}
        result = CQ.label_checks(row)
        self.assertFalse(set(result['label_issues']) & CQ.BLOCKING)
        self.assertEqual(result['lit_side'], 'right')
        self.assertTrue(result['white_L'])


class SignalExperimentTests(unittest.TestCase):
    def test_opt_in_recipe_keeps_legacy_recipe_identity_fields_unchanged(self):
        legacy = asdict(R.TrainingRecipe())
        self.assertNotIn('validation_focus', legacy)
        config = R.SignalTrainingRecipe()
        self.assertEqual(config.validation_focus, 'two_valid_lights')
        self.assertEqual(config.trials, 0)
        self.assertEqual(config.p_timewarp, 0)
        self.assertEqual(R.recipe_from_dict(asdict(config)), config)
        self.assertEqual(R.recipe_from_dict(legacy), R.TrainingRecipe())
        for values in ({'validation_focus': 'test'}, {'augmentation_profile': 'mixup'}, {'search_augmentation': 1}, {'experiment_schema': True}):
            with self.subTest(values=values), self.assertRaises(CW.WorkflowError):
                R.SignalTrainingRecipe(**values)

    def test_two_light_selection_filters_validation_only_and_never_silently_falls_back(self):
        training = [sample('tr0', y=0), two_light_sample('tr1', split='train', y=1)]
        validation = [sample('va0', split='val'), two_light_sample('va1', y=1)]
        calls = []
        def fit(train, val, **kwargs):
            calls.append((train, val, kwargs))
            return 'fixture', [{'val_loss': .4}], 'normalizer'
        recipe = R.SignalTrainingRecipe(augmentation_profile='flip')
        _, runtime = R._train_with_budget(training, validation, recipe, device='cpu', train_fn=fit)
        self.assertIs(calls[0][0], training)
        self.assertEqual([item['row']['clip_id'] for item in calls[0][1]], ['va1'])
        self.assertEqual(calls[0][2]['cfg'].p_flip, .5)
        self.assertEqual(calls[0][2]['cfg'].p_camera, 0)
        self.assertEqual(runtime['validation_focus'], 'two_valid_lights')
        with self.assertRaisesRegex(CW.WorkflowError, 'two.valid.light|two-light'):
            R._train_with_budget(training, [validation[0]], recipe, device='cpu', train_fn=fit)
        self.assertEqual(len(calls), 1)

    def test_signal_inventory_exposes_missing_audio_and_no_hard_test_cases(self):
        training = [sample('tr0'), two_light_sample('tr1', split='train', y=1)]
        validation = [sample('va0', split='val'), two_light_sample('va1')]
        test = [sample('te0', split='test'), sample('te1', split='test', y=1)]
        report = R.validate_training_inputs(training, validation, test, R.SignalTrainingRecipe(portable=False))
        self.assertEqual(report['signals']['test']['light_groups']['two_valid_lights'], 0)
        self.assertEqual(report['signals']['train']['audio_groups']['absent'], 2)
        self.assertIn('test_has_no_two_valid_lights', report['signal_warnings'])
        self.assertIn('training_has_no_usable_audio_values', report['signal_warnings'])

    def test_single_light_reference_conflict_is_not_relabelled_or_used(self):
        training = [sample('conflict', y=0), sample('ok', y=1)]
        training[0]['row']['touch_lights'] = {'red_L': None, 'green_R': .4}
        with self.assertRaisesRegex(CW.WorkflowError, 'signal|light'):
            R.validate_training_inputs(training, [two_light_sample('va')], [sample('te', split='test')], R.SignalTrainingRecipe(portable=False))
        self.assertEqual(training[0]['y'], 0)

    def test_none_flip_and_conservative_profiles_keep_audio_lights_and_targets_coherent(self):
        for profile in ('none', 'flip', 'conservative'):
            config = R.SignalTrainingRecipe(augmentation_profile=profile)
            for seed in range(8):
                value = two_light_sample(f'{profile}-{seed}', split='train', y=1, audio=True)
                value['light_observed'][:3, 0] = False
                value['audio'][:, 0] = np.arange(len(value['audio']))
                before = value['audio'].copy()
                data = D.to_feature_data(value, cfg=R.recipe_augmentation(config), rng=np.random.default_rng(seed), y=value['y'])
                flipped = bool(data['augmentation'].get('flip'))
                self.assertEqual(data['y'], int(not value['y']) if flipped else value['y'])
                self.assertNotIn('speed', data['augmentation'])
                np.testing.assert_array_equal(value['audio'], before)
                audio_index = data['names'].index('audio_hf_db')
                mask = data['feature_mask'][:, audio_index]
                indices = np.rint(data['source_frame_index'][mask]).astype(int)
                np.testing.assert_allclose(data['X'][mask, audio_index], before[indices, 0])
                self.assertEqual(len(data['names']), 78)

    def test_completed_experimental_recipe_restores_its_explicit_scope(self):
        config = R.SignalTrainingRecipe(trials=1, validation_focus='two_valid_lights', augmentation_profile='none')
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, 'training_state.json').write_text(json.dumps({'recipe': asdict(config), 'state': 'fitting', 'next_epoch': 2}), encoding='utf-8')
            restored, info = R.restored_recipe(folder, R.TrainingRecipe())
        self.assertEqual(restored, config)
        self.assertEqual(info['next_epoch'], 2)


class SignalSeparationTests(unittest.TestCase):
    def test_unknown_is_not_zero_lights_and_finite_silence_is_not_missing_audio(self):
        from fencingly_v2 import signal_evidence as S
        value = sample('audio')
        value['audio'] = np.zeros((len(value['lights']), 7), np.float32)
        value['row']['n_valid_lights'] = None
        result = S.describe_signals(value)
        self.assertEqual(result['light']['group'], 'unknown')
        self.assertEqual(result['audio_group'], 'usable_values')
        value['row'].update(n_valid_lights=0, touch_lights={})
        self.assertEqual(S.describe_signals(value)['light']['group'], 'no_valid_lights')
        value['audio'][:] = np.nan
        self.assertEqual(S.describe_signals(value)['audio_group'], 'present_unusable')
        value['audio'] = None
        self.assertEqual(S.describe_signals(value)['audio_group'], 'absent')

    def test_one_observed_light_baseline_requires_observability_of_both_valid_channels(self):
        value = sample('right', y=1)
        self.assertEqual(R._baselines([value], 0)['one_observed_light'][0].argmax(), 1)
        value['light_observed'][:, 0] = False
        self.assertTrue(np.isnan(R._baselines([value], 0)['one_observed_light']).all())

    def test_aggregate_accuracy_cannot_replace_the_hard_stratum(self):
        from types import SimpleNamespace
        from fencingly_v2 import train as TR, feature_contract as FC
        values = [sample(f'easy{i}', split='test', y=i % 2) for i in range(18)] + [two_light_sample('hard0', split='test'), two_light_sample('hard1', split='test', y=1, audio=True)]
        probabilities = np.array([[.99, .01] if value['y'] == 0 else [.01, .99] for value in values])
        probabilities[-2:] = probabilities[-2:, ::-1]
        with patch.object(FC, 'resolve_contract', return_value={'temporal': {'T_max': 24}}), patch.object(TR, 'SeqData', return_value=SimpleNamespace(cache={})), patch.object(TR, 'predict', return_value=probabilities):
            result = R.grouped_evaluation(SimpleNamespace(normalizer=None), values, train_majority=0)
        self.assertAlmostEqual(result['overall']['accuracy'], .9)
        self.assertEqual(result['signal_strata']['one_valid_light']['accuracy'], 1)
        self.assertEqual(result['signal_strata']['two_valid_lights']['accuracy'], 0)
        self.assertEqual(result['signal_strata']['two_valid_lights']['n'], 2)
        self.assertEqual(result['audio_strata']['usable_values']['n'], 1)

    @unittest.skipIf(optuna is None, "optuna solo hace falta para la busqueda de hiperparametros")
    def test_hpo_selection_uses_the_declared_validation_focus(self):
        from types import SimpleNamespace
        from fencingly_v2 import train as TR
        train = [sample('tr0'), two_light_sample('tr1', split='train', y=1)]
        val = [sample(f'va{i}', split='val', y=i % 2) for i in range(18)] + [two_light_sample('hard0'), two_light_sample('hard1', y=1)]
        selections = {}
        for focus in ('all', 'two_valid_lights'):
            calls = []
            def fit(training, validation, **kwargs):
                candidate = len(calls)
                calls.append(kwargs)
                loss = np.mean([(.01 if value['row']['n_valid_lights'] == 1 else 2.0) if candidate == 0 else (.4 if value['row']['n_valid_lights'] == 1 else .2) for value in validation])
                return SimpleNamespace(train_info={'optimizer_updates': 0}), [{'val_loss': float(loss)}], None
            config = R.SignalTrainingRecipe(validation_focus=focus, trials=2, trial_epochs=1, patience=1)
            with tempfile.TemporaryDirectory() as directory, patch.object(TR, 'train_model', side_effect=fit):
                result = R.search_small(train, val, config, directory)
            selections[focus] = result['selected_trial']
            self.assertEqual(result['validation_focus'], focus)
            self.assertFalse(result['test_used_for_selection'])
            self.assertIn('augmentation_profile', result['selected_parameters'])
            self.assertIn('weight_decay', result['selected_parameters'])
            self.assertIn('label_smoothing', result['selected_parameters'])
            self.assertEqual(len(calls), 2)
        self.assertEqual(selections, {'all': 0, 'two_valid_lights': 1})


class SignalInferenceTests(unittest.TestCase):
    def test_right_only_signal_is_not_overruled_by_left_motion_hypothesis(self):
        from fencingly_v2 import infer as I
        value = sample('one-right', y=1)
        value['lights'][-5:, 2] = 1
        onset = value['meta']['t_touch_s']
        prepared = {'sample': value, 'coverage': [1., 1.], 'frames': [], 'lights': {'n_valid_lights': 1,
                    'touch_lights': {'red_L': None, 'green_R': onset, 'white_L': onset - .03},
                    't_touch_s': onset, 'first_light': 'right', 'quality_flags': []}}
        with patch.object(I, 'process_new_clip', return_value=prepared), patch.object(I, 'model_probs', side_effect=AssertionError('One light must not use ML')), patch.object(I, '_foil_rules', return_value={'decision': 'left', 'confidence': .9}):
            result = I.judge('controlled.mp4', object(), object(), weapon='foil')
        self.assertEqual(result['decision'], 'derecha')
        self.assertIsNone(result['p_right'])
        self.assertEqual(result['diagnostics']['decision_source'], 'detected_single_valid_light')
        self.assertTrue(result['diagnostics']['rules_signal_disagreement'])

    def test_two_lights_do_not_award_the_first_light_automatically(self):
        from fencingly_v2 import infer as I, feature_contract as FC
        value = two_light_sample('two-right', y=1)
        onset = value['meta']['t_touch_s']
        prepared = {'sample': value, 'coverage': [1., 1.], 'frames': [], 'lights': {'n_valid_lights': 2,
                    'touch_lights': {'red_L': onset, 'green_R': onset + .03}, 't_touch_s': onset,
                    'first_light': 'left', 'quality_flags': []}}
        contract = {'weapon': 'foil', 'temporal': {'T_max': 135}, 'feature_schema_version': 4, 'training_intent': 'post_touch_winner'}
        with patch.object(I, 'process_new_clip', return_value=prepared), patch.object(I, 'model_probs', return_value=(np.array([.1, .9]), np.ones(24) / 24, [])), patch.object(FC, 'resolve_contract', return_value=contract), patch.object(FC, 'resolve_temperature', return_value=1.), patch.object(I, '_foil_rules', return_value={}):
            result = I.judge('controlled.mp4', object(), object(), weapon='foil')
        self.assertEqual(result['decision'], 'derecha')
        self.assertEqual(result['diagnostics']['decision_source'], 'two_light_model_hypothesis')
        self.assertAlmostEqual(result['p_right'], .9)


if __name__ == '__main__':
    unittest.main()
