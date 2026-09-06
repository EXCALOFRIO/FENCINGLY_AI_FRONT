from __future__ import annotations

import ast
import json
import math

import numpy as np

from .audio import N_AUDIO_FEATS

LIGHT_KEYS = ('red_L', 'green_R', 'white_L', 'white_R')
INVALID_LIGHT_ISSUES = {'light_count_invalid', 'light_onsets_invalid', 'light_count_mismatch'}
LIGHT_GROUPS = ('no_valid_lights', 'one_valid_light', 'two_valid_lights', 'unknown', 'invalid')
AUDIO_GROUPS = ('absent', 'usable_values', 'present_unusable', 'invalid_shape')


def _missing(value):
    return value is None or isinstance(value, str) and value.strip().lower() in ('', 'nan', 'none', 'null', '<na>') or isinstance(value, (float, np.floating)) and math.isnan(value)


def light_count(value):
    if _missing(value) or isinstance(value, (bool, np.bool_)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return int(number) if math.isfinite(number) and number.is_integer() and 0 <= number <= 2 else None


def light_metadata(row):
    raw_count = row.get('n_valid_lights')
    count = light_count(raw_count)
    issues = []
    if count is None:
        issues.append('light_count_unknown' if _missing(raw_count) else 'light_count_invalid')
    raw = row.get('touch_lights')
    onsets = raw
    if isinstance(raw, str) and not _missing(raw):
        try:
            onsets = json.loads(raw)
        except (ValueError, TypeError):
            try:
                onsets = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                onsets = raw
    if _missing(raw):
        onsets = None
        issues.append('light_onsets_unknown')
    elif not isinstance(onsets, dict):
        onsets = None
        issues.append('light_onsets_invalid')
    clean = {}
    if onsets is not None:
        for name in LIGHT_KEYS:
            value = onsets.get(name)
            if value is None:
                clean[name] = None
            elif isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not math.isfinite(value) or value < 0:
                clean[name] = None
                if 'light_onsets_invalid' not in issues:
                    issues.append('light_onsets_invalid')
            else:
                clean[name] = float(value)
    sides = [side for side, key in zip(('left', 'right'), LIGHT_KEYS[:2]) if clean.get(key) is not None]
    if count is not None and onsets is not None and 'light_onsets_invalid' not in issues and len(sides) != count:
        issues.append('light_count_mismatch')
    invalid = bool(INVALID_LIGHT_ISSUES.intersection(issues))
    group = 'invalid' if invalid else LIGHT_GROUPS[count] if count is not None else 'unknown'
    single = sides[0] if group == 'one_valid_light' and len(sides) == 1 else None
    return {'count': count, 'group': group, 'onsets': clean, 'valid_sides': sides, 'single_side': single,
            'onset_metadata_available': onsets is not None and 'light_onsets_invalid' not in issues,
            'issues': issues, 'invalid': invalid, 'scope': 'declared detector events, not independent apparatus or referee truth'}


def describe_signals(sample, row=None):
    source = dict(sample.get('meta') or {})
    source.update(sample.get('row') or {})
    if row is not None:
        source.update(row)
    lights = light_metadata(source)
    y = sample.get('y', source.get('y'))
    target = int(y) if isinstance(y, (int, np.integer)) and not isinstance(y, (bool, np.bool_)) and y in (0, 1) else None
    single_target = {'left': 0, 'right': 1}.get(lights['single_side'])
    conflict = target is not None and single_target is not None and target != single_target
    audio = sample.get('audio')
    audio_group, finite_cells, total_cells = 'absent', 0, 0
    if audio is not None:
        values = np.asarray(audio)
        expected_rows = len(sample.get('lights', sample.get('poses', [])))
        if values.ndim != 2 or values.shape != (expected_rows, N_AUDIO_FEATS):
            audio_group = 'invalid_shape'
        else:
            total_cells = int(values.size)
            try:
                finite_cells = int(np.isfinite(values).sum())
                audio_group = 'usable_values' if finite_cells else 'present_unusable'
            except TypeError:
                audio_group = 'invalid_shape'
    observed = sample.get('light_observed')
    if observed is None:
        observed = (sample.get('time_reliability') or {}).get('light_observed')
    values = np.asarray(sample.get('lights', []))
    observed_cells, active_sides = None, []
    if values.ndim == 2 and values.shape[1] == 4 and np.shape(observed) == values.shape and np.isin(observed, (0, 1)).all():
        mask = np.asarray(observed, bool)[:, :2]
        observed_cells = int(mask.sum())
        active = ((values[:, :2] > .5) & mask).any(0)
        active_sides = [side for side, known in zip(('left', 'right'), active) if known]
    return {'clip_id': source.get('clip_id'), 'light': lights, 'audio_group': audio_group,
            'audio_finite_cells': finite_cells, 'audio_total_cells': total_cells, 'target': target,
            'single_light_reference_conflict': conflict, 'observed_valid_light_cells': observed_cells,
            'observed_active_sides_anywhere': active_sides,
            'scope': 'modality availability and declared signal consistency; any-window activity is not a count of current-event onsets'}


def signal_inventory(samples):
    lights = dict.fromkeys(LIGHT_GROUPS, 0)
    audio = dict.fromkeys(AUDIO_GROUPS, 0)
    invalid, conflicts, unknown_events = [], [], 0
    for sample in samples:
        item = describe_signals(sample)
        lights[item['light']['group']] += 1
        audio[item['audio_group']] += 1
        unknown_events += int(not item['light']['onset_metadata_available'])
        if item['light']['invalid']:
            invalid.append(item['clip_id'])
        if item['single_light_reference_conflict']:
            conflicts.append(item['clip_id'])
    return {'n': len(samples), 'light_groups': lights, 'audio_groups': audio, 'invalid_light_metadata': invalid,
            'single_light_reference_conflicts': conflicts, 'unknown_event_onsets': unknown_events,
            'independence': 'not_established', 'audio_scope': 'finite values, not independent sound-source identification or verified cross-modal synchronisation'}
