"""Eelbrain pipeline for the Maddox "peaky_snr" dataset (OpenNeuro ds005408 v1.0.1)

Polonenko & Maddox (2025), eNeuro: the effect of speech masking on the human
subcortical response to continuous speech.

Subcortical (ABR) TRF to the glottal pulse trains of the peaky speech stories,
as in the paper, using eelbrain 0.43. Based on binaural-cocktail/pipeline.py,
with these differences that come from the data:

- 2 EEG channels (A1, A2): bipolar FCz vs. left/right earlobe, no sensor
  positions in the files (a standard montage is applied only because eelbrain
  requires positions). No ICA, no channel-model rejection, no re-referencing.
- EEG sampled at 10 kHz; analysis runs at the native rate.
- Events come from the BIDS events.tsv files (onsets already corrected for the
  ER-2 tube delay), so ``fix_events`` is not used (eelbrain 0.43 skips it when
  events.tsv exists); extra columns are added in ``label_events``.
- Only the story (speech) trials are analyzed; the 60 click trials are left out.
  Each 10 s speech trial has 1, 2, 3 or 5 simultaneous talkers.
  The stories that played in a trial are stored in talker slots t1..t5 (t1 is
  always filled, t5 only at -6 dB); each slot is a stimulus column for the
  ``t{n}~predictor`` model terms.

Predictors are created with ``make_predictors.py``.
"""
from pathlib import Path

from eelbrain import Factor
from eelbrain.pipeline import *


SCRIPT_DIR = Path(__file__).resolve().parent

# BIDS dataset (".nosync" keeps it out of iCloud)
BIDS_ROOT = SCRIPT_DIR / "ds005408.nosync"

# This is the root that load_pipeline() and eelbrain-gui will use
ROOT = BIDS_ROOT

# EEG sampling rate (Hz); predictors are generated at the same rate
SAMPLINGRATE = 10000

N_TALKERS = 5  # maximum number of simultaneous talkers (-6 dB condition)
STORY_COLUMNS = [f'file_story{i}' for i in range(1, N_TALKERS + 1)]
# Stimulus name for empty talker slots (all-zero predictor)
NONE = 'none'


def stimulus_name(path) -> str:
    """Stimulus name (predictor file stem) from an events.tsv file entry

    ``speech/alice/alice_039_peaky_diotic_regress.hdf5`` -> ``alice_039``
    Empty entries (``n/a`` in events.tsv, loaded as ``nan``) -> ``none``
    """
    path = str(path)
    if not path.endswith('.hdf5'):
        return NONE
    return Path(path).stem.removesuffix('_regress').removesuffix('_peaky_diotic')


class PeakySNR(Pipeline):

    raw = {
        # Channels A1 and A2 are already referenced (bipolar FCz/earlobe). The
        # files have no positions, which eelbrain 0.43 requires for EEG; the
        # standard 10-20 montage places A1/A2 at the earlobes (used for
        # plotting only; 'colin27_1020' is MNE 1.13's name for 'standard_1020').
        # Sensor adjacency (neighbours) can't be computed from 2 sensors and
        # isn't needed (no spatial cluster statistics), so it is turned off.
        'raw': RawSource(montage='colin27_1020', adjacency='none'),

        # Broad-frequency branch used for the subcortical analysis
        'sub-1Hz': RawFilter('raw', 1, None, cache=False),

        # Remove 60 Hz line noise from the analysis data
        'sub-1Hz-notch': RawNotchFilter('sub-1Hz', freqs=[60], cache=True),
    }

    estimators = {
        # stimulus -> EEG
        'sub-l2': Boosting(error='l2', basis=False, partitions=-5, selective_stopping=1),

        # EEG -> stimulus
        'backward': Boosting(error='l2', basis=False, partitions=-5, selective_stopping=1, backward=True),
    }

    # always read the file columns as text: in a run where a column is all n/a
    # (e.g. no click trials in run-02), it would otherwise be read as numbers,
    # and runs with different types can't be combined
    event_factors = ['file_clicks', *STORY_COLUMNS]

    def label_events(self, data):
        # Talker slots: the stories presented in each trial, in story order
        stories = [[stimulus_name(data[i, column]) for column in STORY_COLUMNS] for i in range(data.n_cases)]
        stories = [[story for story in trial if story != NONE] for trial in stories]
        for slot in range(N_TALKERS):
            data[f't{slot + 1}'] = Factor([trial[slot] if slot < len(trial) else NONE for trial in stories])
        return data

    # Each trial is 10 s; trials are ~70 ms apart, so epochs start at the onset
    epochs = {
        'speech': PrimaryEpoch('peakysnr', "trial_type == 'speech'", tmin=0, tmax='duration', samplingrate=SAMPLINGRATE),
        'clean': SecondaryEpoch('speech', "snr == 'clean'"),
        'snr0': SecondaryEpoch('speech', "snr == '0 dB'"),
        'snr-3': SecondaryEpoch('speech', "snr == '-3 dB'"),
        'snr-6': SecondaryEpoch('speech', "snr == '-6 dB'"),
    }

    groups = {
        # all subjects except 23: its run-01 has only 8 click trials, and
        # eelbrain can't yet combine runs when one run has no speech trials
        'no23': SubGroup('all', ['23']),
    }

    # Default stimulus column for model terms without an explicit ``column~`` prefix
    stim_var = 't1'

    # glottal pulse trains, made by make_predictors.py
    # (derivatives/predictors/{stimulus}~pulses.pickle)
    predictors = {
        'pulses': UTSPredictor(),
    }

    models = {
        # joint: all talkers of a clip fitted together in one model
        '1talker-pulses': 't1~pulses',  # clean
        '2talker-pulses': 't1~pulses + t2~pulses',  # snr0
        '3talker-pulses': 't1~pulses + t2~pulses + t3~pulses',  # snr-3
        '5talker-pulses': 't1~pulses + t2~pulses + t3~pulses + t4~pulses + t5~pulses',  # snr-6

        # paper: one talker at a time, the others are left as noise.
        # Fit talker1..N separately on a condition and average them
        # (snr0: 1-2, snr-3: 1-3, snr-6: 1-5)
        'talker1-pulses': 't1~pulses',
        'talker2-pulses': 't2~pulses',
        'talker3-pulses': 't3~pulses',
        'talker4-pulses': 't4~pulses',
        'talker5-pulses': 't5~pulses',
    }


if __name__ == '__main__':
    e = PeakySNR(BIDS_ROOT)
    raw = e.load_raw(raw='raw')  # first subject by default
    print(dict(zip(raw.ch_names, raw.get_channel_types())), raw.info['sfreq'])
