"""Glottal pulse train predictors for the peaky_snr story stimuli (ds005408)

    python make_predictors.py

The paper's regressor (Polonenko & Maddox 2025, "Preprocessing and ABR TRF
calculation"): an impulse at each glottal pulse of the story. Peaky speech is
constructed so that the sound has a sharp peak at each of these times
("EEG -> Stimuli").

- Pulse times are the ``expyfun/key_pinds`` entry of each 10 s story file
  (sample indices at the 48 kHz audio rate). Click trials are not analyzed.
- The impulse train is built at 48 kHz and resampled to the EEG rate (10 kHz),
  which keeps each pulse's sub-sample timing instead of rounding it to the
  nearest 0.1 ms EEG sample.
- An all-zero ``none`` predictor fills empty talker slots.

Writes {ROOT}/derivatives/predictors/{stimulus}~pulses.pickle
"""
import h5py
import mne
import numpy as np

from eelbrain import NDVar, UTS, save

from pipeline import BIDS_ROOT, NONE, SAMPLINGRATE, stimulus_name


STIMULUS_DIR = BIDS_ROOT / "stimuli"
PREDICTOR_DIR = BIDS_ROOT / "derivatives" / "predictors"  # where eelbrain looks for predictors
AUDIO_SAMPLINGRATE = 48000
KEY = 'pulses'  # predictor name, as in pipeline.py


def pulses(file: h5py.File) -> np.ndarray:
    "Glottal pulse train, resampled to the EEG rate"
    # zeros at the audio rate, with a 1 at each pulse
    train = np.zeros(file['expyfun/key_audio'].shape[-1])
    train[file['expyfun/key_pinds'][()]] = 1
    # shrink to the EEG rate (48 kHz -> 10 kHz)
    return mne.filter.resample(train, down=AUDIO_SAMPLINGRATE / SAMPLINGRATE)


def save_predictor(stimulus: str, x: np.ndarray):
    time = UTS(0, 1 / SAMPLINGRATE, len(x))  # starts at clip onset
    save.pickle(NDVar(x, time, name=KEY), PREDICTOR_DIR / f'{stimulus}~{KEY}.pickle')


def main():
    PREDICTOR_DIR.mkdir(parents=True, exist_ok=True)
    paths = sorted(STIMULUS_DIR.glob('speech/*/*.hdf5'))  # story clips only
    n_samples = int(round(10 * SAMPLINGRATE))
    for i, path in enumerate(paths):
        stimulus = stimulus_name(path.name)  # e.g. alice_000
        # skip clips that are already done
        if (PREDICTOR_DIR / f'{stimulus}~{KEY}.pickle').exists():
            continue
        with h5py.File(path, 'r') as file:
            x = pulses(file)
        n_samples = len(x)
        save_predictor(stimulus, x)
        if i % 200 == 0:
            print(f"{i + 1}/{len(paths)} {stimulus}")
    # all-zero predictor for empty talker slots
    save_predictor(NONE, np.zeros(n_samples))
    print(f"Done: {len(paths)} stimuli in {PREDICTOR_DIR}")


if __name__ == '__main__':
    main()
