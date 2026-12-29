[![DOI](https://img.shields.io/badge/DOI-10.82901%2Fnemar.nm000593-blue)](https://doi.org/10.82901/nemar.nm000593)

# Intracranial EEG datasets 1 and 2: multi-source interference task (MSIT) with and without electrical brain stimulation

Intracranial EEG (SEEG) during the multi-source interference task (MSIT) with and without electrical stimulation (Basu et al., 2021).

This is a BIDS derivative of two Zenodo records, both version 1. The original MAT files are not included in this copy; they are available from Zenodo.

## Source

- https://zenodo.org/records/5083120 (doi:10.5281/zenodo.5083120, version 1), "Intracranial EEG dataset 1"
- https://zenodo.org/records/5085197 (doi:10.5281/zenodo.5085197, version 1), "Intracranial EEG dataset 2"

## Citation and provenance

Ishita Basu. “Intracranial EEG dataset 1” (doi:10.5281/zenodo.5083120, version 1) and “Intracranial EEG dataset 2” (doi:10.5281/zenodo.5085197, version 1), 2021. Cite both source records and the accompanying publication: bioRxiv doi:10.1101/2020.04.24.059964; Nature Biomedical Engineering doi:10.1038/s41551-021-00804-y.

`DatasetType` is `derivative`. `License` is `CC-BY-4.0`, as on both Zenodo records.

## Source records and converted portions

| Zenodo record | Files in the record | Converted here |
|---|---|---|
| 5083120 | 39 MAT files: 38 recordings and 1 behavior table | 38 runs: 33 without stimulation in the file name (P1-P12 and P14-P21) and 5 stimulation runs (P8-P12) |
| 5085197 | 5 MAT files, all recordings | 5 stimulation runs: P13, P14 (two), P15 and P17 |

Every recording file in the two records was converted, one run per file. The separate behavior table of record 5083120 (`Behavior_Stim_Subjects.mat`) was not converted and is not included. The patient number in a release file name is the subject label here (P1 is `sub-P01`).

## Why this is a derivative dataset

The recordings were acquired at 2 kHz (Basu et al., 2021). The released files are already processed: bipolar re-referenced, trial-aligned FieldTrip structures at 1000 Hz in float64, with 6-second trials from -1.999 to +4.0 seconds around image presentation. They do not contain continuous recordings. Trials were concatenated in release-file order into BrainVision float32 runs. Consecutive trials can overlap in recording time, so the concatenated runs repeat those samples. Ten trials are entirely NaN in the release and are retained.

## Privacy

The paper describes the Zenodo files as "Pre-processed and anonymized neural and behavioural data". This copy holds no MAT files, participant names, ages, dates of birth or recording dates. Subjects carry only the patient numbers used in the public release.

## Contents and events

- 21 subjects (`sub-P01` through `sub-P21`), 0 sessions, 43 recordings, 8,912 trials, and 14.8533 h (14.85 h rounded) of concatenated signal.
- Every recording is sampled at 1000 Hz. Channel type is `SEEG`; channels are bipolar pairs from `ChannelPairNamesBank1/2`, with units and coordinates recorded as `n/a` where the release provides none.
- `events.tsv` contains 8,912 `epoch` rows, 8,890 `image_onset` rows, 8,378 `response` rows, and 1,258 `stimulation` rows. Image-onset rows carry the available release behavior/timing table columns; response rows use `Reaction time NEV`; stimulation rows use `Stim onset NEV` and `Stim offset NEV` when inside the trial.

### Per-recording channel counts

All 43 per-recording channel counts range from 61 to 209.

| Subject/run | Channels | Subject/run | Channels |
|---|---:|---|---:|
| P01 nostim-1 | 61 | P01 nostim-2 | 62 |
| P01 nostim-3 | 61 | P02 nostim-1 | 162 |
| P02 nostim-2 | 170 | P03 nostim-1 | 74 |
| P04 nostim-1 | 78 | P05 nostim-1 | 75 |
| P06 nostim-1 | 89 | P07 nostim-1 | 68 |
| P08 nostim-1 | 164 | P08 nostim-2 | 164 |
| P08 stim-1 | 166 | P09 nostim-1 | 156 |
| P09 stim-1 | 156 | P10 nostim-1 | 173 |
| P10 nostim-2 | 172 | P10 stim-1 | 143 |
| P11 nostim-1 | 191 | P11 stim-1 | 173 |
| P12 nostim-1 | 145 | P12 nostim-2 | 151 |
| P12 stim-1 | 152 | P13 stim-1 | 182 |
| P14 nostim-1 | 182 | P14 stim-1 | 154 |
| P14 stim-2 | 162 | P15 nostim-1 | 205 |
| P15 nostim-2 | 197 | P15 stim-1 | 190 |
| P16 nostim-1 | 156 | P16 nostim-2 | 180 |
| P17 nostim-1 | 209 | P17 stim-1 | 204 |
| P18 nostim-1 | 172 | P18 nostim-2 | 135 |
| P19 nostim-1 | 164 | P19 nostim-2 | 164 |
| P19 nostim-3 | 164 | P20 nostimblock3-1 | 206 |
| P20 nostimblocks12-1 | 206 | P21 nostim-1 | 133 |
| P21 nostim-2 | 148 | | |

The run labels preserve the release file names: `NoStimN` becomes `acq-nostim_run-N`, `StimN` becomes `acq-stim_run-N`, and P20’s block suffixes become `acq-nostimblock3` and `acq-nostimblocks12`.

## Conversion

The conversion script is [`code/convert_msit.py`](code/convert_msit.py). It writes BrainVision files, event and channel sidecars, electrode sidecars with unspecified coordinates, and conversion reports. `code/conversion_report.json` records the 43 source-to-run mappings and per-run checks.

## Review notes

- P14 NoStim1 has a release behavior header naming 35 of 37 columns; its events contain only `epoch` and `image_onset` rows.
- P3–P7 retain the release condition coding of 0/1 rather than 1/2.
- P18 NoStim1 contains 135 stimulation rows despite its file name; P19 NoStim1 has 67 trials with an empty behavior log.
- Ten all-NaN trials occur in eight recordings; they have no image-onset log and remain in the converted signal.

## Ethics and license

Basu et al. (2021, Nature Biomedical Engineering, doi:10.1038/s41551-021-00804-y) state:

> "Informed consent and all other ethical aspects of the study were approved and monitored by the Partners Institutional Review Board."

The derivative is released under `CC-BY-4.0`.

## Directory layout

```text
dataset_description.json                 BIDS derivative metadata, sources, ethics, and license
README                                    this guide
CHANGES                                   version history
LICENSE                                   official CC-BY-4.0 license text
participants.tsv/.json                   21-subject participant inventory
task-msit_events.json                    event-column definitions
code/                                    conversion script, helpers, reports, and path guidance
sub-P01/ ... sub-P21/ieeg/               43 BrainVision runs and iEEG sidecars
derivatives/neuralreport/                generated validation report artifacts
```
