# Conversion code

## Shipped helpers and provenance

Conversion script: `code/convert_msit.py`.

Third-party Python packages imported (not shipped): `h5py`, `mne`, `numpy`, `pandas`, `scipy`. Every other import resolves to the Python standard library or to a file in this `code/` folder.

`PATHS.md` lists the configurable environment variables and neutral defaults.

`convert_msit.py` reads the MAT files of Zenodo records 5083120 and 5085197 and also writes a `sourcedata/` copy of them. That copy is not part of this dataset; download the MAT files from Zenodo to re-run the script. The script also contains modes for other Zenodo datasets, which were not used here.
