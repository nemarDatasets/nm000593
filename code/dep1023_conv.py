"""dep1023 (Tier-A batch 1 from the systematic review; Bruno 2026-10-22 13:36 CEST 'push everything to nemar private ASAP'):
Zenodo releases -> PRIVATE, never-published BIDS-iEEG trees.

  dubarry : Zenodo 4767854 (v 4767855), Dubarry et al. MIA companion dataset, CC-BY-4.0. PT_xx_signal_LFP.mat:
            F = float32 [channels x 3000 x trials] (picture-naming epochs, -1 .. 1.999 s around picture onset, 1 kHz),
            labels, Time, Favg (trial average), df. Epoched only -> DERIVATIVE: trials concatenated per patient in release
            order into one BrainVision float32 run (bit-exact), events per epoch + picture onset + response time.
Usage: python dep1023_conv.py <mode> <out_tree>
Prints CONVERT_DONE when every run reads back bit-identical to the release arrays.
"""
import glob, hashlib, json, os, re, shutil, sys

import numpy as np
import scipy.io as sio
import h5py

R = "/voyager/ceph/groups/sdp190/bpinto/ieeg-nemar-20261005"
W23 = f"{R}/work/dep1023"
sys.path.insert(0, f"{R}/harness")
from b3w3_common import wjson, wtsv, write_vhdr, scrub_mat_header  # noqa: E402
import mne  # noqa: E402

mne.set_log_level("ERROR")
MODE, OUT = sys.argv[1], sys.argv[2]
COLS = ["name", "type", "units", "low_cutoff", "high_cutoff", "sampling_frequency", "reference", "group", "status", "status_description", "description"]
PRIV = ("Private NEMAR copy of Zenodo record {rec}; do not publish. The record is openly released under the licence quoted "
        "below; this copy was deposited as a PRIVATE, never-published NEMAR dataset by decision of Bruno Aristimunha "
        "(October 2026: \"push everything to nemar private\"). Publication, release or any change of visibility is not "
        "authorised for this copy.")


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def copy_scrubbed_mat(src, dst):
    """Copy a MAT file to sourcedata with only the 116-byte text header creation day set to 01. Returns True if data bytes identical."""
    b = open(src, "rb").read()
    nb, _ = scrub_mat_header(b)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "wb") as o:
        o.write(nb)
    return len(nb) == len(b) and nb[116:] == b[116:]


def mne_check(raw, n_times, nch, seg, ref):
    """MNE reads the run with the right shape and the values equal the reference up to MNE's unit scale (units n/a -> scale 1 or 1e-6)."""
    if raw.n_times != n_times or len(raw.ch_names) != nch:
        return False
    ref = ref.astype(np.float64)
    for k in (1.0, 1e-6):
        if np.allclose(seg, ref * k, rtol=1e-6, atol=0, equal_nan=True):
            return True
    return False


def group_of(label):
    m = re.match(r"^([A-Za-z]+'?)", label)
    return m.group(1) if m else "n/a"


# ------------------------------------------------------------------------------------------------ dubarry
def dubarry():
    import pandas as pd
    S = f"{W23}/zen-4767854/sourcedata_zenodo"
    loc = pd.read_excel(f"{S}/loc_table_MIA.xlsx")
    rts = pd.read_excel(f"{S}/DENOVIS_Rts_MIA.xlsx")
    recs, subs = [], []
    for f in sorted(glob.glob(f"{S}/PT_*_signal_LFP.mat")):
        pt = re.match(r"^(PT_\d+)_signal_LFP\.mat$", os.path.basename(f)).group(1)
        sub = "sub-" + pt.replace("_", ""); subs.append((sub, pt))
        D = os.path.join(OUT, sub, "ieeg"); os.makedirs(D, exist_ok=True)
        d = sio.loadmat(f)
        F = d["F"]; assert F.dtype == np.float32 and F.ndim == 3, (f, F.dtype, F.shape)
        t = d["Time"].ravel().astype(np.float64)
        labels = [str(np.asarray(c).ravel()[0]) for c in d["labels"].ravel()]
        nch, ns, ntr = F.shape
        assert len(labels) == nch and len(t) == ns
        dt = np.diff(t); fs = float(round(1.0 / float(np.median(dt)), 6))
        assert np.allclose(dt, 1 / fs, atol=1e-9), f
        z = int(np.argmin(np.abs(t))); assert abs(t[z]) < 0.5 / fs
        df = int(np.asarray(d["df"]).ravel()[0]) if "df" in d else None
        # Favg check: is it the trial mean of F?
        favg_eq = None
        if "Favg" in d:
            favg_eq = float(np.nanmax(np.abs(d["Favg"].astype(np.float64) - F.astype(np.float64).mean(axis=2))))
        stem = f"{sub}_task-naming_ieeg"
        X = np.ascontiguousarray(np.transpose(F, (2, 1, 0)).reshape(ntr * ns, nch))  # trial-major, time, channel (multiplexed)
        X.astype("<f4").tofile(os.path.join(D, stem + ".eeg"))
        write_vhdr(os.path.join(D, stem), nch, fs, labels, ["n/a"] * nch,
                   comment=f"dep1023_conv.py: Zenodo 4767855 {os.path.basename(f)} F (channels x time x trials) concatenated in trial order, float32 bit-exact")
        back = np.fromfile(os.path.join(D, stem + ".eeg"), dtype="<f4").reshape(ntr, ns, nch)
        rt = bool(np.array_equal(np.transpose(back, (2, 1, 0)), F, equal_nan=True))
        raw = mne.io.read_raw_brainvision(os.path.join(D, stem + ".vhdr"), preload=False)
        seg = raw.get_data(start=ns, stop=2 * ns) if ntr > 1 else raw.get_data(start=0, stop=ns)
        mne_ok = mne_check(raw, ntr * ns, nch, seg, F[:, :, 1 if ntr > 1 else 0])
        # response times: rows of this patient, indata==1 in order -> epochs in release order
        rp = rts[rts["Patient"] == pt].sort_values("order")
        kept = rp[rp["indata"] == 1]
        rt_map = list(kept["RT"]) if len(kept) == ntr else None
        orders = list(kept["order"]) if len(kept) == ntr else None
        ev = []
        for i in range(ntr):
            p0 = i * ns
            ev.append([round(p0 / fs, 6), round(ns / fs, 6), "epoch", i + 1, orders[i] if orders else "n/a", "n/a", p0])
            ev.append([round((p0 + z) / fs, 6), 0.0, "picture_onset", i + 1, orders[i] if orders else "n/a",
                       (rt_map[i] / 1000.0) if rt_map else "n/a", p0 + z])
            if rt_map and np.isfinite(rt_map[i]) and rt_map[i] > 0 and z + rt_map[i] / 1000.0 * fs < ns:
                ev.append([round((p0 + z) / fs + rt_map[i] / 1000.0, 6), 0.0, "vocal_response_onset", i + 1, orders[i], rt_map[i] / 1000.0,
                           p0 + z + int(round(rt_map[i] / 1000.0 * fs))])
        wtsv(os.path.join(D, f"{sub}_task-naming_events.tsv"), ["onset", "duration", "trial_type", "epoch", "trial_order", "response_time", "sample"], ev)
        lp = loc[loc["Patient"] == pt]
        lmap = {str(r.Electrode): (str(r.Lateralization), str(r.Region)) for r in lp.itertuples()}
        rows = []
        for n in labels:
            lat, reg = lmap.get(n, ("n/a", "n/a"))
            rows.append([n, "SEEG", "n/a", "n/a", "n/a", fs, "n/a", group_of(n), "good", "n/a",
                         f"intracerebral contact (release label); loc_table_MIA.xlsx: side {lat}, region {reg}" if n in lmap else "intracerebral contact (release label); not in loc_table_MIA.xlsx"])
        wtsv(os.path.join(D, f"{sub}_task-naming_channels.tsv"), COLS, rows)
        wtsv(os.path.join(D, f"{sub}_space-Other_electrodes.tsv"), ["name", "x", "y", "z", "size", "group", "hemisphere", "region_release"],
             [[n, "n/a", "n/a", "n/a", "n/a", group_of(n), {"R": "R", "L": "L"}.get(lmap.get(n, ("n/a",))[0], "n/a"), lmap.get(n, ("", "n/a"))[1]] for n in labels])
        wjson(os.path.join(D, f"{sub}_space-Other_electrodes.json"), {
            "SpatialReference": "none: the release has no electrode coordinates",
            "hemisphere": {"Description": "Lateralization column of loc_table_MIA.xlsx (R/L)"},
            "region_release": {"Description": "Region column of loc_table_MIA.xlsx, verbatim (authors' anatomical abbreviation; 'blanc' = French for white matter as used by the authors)"}})
        wjson(os.path.join(D, f"{sub}_space-Other_coordsystem.json"), {
            "iEEGCoordinateSystem": "Other", "iEEGCoordinateUnits": "n/a",
            "iEEGCoordinateSystemDescription": "No contact coordinates in the release; only the authors' side and region labels (loc_table_MIA.xlsx). x, y, z = n/a."})
        wjson(os.path.join(D, stem + ".json"), {
            "TaskName": "naming",
            "TaskDescription": "Picture naming (Dubarry et al. 2017, Psychological Science): pictures named aloud; release epochs of 3 s, -1 s to +2 s around picture onset",
            "SamplingFrequency": fs, "PowerLineFrequency": 50, "SoftwareFilters": "n/a",
            "iEEGReference": "not stated in the release", "iEEGGround": "n/a",
            "iEEGPlacementScheme": "intracerebral depth electrodes (SEEG) implanted for clinical epilepsy evaluation (Dubarry et al. 2017)",
            "SEEGChannelCount": nch, "ECOGChannelCount": 0,
            "RecordingType": "epoched", "EpochLength": round(ns / fs, 6), "RecordingDuration": round(ntr * ns / fs, 6)})
        recs.append(dict(src=os.path.basename(f), md5=md5(f), stem=stem, nch=nch, n_trials=ntr, samples_per_trial=ns, fs=fs,
                         dur_s=ntr * ns / fs, df=df, favg_max_abs_diff_vs_trial_mean=favg_eq, rt_rows_kept=len(kept),
                         rt_matched=rt_map is not None, labels_in_loc_table=sum(n in lmap for n in labels), roundtrip_f32=rt, mne_ok=mne_ok))
        print(stem, nch, ntr, "rt", rt, "mne", mne_ok, "rts", len(kept), "favg", favg_eq, flush=True)
    SD = os.path.join(OUT, "sourcedata", "zenodo-4767855"); src_ok = True
    for f in sorted(glob.glob(f"{S}/*.mat")):
        src_ok &= copy_scrubbed_mat(f, os.path.join(SD, os.path.basename(f)))
    for x in ("loc_table_MIA.xlsx", "DENOVIS_Rts_MIA.xlsx"):
        df_ = pd.read_excel(f"{S}/{x}")
        df_.to_csv(os.path.join(SD, x.replace(".xlsx", ".tsv")), sep="\t", index=False, na_rep="n/a")
    wtsv(os.path.join(OUT, "participants.tsv"), ["participant_id", "release_id", "n_epochs", "n_channels"],
         [[s, p, r["n_trials"], r["nch"]] for (s, p), r in zip(subs, recs)])
    wjson(os.path.join(OUT, "participants.json"), {"release_id": {"Description": "Patient code in the release file names (PT_xx)"},
                                                   "n_epochs": {"Description": "number of picture-naming epochs in the release file"},
                                                   "n_channels": {"Description": "number of contacts in the release file"}})
    wjson(os.path.join(OUT, "task-naming_events.json"), {
        "trial_type": {"Levels": {"epoch": "one release epoch (3 s, -1 to +2 s around picture onset)", "picture_onset": "time zero of the epoch (release Time vector = 0)",
                                  "vocal_response_onset": "picture onset + response time from DENOVIS_Rts_MIA.xlsx (only when inside the epoch)"}},
        "epoch": {"Description": "1-based index of the epoch in the release array (third dimension of F)"},
        "trial_order": {"Description": "'order' column of DENOVIS_Rts_MIA.xlsx for this epoch (rows with indata = 1, in order); n/a when the counts do not match"},
        "response_time": {"Description": "naming response time from DENOVIS_Rts_MIA.xlsx (RT, ms in the release) converted to seconds", "Units": "s"},
        "sample": {"Description": "0-based sample in the concatenated run"}})
    hrs = sum(r["dur_s"] for r in recs) / 3600
    rec = "10.5281/zenodo.4767855 (concept 10.5281/zenodo.4767854)"
    wjson(os.path.join(OUT, "dataset_description.json"), {
        "Name": "Picture-naming SEEG epochs, companion dataset to the MIA toolbox (Dubarry et al.) - private NEMAR copy, derivative",
        "BIDSVersion": "1.10.0", "DatasetType": "derivative", "License": "CC-BY-4.0",
        "Authors": ["A.-Sophie Dubarry", "Catherine Liégeois-Chauvel", "Agnès Trébuchon", "Christian Bénar", "F.-Xavier Alario"],
        "HowToAcknowledge": "Cite the Zenodo record doi:10.5281/zenodo.4767855 and Dubarry AS, Llorens A, Trébuchon A, Carron R, Liégeois-Chauvel C, Bénar CG, Alario FX. Estimating parallel processing in a language task using single-trial intracerebral electroencephalography. Psychol Sci 2017;28:414-426, doi:10.1177/0956797616681296.",
        "ReferencesAndLinks": ["https://doi.org/10.5281/zenodo.4767855", "https://doi.org/10.1177/0956797616681296", "https://github.com/annesodub/mia", "http://www.neurotrack.fr/mia/"],
        "SourceDatasets": [{"DOI": "doi:10.5281/zenodo.4767855", "URL": "https://zenodo.org/records/4767855"}],
        "GeneratedBy": [{"Name": "Authors' MIA database export", "Description": "Single-trial epochs (-1 to +2 s around picture onset) at 1000 Hz, as released (PT_xx_signal_LFP.mat)."},
                        {"Name": "dep1023_conv.py", "Description": "Epochs concatenated per patient into BrainVision float32 runs (bit-identical values); release files kept in sourcedata/. Code in code/."}]})
    open(os.path.join(OUT, "README"), "w").write(f"""# Picture-naming SEEG epochs (MIA companion dataset, Dubarry et al.) - PRIVATE NEMAR COPY, DERIVATIVE

{PRIV.format(rec=rec)}

## Source and licence
- Zenodo: "Companion dataset to an open-source toolbox for Multi-patient Intracerebral EEG Analysis (MIA)",
  A.-Sophie Dubarry, Catherine Liégeois-Chauvel, Agnès Trébuchon, Christian Bénar, F.-Xavier Alario (2021).
  doi:10.5281/zenodo.4767855 (concept record 10.5281/zenodo.4767854).
- Licence stated by the record: "Creative Commons Attribution 4.0 International" (CC-BY-4.0).
- Record description: "Human Intracranial data collected in a picture naming task as described in: Dubarry, A.S., Llorens,
  A., Trébuchon, A., Carron, R., Liégeois-Chauvel, C., Bénar, C.G., Alario, F.X., 2017. Estimating Parallel Processing in a
  Language Task Using Single-Trial Intracerebral Electroencephalography. Psychological Science 28, 414-426. This data was
  collected by Anais Llorens and organized as a MIA (open-source toolbox) database."

## Why this is a DERIVATIVE dataset
The release has only single-trial epochs (3 s each, -1 s to +2 s around picture onset, 1000 Hz) per patient, not continuous
recordings. Each patient's epochs are concatenated in release order into one run (`RecordingType` = epoched); the run is
therefore discontinuous at every epoch boundary (every 3000 samples).

## Contents
- {len(recs)} patients (`sub-PTxx` = release `PT_xx`), task `naming`, {sum(r['n_trials'] for r in recs)} epochs, {hrs:.3f} h of epoched signal.
- Values: float32, bit-identical to the release array `F` (channels x time x trials), checked for every run. The release gives
  no unit and no reference, so channels.tsv `units` and `reference` are `n/a` (the amplitudes are of the order of tens to
  hundreds, consistent with microvolts, but this is not stated).
- `events.tsv`: one `epoch` row per epoch, a `picture_onset` row at time zero, and `vocal_response_onset` at picture onset +
  response time when the response falls inside the epoch. Response times come from `DENOVIS_Rts_MIA.xlsx` (rows with
  `indata` = 1, in `order`, matched to the epochs only when their number equals the number of epochs; otherwise `n/a`).
- Electrodes: no coordinates in the release. `electrodes.tsv` (space-Other, x/y/z = n/a) carries the authors' side and
  region labels from `loc_table_MIA.xlsx` verbatim.
- `sourcedata/zenodo-4767855/`: all release MAT files (only the MAT text-header creation day set to 01; data bytes
  identical) and the two spreadsheets as TSV. The release field `Favg` (trial average) stays in the MAT files only.
""")
    open(os.path.join(OUT, ".bidsignore"), "w").write("code/\n")
    return recs, [s for s, _ in subs], hrs, src_ok


# ------------------------------------------------------------------------------------------------ basu
def _h5str(h, o):
    o = h[o] if isinstance(o, h5py.Reference) else o
    a = o[()]
    if o.attrs.get("MATLAB_class", b"") == b"char":
        return "".join(chr(c) for c in np.asarray(a).ravel() if c)
    return a


def _h5cellstr(h, ds):
    if ds.attrs.get("MATLAB_empty", 0):
        return []
    return [_h5str(h, r) for r in np.asarray(ds[()]).ravel()]


def _h5charmat(ds):
    if ds.attrs.get("MATLAB_empty", 0):
        return []
    a = ds[()]
    return ["".join(chr(c) for c in a[:, j] if c).strip() for j in range(a.shape[1])]


def _col(hname):
    c = re.sub(r"[^0-9a-zA-Z]+", "_", hname.strip()).strip("_").lower()
    return c or "col"


def copy_scrubbed_stream(src, dst):
    """Streaming copy of a (possibly multi-GB) MAT file with only the 116-byte text header day set to 01; verifies the rest."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(src, "rb") as fi, open(dst + ".part", "wb") as fo:
        head = fi.read(116)
        nh, _ = scrub_mat_header(head)
        assert len(nh) == 116
        fo.write(nh)
        shutil.copyfileobj(fi, fo, 1 << 24)
    ok = os.path.getsize(dst + ".part") == os.path.getsize(src)
    if ok:
        with open(src, "rb") as a, open(dst + ".part", "rb") as b:
            a.seek(116); b.seek(116)
            while True:
                x = a.read(1 << 24); y = b.read(1 << 24)
                if x != y:
                    ok = False; break
                if not x:
                    break
    os.rename(dst + ".part", dst)
    return ok


class BasuFile:
    """Uniform reader for the Basu release files: MAT v7.3 (HDF5, streamed per trial) or MAT v5 (scipy, in memory)."""

    def __init__(self, f):
        with open(f, "rb") as fh:
            self.v73 = b"MATLAB 7.3" in fh.read(128)
        if self.v73:
            h = self.h = h5py.File(f, "r"); ft = h["ft_data3"]
            self.fs = float(np.asarray(ft["fsample"][()]).ravel()[0])
            self.ftlab = [str(x) for x in _h5cellstr(h, ft["label"])]
            self._trefs = np.asarray(ft["trial"][()]).ravel(); self._tref_t = np.asarray(ft["time"][()]).ravel()
            self.si = np.asarray(ft["sampleinfo"][()], dtype=np.float64) if "sampleinfo" in ft else np.zeros((0, 0))  # P8_Stim1 has none
            self.pairs = _h5charmat(h["ChannelPairNamesBank1"]) + (_h5charmat(h["ChannelPairNamesBank2"]) if "ChannelPairNamesBank2" in h else [])
            self.ictal = _h5str(h, h["ch_ictal"]) if "ch_ictal" in h and not h["ch_ictal"].attrs.get("MATLAB_empty", 0) else ""
            self.stim = float(np.asarray(h["stim"][()]).ravel()[0]) if "stim" in h and not h["stim"].attrs.get("MATLAB_empty", 0) else float("nan")
            self._cands = []
            for mk, hk in (("TrialAlignedMat1", "TrialAlignedMatHeaders"), ("TrialDet", "TrialDetHeaders"), ("MatrixBeh", "MatrixBehHeaders")):
                if mk in h and hk in h and not h[mk].attrs.get("MATLAB_empty", 0) and not h[hk].attrs.get("MATLAB_empty", 0):
                    self._cands.append((mk, [str(x) for x in _h5cellstr(h, h[hk])], np.asarray(h[mk][()], dtype=np.float64)))
        else:
            self.h = None
            d = sio.loadmat(f, squeeze_me=False, struct_as_record=True)
            ft = d["ft_data3"][0, 0]
            cs = lambda a: [str(np.asarray(c).ravel()[0]) if np.asarray(c).size else "" for c in np.asarray(a).ravel()]
            chars = lambda a: [str(x).strip() for x in np.asarray(a).ravel() if str(x).strip()] if np.asarray(a).dtype.kind == "U" else []
            self.fs = float(np.asarray(ft["fsample"]).ravel()[0])
            self.ftlab = cs(ft["label"])
            self._trials = list(np.asarray(ft["trial"]).ravel()); self._times = list(np.asarray(ft["time"]).ravel())
            si = np.asarray(ft["sampleinfo"], dtype=np.float64) if "sampleinfo" in ft.dtype.names else np.zeros((0, 0))
            self.si = si.T if si.ndim == 2 and si.shape[1] == 2 and si.shape[0] != 2 else si
            self.pairs = chars(d.get("ChannelPairNamesBank1", np.array([]))) + chars(d.get("ChannelPairNamesBank2", np.array([])))
            ic = chars(d.get("ch_ictal", np.array([])))
            self.ictal = ic[0] if ic else ""
            st = np.asarray(d.get("stim", np.array([]))).ravel()
            self.stim = float(st[0]) if st.size else float("nan")
            self._cands = []
            for mk, hk in (("TrialAlignedMat1", "TrialAlignedMatHeaders"), ("TrialDet", "TrialDetHeaders"), ("MatrixBeh", "MatrixBehHeaders")):
                if mk in d and hk in d and np.asarray(d[mk]).size and np.asarray(d[hk]).size:
                    self._cands.append((mk, cs(d[hk]), np.asarray(d[mk], dtype=np.float64)))
        self.ntr = len(self._trefs) if self.v73 else len(self._trials)
        if not (self.si.ndim == 2 and self.si.shape == (2, self.ntr)):
            self.si = np.full((2, self.ntr), np.nan)
        # behaviour table: the first release matrix whose header count and trial count agree (rows = headers, cols = trials)
        self.tam_name, self.tam_h, self.tam = "none", [], None
        for mk, hd, m in self._cands:
            if m.ndim == 2 and m.shape == (len(hd), self.ntr):
                self.tam_name, self.tam_h, self.tam = mk, hd, m; break
            if m.ndim == 2 and m.shape == (self.ntr, len(hd)):
                self.tam_name, self.tam_h, self.tam = mk, hd, m.T; break

    def trial(self, i, nch):
        x = self.h[self._trefs[i]][()] if self.v73 else np.asarray(self._trials[i])
        x = np.asarray(x, dtype=np.float64)
        if x.shape[1] != nch and x.shape[0] == nch:
            x = x.T
        assert x.shape[1] == nch, x.shape
        return x

    def time(self, i):
        return np.asarray(self.h[self._tref_t[i]][()] if self.v73 else self._times[i], dtype=np.float64).ravel()

    def close(self):
        if self.h is not None:
            self.h.close()


BASU_COLS = {}
BASU_TABLES = set()


def basu():
    srcs = sorted(glob.glob(f"{W23}/zen-5083120/sourcedata_zenodo/BIPOL*.mat")) + sorted(glob.glob(f"{W23}/zen-5085197/sourcedata_zenodo/BIPOL*.mat"))
    if os.environ.get("DEP1023_ONLY"):  # test runs: only files whose name contains this string
        srcs = [f for f in srcs if os.environ["DEP1023_ONLY"] in os.path.basename(f)]
    rec_of = {f: ("5083120" if "/zen-5083120/" in f else "5085197") for f in srcs}
    recs, subs = [], {}
    for f in srcs:
        m = re.match(r"^BIPOLFieldTripFormat_AlignedToImagePresent_P(\d+)_(NoStim|Stim)(\d)(?:_(Blocks12|Block3))?\.mat$", os.path.basename(f))
        assert m, f
        pnum, cond, rnum, part = int(m.group(1)), m.group(2).lower(), int(m.group(3)), m.group(4)
        sub = f"sub-P{pnum:02d}"
        acq = cond + (part.lower() if part else "")
        ents = f"{sub}_task-msit_acq-{acq}_run-{rnum}"
        D = os.path.join(OUT, sub, "ieeg"); os.makedirs(D, exist_ok=True)
        B = BasuFile(f)
        fs, ftlab, ntr, si, pairs = B.fs, B.ftlab, B.ntr, B.si, B.pairs
        nch = len(ftlab)
        names = [p.replace(" ", "-") for p in pairs] if len(pairs) == nch else [f"ch{l}" for l in ftlab]
        names_from_pairs = len(pairs) == nch
        ictal = B.ictal
        ictal_name = ictal.replace(" ", "-") if ictal else ""
        stimflag = B.stim
        stem = ents + "_ieeg"
        lens, t0s, maxrel, rt, n_nan_trials = [], [], 0.0, True, 0
        with open(os.path.join(D, stem + ".eeg"), "wb") as o:
            for i in range(ntr):
                x = B.trial(i, nch)
                x32 = np.ascontiguousarray(x.astype("<f4"))
                x32.tofile(o)
                lens.append(x.shape[0])
                if np.isnan(x).all():
                    n_nan_trials += 1
                else:
                    sc = float(np.nanmax(np.abs(x))) or 1.0
                    maxrel = max(maxrel, float(np.nanmax(np.abs(x32.astype(np.float64) - x))) / sc)
        tr_times = [B.time(i) for i in range(ntr)]
        write_vhdr(os.path.join(D, stem), nch, fs, names, ["n/a"] * nch,
                   comment=f"dep1023_conv.py: Zenodo {rec_of[f]} {os.path.basename(f)} ft_data3.trial concatenated in trial order, float32 (release float64 kept in sourcedata)")
        # read-back: every trial equals the float32 cast of the release trial
        back = np.memmap(os.path.join(D, stem + ".eeg"), dtype="<f4", mode="r").reshape(-1, nch)
        p = 0
        for i in range(ntr):
            x = B.trial(i, nch)
            rt &= bool(np.array_equal(back[p:p + lens[i]], x.astype("<f4"), equal_nan=True))
            p += lens[i]
        raw = mne.io.read_raw_brainvision(os.path.join(D, stem + ".vhdr"), preload=False)
        ref0 = B.trial(0, nch)
        mne_ok = mne_check(raw, sum(lens), nch, raw.get_data(start=0, stop=lens[0]), ref0.T.astype(np.float32))
        del back
        # behaviour / timing table aligned to trials
        tam_h, tam = B.tam_h, B.tam
        use_tam = tam is not None and tam.shape == (len(tam_h), ntr)
        cols = [_col(x) for x in tam_h] if use_tam else []
        seen = {}
        for j, c in enumerate(cols):
            if c in seen or c in ("onset", "duration", "trial_type", "sample", "epoch"):
                cols[j] = c + f"_{j}"
            seen[cols[j]] = 1
        hidx = {x: j for j, x in enumerate(tam_h)}
        for c, hn in zip(cols, tam_h):
            BASU_COLS.setdefault(c, hn); BASU_TABLES.add(B.tam_name)

        def val(i, key):
            if not use_tam or key not in hidx:
                return None
            v = float(tam[hidx[key], i])
            return None if (not np.isfinite(v) or v < 0) else v

        ev = []; pos = 0; n_resp = n_stim = 0
        for i in range(ntr):
            tt = tr_times[i]; z = int(np.argmin(np.abs(tt)))
            extra = [("n/a" if not np.isfinite(tam[j, i]) else (int(tam[j, i]) if float(tam[j, i]).is_integer() else round(float(tam[j, i]), 6))) for j in range(len(cols))] if use_tam else []
            ev.append([round(pos / fs, 6), round(lens[i] / fs, 6), "epoch", i + 1, round(float(tt[0]), 6), round(float(si[0, i]), 6) if si.shape[1] == ntr else "n/a", pos] + ["n/a"] * len(cols))
            if abs(tt[z]) < 0.5 / fs:
                ev.append([round((pos + z) / fs, 6), 0.0, "image_onset", i + 1, 0.0, round(float(si[0, i]) - float(tt[0]), 6) if si.shape[1] == ntr else "n/a", pos + z] + extra)
                img = val(i, "Image Onset NEV")
                rt_s = val(i, "Reaction time NEV")
                if rt_s and z + rt_s * fs < lens[i]:
                    ev.append([round((pos + z) / fs + rt_s, 6), 0.0, "response", i + 1, round(rt_s, 6), "n/a", pos + z + int(round(rt_s * fs))] + ["n/a"] * len(cols)); n_resp += 1
                so, sf = val(i, "Stim onset NEV"), val(i, "Stim offset NEV")
                if img is not None and so and so > 0:
                    rel = so - img
                    if 0 <= z + rel * fs < lens[i]:
                        dur = round(sf - so, 6) if sf and sf > so else "n/a"
                        ev.append([round((pos + z) / fs + rel, 6), dur, "stimulation", i + 1, round(rel, 6), "n/a", pos + z + int(round(rel * fs))] + ["n/a"] * len(cols)); n_stim += 1
            pos += lens[i]
        ev.sort(key=lambda r: (r[0], r[2] != "epoch"))
        wtsv(os.path.join(D, ents + "_events.tsv"), ["onset", "duration", "trial_type", "epoch", "release_time", "release_recording_time", "sample"] + cols, ev)
        rows = []
        for n in names:
            desc = "bipolar derivation between the two named contacts (release ChannelPairNamesBank1/2)" if names_from_pairs else "release channel number (no pair name in the release)"
            stat = "good"; sdesc = "n/a"
            if ictal_name and n == ictal_name:
                sdesc = "release field ch_ictal names this pair"
            rows.append([n, "SEEG", "n/a", "n/a", "n/a", fs, "bipolar", re.match(r"^([A-Za-z]+)", n).group(1) if re.match(r"^([A-Za-z]+)", n) else "n/a", stat, sdesc, desc])
        wtsv(os.path.join(D, ents + "_channels.tsv"), COLS, rows)
        # union of trial windows in the original recording (seconds) -> unique coverage
        cov = 0.0; cov_ok = False
        if si.shape[1] == ntr and np.isfinite(si).any():
            cov_ok = True
            iv = sorted((a, b) for a, b in zip(si[0], si[1]) if np.isfinite(a) and np.isfinite(b)); cs, ce = iv[0]
            for a, b in iv[1:]:
                if a <= ce: ce = max(ce, b)
                else: cov += ce - cs; cs, ce = a, b
            cov += ce - cs
            cov_ok = cov > 0
        wjson(os.path.join(D, stem + ".json"), {
            "TaskName": "msit",
            "TaskDescription": "Multi-source interference task (MSIT); in stimulation runs some trials or blocks were delivered with intracranial electrical stimulation (Basu et al.; release file names Stim/NoStim)",
            "SamplingFrequency": fs, "PowerLineFrequency": 60, "SoftwareFilters": "n/a",
            "iEEGReference": "bipolar between neighbouring contacts (release ChannelPairNamesBank1/2)", "iEEGGround": "n/a",
            "iEEGPlacementScheme": "intracranial electrodes implanted for epilepsy surgical evaluation (release record); contact type (depth or surface) not stated per channel",
            "SEEGChannelCount": nch, "ECOGChannelCount": 0,
            "RecordingType": "epoched" if len(set(lens)) == 1 else "discontinuous", **({"EpochLength": round(lens[0] / fs, 6)} if len(set(lens)) == 1 else {}),
            "RecordingDuration": round(sum(lens) / fs, 6)})
        subs.setdefault(sub, []).append(acq)
        recs.append(dict(src=f"zenodo-{rec_of[f]}/{os.path.basename(f)}", stem=stem, nch=nch, n_trials=ntr, trial_lengths=sorted(set(lens)), fs=fs,
                         dur_s=sum(lens) / fs, coverage_s=cov, coverage_ok=cov_ok, all_nan_trials=n_nan_trials, names_from_pairs=names_from_pairs, ch_ictal=ictal, stim_field=stimflag,
                         events_table=B.tam_name if use_tam else "none", n_response=n_resp, n_stimulation=n_stim, roundtrip_f32=rt, max_rel_err_vs_f64=maxrel, mne_ok=mne_ok))
        print(stem, nch, ntr, "v73" if B.v73 else "v5", "rt", rt, "mne", mne_ok, "maxrel %.2e" % maxrel, "cov_h %.3f" % (cov / 3600), "nan_trials", n_nan_trials, "tam", use_tam, flush=True)
        B.close()
    # sourcedata: release files, header day -> 01, data bytes identical
    src_ok = True
    for f in srcs + sorted(glob.glob(f"{W23}/zen-5083120/sourcedata_zenodo/Behavior_Stim_Subjects.mat")):
        src_ok &= copy_scrubbed_stream(f, os.path.join(OUT, "sourcedata", f"zenodo-{rec_of.get(f, '5083120')}", os.path.basename(f)))
    try:
        b = sio.loadmat(f"{W23}/zen-5083120/sourcedata_zenodo/Behavior_Stim_Subjects.mat", squeeze_me=True)
        keys = [k for k in b if not k.startswith("__")]
        n = len(np.atleast_1d(b[keys[0]]))
        wtsv(os.path.join(OUT, "sourcedata", "zenodo-5083120", "Behavior_Stim_Subjects.tsv"), keys,
             [[(np.atleast_1d(b[k])[i] if not isinstance(np.atleast_1d(b[k])[i], np.ndarray) else str(np.atleast_1d(b[k])[i])) for k in keys] for i in range(n)])
    except Exception as e:
        print("behaviour tsv skipped", e)
    # electrodes: contacts named in the pair labels (no coordinates in a documented space)
    for sub in subs:
        D = os.path.join(OUT, sub, "ieeg"); contacts = []
        for ch in sorted(glob.glob(os.path.join(D, "*_channels.tsv"))):
            for line in open(ch).read().splitlines()[1:]:
                n = line.split("\t")[0]
                for c in n.split("-") if "-" in n else []:
                    if c not in contacts:
                        contacts.append(c)
        wtsv(os.path.join(D, f"{sub}_space-Other_electrodes.tsv"), ["name", "x", "y", "z", "size", "group"],
             [[c, "n/a", "n/a", "n/a", "n/a", (re.match(r"^([A-Za-z]+)", c).group(1) if re.match(r"^([A-Za-z]+)", c) else "n/a")] for c in contacts])
        wjson(os.path.join(D, f"{sub}_space-Other_electrodes.json"), {"SpatialReference": "none: no documented coordinate space in the release"})
        wjson(os.path.join(D, f"{sub}_space-Other_coordsystem.json"), {
            "iEEGCoordinateSystem": "Other", "iEEGCoordinateUnits": "n/a",
            "iEEGCoordinateSystemDescription": "Contacts named in the release bipolar pair labels; x, y, z = n/a. The release field ParcellationValues (8 values per bipolar channel, no header) is kept unchanged in sourcedata/ and not interpreted here."})
    subl = sorted(subs)
    wtsv(os.path.join(OUT, "participants.tsv"), ["participant_id", "release_id", "runs"], [[s, "P%d" % int(s[5:]), ",".join(sorted(subs[s]))] for s in subl])
    wjson(os.path.join(OUT, "participants.json"), {"release_id": {"Description": "Patient code in the release file names (P<n>)"},
                                                   "runs": {"Description": "acq labels of this patient's runs (nostim / stim, from the release file names)"}})
    wjson(os.path.join(OUT, "task-msit_events.json"), {
        "trial_type": {"Levels": {"epoch": "one release trial (cell of ft_data3.trial)", "image_onset": "sample where the release trial time vector is 0 (trials are aligned to image presentation)",
                                  "response": "image onset + 'Reaction time NEV' (only when inside the epoch)", "stimulation": "'Stim onset NEV' relative to 'Image Onset NEV' (only when inside the epoch); duration = Stim offset - Stim onset"}},
        "epoch": {"Description": "1-based trial index in the release struct"},
        "release_time": {"Description": "release trial time (s) at the event: the first sample of the trial for epoch rows; for response/stimulation rows the latency after image onset", "Units": "s"},
        "release_recording_time": {"Description": "ft_data3.sampleinfo start of the trial (epoch rows) or image onset (image_onset rows), in seconds of the original recording as given by the release", "Units": "s"},
        "sample": {"Description": "0-based sample in the concatenated run"},
        **{c: {"Description": f"release behaviour/timing table column '{hn}' (per run the first consistent of TrialAlignedMat1 / TrialDet / MatrixBeh with its header list; which one is in code/conversion_report.json, events_table), filled on image_onset rows; -1 in the release means not applicable" + ("; NEV times are seconds in the original recording" if "NEV" in hn else "")} for c, hn in BASU_COLS.items()}})
    hrs = sum(r["dur_s"] for r in recs) / 3600
    cov_h = sum(r["coverage_s"] for r in recs if r["coverage_ok"]) / 3600
    n_cov = sum(1 for r in recs if r["coverage_ok"])
    hrs_cov_runs = sum(r["dur_s"] for r in recs if r["coverage_ok"]) / 3600
    rec = "10.5281/zenodo.5083120 and 10.5281/zenodo.5085197"
    wjson(os.path.join(OUT, "dataset_description.json"), {
        "Name": "Intracranial EEG during the multi-source interference task with and without stimulation, datasets 1 and 2 (Basu et al.) - private NEMAR copy, derivative",
        "BIDSVersion": "1.10.0", "DatasetType": "derivative", "License": "CC-BY-4.0", "Authors": ["Ishita Basu"],
        "HowToAcknowledge": "Cite the Zenodo records doi:10.5281/zenodo.5083120 and doi:10.5281/zenodo.5085197 (Basu, 'Intracranial EEG dataset 1' and '2', 2021) and the publication they accompany: bioRxiv doi:10.1101/2020.04.24.059964.",
        "ReferencesAndLinks": ["https://doi.org/10.5281/zenodo.5083120", "https://doi.org/10.5281/zenodo.5085197", "https://www.biorxiv.org/content/10.1101/2020.04.24.059964v1.full"],
        "SourceDatasets": [{"DOI": "doi:10.5281/zenodo.5083120", "URL": "https://zenodo.org/records/5083120"}, {"DOI": "doi:10.5281/zenodo.5085197", "URL": "https://zenodo.org/records/5085197"}],
        "GeneratedBy": [{"Name": "Authors' FieldTrip export", "Description": "Bipolar re-referenced, trial-aligned (to image presentation) FieldTrip structures (ft_data3), 1000 Hz, float64, as released."},
                        {"Name": "dep1023_conv.py", "Description": "Trials concatenated per release file into BrainVision float32 runs; release MAT files kept in sourcedata/ for full float64 precision. Code in code/."}]})
    open(os.path.join(OUT, "README"), "w").write(f"""# iEEG during the multi-source interference task (MSIT) with and without stimulation (Basu, Zenodo datasets 1 and 2) - PRIVATE NEMAR COPY, DERIVATIVE

{PRIV.format(rec=rec)}

## Source and licence
- Zenodo: Ishita Basu, "Intracranial EEG dataset 1" (doi:10.5281/zenodo.5083120) and "Intracranial EEG dataset 2"
  (doi:10.5281/zenodo.5085197), 2021. Licence stated by both records: "Creative Commons Attribution 4.0 International"
  (CC-BY-4.0).
- Record text (dataset 1): "This dataset contains fieldtrip format intracranial EEG data recorded from patients with
  intractable epilepsy while they performed a multisource interference task (MSIT). Some of the patients received electrical
  stimulation during some of the MSIT trials. This dataset is used in the publication at:
  https://www.biorxiv.org/content/10.1101/2020.04.24.059964v1.full". Dataset 2: "All the datasets here have some
  stimulation during performance of a multisource interference task (MSIT)."
- The two records hold different runs of the same patients (e.g. P14, P15 and P17 have no-stimulation runs in dataset 1 and
  stimulation runs in dataset 2), so they are deposited together as one dataset.

## Why this is a DERIVATIVE dataset
The release has only the authors' bipolar re-referenced, trial-aligned FieldTrip structures (6 s trials, -1.999 s to +4.0 s
around image presentation, 1000 Hz, float64), not the continuous recordings. Consecutive trials overlap in the original
recording (see `release_recording_time`), so the concatenated runs repeat those overlapping samples. {sum(r['all_nan_trials'] for r in recs)} trials
are entirely NaN in the release (their sampleinfo is NaN too); they are kept as released.

## Contents
- {len(subl)} patients (`sub-PNN` = release `PN`), {len(recs)} runs, {sum(r['n_trials'] for r in recs)} trials, {hrs:.2f} h of concatenated
  epochs. In the {n_cov} runs whose `ft_data3.sampleinfo` gives the trial positions, the {hrs_cov_runs:.2f} h of epochs cover {cov_h:.2f} h of
  distinct recording time once overlaps are merged.
- `acq-nostim` / `acq-stim` and `run-N` come from the release file names (NoStimN / StimN); patient P20's first no-stimulation
  run is split in the release into `Blocks12` and `Block3` files (`acq-nostimblocks12`, `acq-nostimblock3`).
- Channels: bipolar pairs named after the release field ChannelPairNamesBank1/2 (e.g. `LA_01-LA_02`); the release does not give
  units, so `units` is `n/a`. Channel type is written as SEEG; the release does not say per channel whether a contact is a
  depth or surface contact. The pair named in the release field `ch_ictal` is noted in channels.tsv.
- Values: float32 (each value equals the float32 cast of the release float64 value, checked for every trial; the largest
  relative difference to float64 is in code/conversion_report.json). The release MAT files are kept unchanged in
  `sourcedata/zenodo-5083120/` and `sourcedata/zenodo-5085197/` (only the MAT text-header creation day set to 01) for full
  precision, together with every other release field (behaviour matrices, `ParcellationValues`, `TIME1`, etc.).
- `events.tsv`: one `epoch` row per trial, an `image_onset` row at time zero carrying all columns of the release
  behaviour/timing table of that file (`TrialAlignedMat1`, else `TrialDet`, else `MatrixBeh`: conditions, conflict,
  stimulation, NEV times, response), a `response` row at image onset + 'Reaction time NEV' and a `stimulation` row at
  'Stim onset NEV' when they fall inside the epoch.
- `sourcedata/zenodo-5083120/Behavior_Stim_Subjects.mat` (+ `.tsv`): the release behaviour table of the stimulation patients.
- Electrodes: contact names from the pair labels, no coordinates (x, y, z = n/a).
""")
    open(os.path.join(OUT, ".bidsignore"), "w").write("code/\n")
    return recs, subl, hrs, src_ok


# ------------------------------------------------------------------------------------------------ seger
def _seger_events(d, fs):
    """Rows (onset, duration, trial_type, list, item, serialpos, decode_serialpos, condition, start_offset, end_offset, num_correct)."""
    rows = []
    def g(e, k):
        if k not in e.dtype.names:
            return "n/a"
        v = e[k]
        while isinstance(v, np.ndarray) and v.dtype == object and v.size == 1:
            v = v.ravel()[0]
        if isinstance(v, np.ndarray):
            if v.dtype == object:
                return "|".join(str(np.asarray(t).ravel()[0]) if np.asarray(t).size else "" for t in v.ravel())
            if v.size == 0:
                return "n/a"
            if v.dtype.kind == "U":
                return str(v.ravel()[0])
            return v.ravel()[0].item() if v.size == 1 else "|".join(str(t) for t in v.ravel())
        return v
    for var, tt in (("encoding_itemLevel", "encoding_item"), ("encoding_listLevel", "encoding_list"),
                    ("retrieval_listLevel", "retrieval_list"), ("retrieval_itemLevel", "retrieval_item")):
        if var not in d:
            continue
        for e in d[var].ravel():
            so, eo = g(e, "start_offset"), g(e, "end_offset")
            if not isinstance(so, (int, float, np.integer, np.floating)):
                continue
            dur = (float(eo) - float(so)) / fs if isinstance(eo, (int, float, np.integer, np.floating)) else "n/a"
            rows.append([round((float(so) - 1) / fs, 6), round(dur, 6) if dur != "n/a" else "n/a", tt, g(e, "list"), g(e, "item"), g(e, "serialpos"),
                         g(e, "decode_serialpos"), g(e, "condition"), so, eo, g(e, "numCorrect")])
    rows.sort(key=lambda r: (r[0], r[2]))
    return rows


def seger():
    import io, zipfile
    S = f"{W23}/zen-16414852/sourcedata_zenodo"
    regions = {"Hippo": "hippocampus", "OFC": "orbitofrontal cortex", "PCC": "posterior cingulate cortex"}
    files = {}
    for zname in ("Hippo.zip", "OFC.zip", "PCC.zip"):
        z = zipfile.ZipFile(os.path.join(S, zname))
        for i in z.infolist():
            m = re.match(r"^(\w+)/subj_(\d+)_elec_(\d+)\.mat$", i.filename)
            if m:
                files.setdefault(int(m.group(2)), []).append((m.group(1), int(m.group(3)), zname, i.filename))
    SD = os.path.join(OUT, "sourcedata", "zenodo-16414853")
    recs, subl, src_ok = [], [], True
    for sn in sorted(files):
        sub = f"sub-{sn}"; subl.append(sub)
        D = os.path.join(OUT, sub, "ieeg"); os.makedirs(D, exist_ok=True)
        chans = []; evref = None; ev_same = True; n = None
        for reg, el, zname, member in sorted(files[sn], key=lambda t: (t[1], t[0])):
            b = zipfile.ZipFile(os.path.join(S, zname)).read(member)
            nb, _ = scrub_mat_header(b)
            dst = os.path.join(SD, reg, os.path.basename(member)); os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, "wb").write(nb); src_ok &= (len(nb) == len(b) and nb[116:] == b[116:])
            d = sio.loadmat(io.BytesIO(b), squeeze_me=False, struct_as_record=True)
            x = np.asarray(d["EEG_SESSION"], dtype=np.float64).ravel()
            ev = _seger_events(d, 1000.0)
            if evref is None:
                evref = ev
            elif [repr(r) for r in ev] != [repr(r) for r in evref]:  # repr: NaN fields compare equal
                ev_same = False
            chans.append((f"elec{el}", reg, x))
        lens = sorted(set(len(c[2]) for c in chans))
        groups = [[c for c in chans if len(c[2]) == L] for L in lens]
        for gi, grp in enumerate(groups):
            fs = 1000.0
            nch = len(grp); ns = len(grp[0][2])
            ents = f"{sub}_task-ordermemory" + (f"_run-{gi + 1}" if len(groups) > 1 else "")
            stem = ents + "_ieeg"
            X = np.empty((ns, nch), dtype="<f4")
            for j, (_, _, x) in enumerate(grp):
                X[:, j] = x
            X.tofile(os.path.join(D, stem + ".eeg"))
            names = [c[0] for c in grp]
            write_vhdr(os.path.join(D, stem), nch, fs, names, ["n/a"] * nch,
                       comment=f"dep1023_conv.py: Zenodo 16414853 subj_{sn} EEG_SESSION per electrode, float32 (release float64 kept in sourcedata)")
            back = np.fromfile(os.path.join(D, stem + ".eeg"), dtype="<f4").reshape(ns, nch)
            rt = all(np.array_equal(back[:, j], grp[j][2].astype("<f4"), equal_nan=True) for j in range(nch))
            maxrel = max(float(np.nanmax(np.abs(back[:, j].astype(np.float64) - grp[j][2]))) / (float(np.nanmax(np.abs(grp[j][2]))) or 1.0) for j in range(nch))
            raw = mne.io.read_raw_brainvision(os.path.join(D, stem + ".vhdr"), preload=False)
            mne_ok = mne_check(raw, ns, nch, raw.get_data(start=0, stop=min(ns, 5000)), back[:min(ns, 5000)].T)
            wtsv(os.path.join(D, ents + "_events.tsv"), ["onset", "duration", "trial_type", "list", "item", "serialpos", "decode_serialpos", "condition",
                                                          "start_offset", "end_offset", "num_correct"], evref or [])
            wtsv(os.path.join(D, ents + "_channels.tsv"), COLS,
                 [[nm, "SEEG", "n/a", "n/a", "n/a", fs, "n/a", reg, "good", "n/a", f"release electrode {nm[4:]} in {reg}.zip ({regions[reg]})"] for nm, reg, _ in grp])
            wjson(os.path.join(D, stem + ".json"), {
                "TaskName": "ordermemory",
                "TaskDescription": "List-learning order-memory task (Seger et al. 2025, 'Precise temporal dynamics of ripple events support order memory in human hippocampal-cortical circuits'): items encoded in lists (structured or scrambled condition) and later recalled; event windows from the release event structures",
                "SamplingFrequency": fs, "PowerLineFrequency": 60, "SoftwareFilters": "n/a",
                "iEEGReference": "not stated in the release", "iEEGGround": "n/a",
                "iEEGPlacementScheme": "intracranial electrodes implanted for epilepsy monitoring; the release gives only the electrodes in hippocampus, orbitofrontal cortex and posterior cingulate cortex",
                "SEEGChannelCount": nch, "ECOGChannelCount": 0, "RecordingType": "continuous", "RecordingDuration": round(ns / fs, 6)})
            recs.append(dict(subject=sub, stem=stem, nch=nch, n=ns, fs=fs, dur_s=ns / fs, regions=sorted(set(c[1] for c in grp)), events=len(evref or []),
                             events_identical_across_electrodes=ev_same, roundtrip_f32=rt, max_rel_err_vs_f64=maxrel, mne_ok=mne_ok))
            print(stem, nch, ns, "rt", rt, "mne", mne_ok, "maxrel %.2e" % maxrel, "ev", len(evref or []), "ev_same", ev_same, flush=True)
        el = [(c[0], c[1]) for c in chans]
        wtsv(os.path.join(D, f"{sub}_space-Other_electrodes.tsv"), ["name", "x", "y", "z", "size", "group", "region_release"],
             [[nm, "n/a", "n/a", "n/a", "n/a", reg, regions[reg]] for nm, reg in el])
        wjson(os.path.join(D, f"{sub}_space-Other_electrodes.json"), {"SpatialReference": "none: the release has no electrode coordinates",
                                                                       "region_release": {"Description": "region of the release zip file holding this electrode"}})
        wjson(os.path.join(D, f"{sub}_space-Other_coordsystem.json"), {"iEEGCoordinateSystem": "Other", "iEEGCoordinateUnits": "n/a",
                                                                        "iEEGCoordinateSystemDescription": "No coordinates in the release; only the region of each electrode (zip file name). x, y, z = n/a."})
    shutil.copy2(os.path.join(S, "MatlabCode.zip"), os.path.join(SD, "MatlabCode.zip"))
    wtsv(os.path.join(OUT, "participants.tsv"), ["participant_id", "release_id", "n_electrodes"],
         [[f"sub-{sn}", f"subj_{sn}", len(files[sn])] for sn in sorted(files)])
    wjson(os.path.join(OUT, "participants.json"), {"release_id": {"Description": "subject code in the release file names"},
                                                   "n_electrodes": {"Description": "number of electrode files of this subject in the release (Hippo + OFC + PCC)"}})
    wjson(os.path.join(OUT, "task-ordermemory_events.json"), {
        "trial_type": {"Levels": {"encoding_item": "one item at encoding (release encoding_itemLevel)", "encoding_list": "one list at encoding (release encoding_listLevel)",
                                  "retrieval_list": "one list at retrieval (release retrieval_listLevel)", "retrieval_item": "one item at retrieval (release retrieval_itemLevel, when present)"}},
        "list": {"Description": "release field list"}, "item": {"Description": "release field item (the presented word)"},
        "serialpos": {"Description": "serial position of the item at encoding (release)"}, "decode_serialpos": {"Description": "serial position of the item at retrieval (release)"},
        "condition": {"Description": "behavioural classification of the item, or of all items of the list joined with | (release field condition)"},
        "start_offset": {"Description": "release start_offset: sample of EEG_SESSION where the event begins (1-based, MATLAB); onset = (start_offset - 1) / 1000"},
        "end_offset": {"Description": "release end_offset: sample where the event ends; duration = (end_offset - start_offset) / 1000"},
        "num_correct": {"Description": "release numCorrect: number of items of the list classified as correct (list-level rows)"}})
    hrs = sum(r["dur_s"] for r in recs) / 3600
    rec = "10.5281/zenodo.16414853 (concept 10.5281/zenodo.16414852)"
    wjson(os.path.join(OUT, "dataset_description.json"), {
        "Name": "Hippocampal, orbitofrontal and posterior cingulate iEEG during an order-memory task (Seger et al. 2025) - private NEMAR copy",
        "BIDSVersion": "1.10.0", "DatasetType": "raw", "License": "CC-BY-4.0", "Authors": ["Seger, Sarah"],
        "HowToAcknowledge": "Cite the Zenodo record doi:10.5281/zenodo.16414853 (Seger S, 2025) and Seger et al., 'Precise temporal dynamics of ripple events support order memory in human hippocampal-cortical circuits'.",
        "ReferencesAndLinks": ["https://doi.org/10.5281/zenodo.16414853"],
        "SourceDatasets": [{"DOI": "doi:10.5281/zenodo.16414853", "URL": "https://zenodo.org/records/16414853"}],
        "GeneratedBy": [{"Name": "dep1023_conv.py", "Description": "Per-electrode EEG_SESSION vectors combined per subject into BrainVision float32 runs; release MAT files kept in sourcedata/. Code in code/."}]})
    open(os.path.join(OUT, "README"), "w").write(f"""# iEEG in hippocampus, OFC and PCC during an order-memory task (Seger et al. 2025) - PRIVATE NEMAR COPY

{PRIV.format(rec=rec)}

## Source and licence
- Zenodo: Sarah Seger, "Precise temporal dynamics of ripple events support order memory in human hippocampal-cortical circuits"
  (2025), doi:10.5281/zenodo.16414853 (concept record 10.5281/zenodo.16414852). Licence stated by the record: "Creative Commons
  Attribution 4.0 International" (CC-BY-4.0).
- Record text: "This dataset contains intra-cranial EEG (iEEG) recordings related to the paper ... Each '.mat' file has the
  data for a single electrode. The name of the file gives the subject ID number and the specific electrode number ...
  'EEG_SESSION': contains the raw EEG over the entire experimental session (sampled at 1000 Hz)."

## Contents
- {len(subl)} subjects (`sub-<N>` = release `subj_<N>`), one continuous session each ({len(recs)} runs), {hrs:.2f} h in total.
  Only the electrodes the authors analysed are released: hippocampus (`Hippo.zip`), orbitofrontal cortex (`OFC.zip`) and
  posterior cingulate cortex (`PCC.zip`); channel `elec<N>` = release electrode number N, `group` = release region.
- Values: float32 (each value equals the float32 cast of the release float64 value, checked for every channel). The release
  values are float64 that are not multiples of an ADC step, so some processing (for example re-referencing or rescaling) was
  probably applied before release, although the record calls them raw; units and reference are not stated (`n/a`). The
  release MAT files are kept in `sourcedata/zenodo-16414853/<region>/` (only the MAT text-header creation day set to 01;
  data bytes identical), with the authors' ripple-detection code (`MatlabCode.zip`).
- `events.tsv`: every row of the release event structures (`encoding_itemLevel`, `encoding_listLevel`,
  `retrieval_listLevel`), onset = (start_offset - 1) / 1000 s. The structures are identical in all electrode files of a
  subject (checked; see code/conversion_report.json).
- Electrodes: no coordinates in the release (x, y, z = n/a); region from the zip file.
""")
    open(os.path.join(OUT, ".bidsignore"), "w").write("code/\n")
    return recs, subl, hrs, src_ok


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fn = {"dubarry": dubarry, "basu": basu, "seger": seger}[MODE]
    recs, subs, hrs, src_ok = fn()
    os.makedirs(os.path.join(OUT, "code"), exist_ok=True)
    for f in (os.path.abspath(__file__), f"{R}/harness/b3w3_common.py"):
        shutil.copy(f, os.path.join(OUT, "code", os.path.basename(f)))
    json.dump(recs, open(os.path.join(OUT, "code", "conversion_report.json"), "w"), indent=0, default=str)
    ok = all(r["roundtrip_f32"] and r.get("mne_ok", True) for r in recs) and src_ok
    summ = dict(mode=MODE, runs=len(recs), subjects=subs, n_subjects=len(subs), hours=hrs, rt_all=ok, sourcedata_identical_after_header=src_ok)
    json.dump(summ, open(os.path.join(OUT, "code", "summary.json"), "w"), indent=1)
    print(json.dumps(summ))
    print("CONVERT_DONE" if ok else "CONVERT_RT_FAIL")
