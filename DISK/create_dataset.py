import os
import re
import glob
import tqdm
import shutil
import numpy as np
import scipy.io
import pandas as pd
import pickle
import h5py
import json
import gc
import logging
import hydra
import subprocess
import sys
import yaml
from collections import defaultdict
from omegaconf import DictConfig, OmegaConf
import warnings
from scipy.spatial.distance import pdist
from DISK.utils.dataset_utils import create_dataset_summary
from DISK.create_proba_missing_files import write_uniform_proba

CALMS21_KEYPOINTS = ['nose', 'left_ear', 'right_ear', 'neck', 'left_hip', 'right_hip', 'tail_base']
# MARS's own 7 top-view keypoints, in its own array order. Defined independently of
# CALMS21_KEYPOINTS on purpose: keypoint sets are NEVER mapped onto one another here. Each
# dataset keeps the skeleton it ships, and config_registry gives every distinct set its own
# config_NN inside the same h5 -- heterogeneous skeletons are the design, not something to
# normalise away, so nothing downstream needs these to agree. That the two happen to coincide
# is a fact about the recordings (MARS and CalMS21 come from the same top-view rig), not a
# coupling: change one and the other must not follow.
# The order was verified rather than assumed -- taking the heading vector (nose - neck) and the
# sign of the cross product with each keypoint offset, index 1 lies on the animal's right in
# 100% of well-tracked MARS frames (and 99.7% of CalMS21 frames), with 2/4/5 agreeing likewise.
# NOTE ON LEFT/RIGHT: these names follow the dataset's own published order. Under the usual
# y-down image-coordinate reading, the geometric test above puts index 1 on the animal's RIGHT,
# so either these labels are named in the image frame rather than the animal's, or the overhead
# view is handed differently than assumed (a mirrored rig would do it). DO NOT "fix" the names
# on the strength of the geometry alone: they match the upstream releases, they are consistent
# across every 2D cohort here, and renaming would break that agreement and silently change
# existing datasets. Settling it needs a keypoint overlay on one video frame. It matters only
# for anything that treats a side as anatomical -- left/right-aware augmentation or mirroring,
# or comparing a side to a 3D cohort like SDANNCE -- and not for imputation itself.
MARS_KEYPOINTS = ['nose', 'left_ear', 'right_ear', 'neck', 'left_hip', 'right_hip', 'tail_base']
# MARS ships a per-(frame, keypoint) detector confidence and no NaN whatsoever, so at 0.0 (kept
# here rather than exposed as a config knob) the cohort has zero missing data. Raising this turns
# low-confidence detections into genuine gaps for DISK to impute -- not interchangeable with
# DLC_LIKELIHOOD_THRESHOLD_DEFAULT, since MARS scores sit around a median of ~0.72 (roughly
# 6-12% fall below 0.5, 1-6% below 0.3), so 0.8 there would blank more than half the dataset.
# Deliberately not config-driven: this threshold needs per-dataset judgement, not a casual CLI
# override -- change it here if a run genuinely needs a different value.
MARS_SCORE_THRESHOLD_DEFAULT = 0.0
# dlc_csv/dlc_h5 only: DeepLabCut's own per-(frame, keypoint) confidence, blanked to NaN at or
# below this. Written into every output dataset's constants.py/h5 attrs as DLC_LIKELIHOOD_THRESHOLD
# regardless of file_type (DISK/impute_dataset.py reads it back from there), so this stays a
# module constant rather than per-run config for the same reason as MARS_SCORE_THRESHOLD_DEFAULT --
# not config-driven, change it here if a run genuinely needs a different value.
DLC_LIKELIHOOD_THRESHOLD_DEFAULT = 0.8
# SDANNCE rat23 skeleton, in the file's own joint order -- read out of the Label3D
# 'skeleton.joint_names' field shipped with the dataset rather than hardcoded from a paper.
SDANNCE_KEYPOINTS = ['Snout', 'EarL', 'EarR', 'SpineF', 'SpineM', 'SpineL', 'TailBase',
                     'ShoulderL', 'ElbowL', 'WristL', 'HandL', 'ShoulderR', 'ElbowR', 'WristR',
                     'HandR', 'HipL', 'KneeL', 'AnkleL', 'FootL', 'HipR', 'KneeR', 'AnkleR',
                     'FootR']
# MABe22 mouse-triplet keypoints, defined independently of CALMS21_KEYPOINTS/MARS_KEYPOINTS for
# the same reason (see the note above) even though the names coincide. The npy ships no names,
# so this order was checked against the geometry instead of taken on trust: ears (1,2), forepaws
# (4,5) and hindpaws (7,8) each come out on opposite sides of the nose->neck axis, and median
# distance from the neck grows monotonically along the tail chain (tail_base 44.9 px ->
# tail_middle 68.5 -> tail_tip 81.3). Same left/right convention as the NOTE above.
MABE22_MOUSE_KEYPOINTS = ['nose', 'left_ear', 'right_ear', 'neck', 'left_forepaw',
                          'right_forepaw', 'center_back', 'left_hindpaw', 'right_hindpaw',
                          'tail_base', 'tail_middle', 'tail_tip']
# One CalMS21 json file holds several top-level GROUPS -- a single annotator for task1, five
# annotation styles for task2, seven behaviour groups for task3 -- each holding many sequences
# x 2 mice. Every (group, sequence, mouse) is expanded into its own virtual "file path" (see
# expand_calms21_input_files below), so this cache avoids re-parsing the same json once per
# mouse. It deliberately holds only ONE file at a time: a full CalMS21 input set is ~8 GB of
# json on disk and several times that once parsed into Python objects, so retaining every file
# at once would exhaust memory. Both the expansion pass and the main per-file loop walk
# input_files in the same order, so one slot still means one parse per file per pass.
_calms21_json_cache = {}

def _load_calms21_sequences(json_path):
    """Return the raw {group_key: {seq_name: seq_data}} mapping for a CalMS21 json."""
    if json_path not in _calms21_json_cache:
        _calms21_json_cache.clear()
        with open(json_path, 'r') as opened_file:
            _calms21_json_cache[json_path] = json.load(opened_file)
    return _calms21_json_cache[json_path]

def expand_calms21_input_files(input_files):
    """
    A CalMS21 json file holds many (sequence, mouse) pairs rather than one continuous
    recording, unlike every other supported format. Expand each json path in input_files into
    one virtual path per (group, sequence, mouse) -- "{json_path}#{group_key}#{seq_name}#
    {mouse_idx}" -- mirroring each mouse as its own individual-mouse sample (doubling the
    sequence count), matching the convention already used in results/big_picture/visu.py.
    All-NaN mice are dropped.

    EVERY top-level group is expanded, not just the first: task2's five annotator groups and
    task3's seven behaviour groups hold DISJOINT sequences (verified: zero sequence-name
    overlap between groups), so taking only the first group silently discarded 53% of the
    available mouse-sequences (272 of 584 for the six-file CalMS21 set). The group key is part
    of the virtual path because sequence names are only guaranteed unique within a group.
    """
    expanded = []
    for f in input_files:
        raw_data = _load_calms21_sequences(f)
        for group_key, sequences in raw_data.items():
            for seq_name, seq_data in sequences.items():
                raw_kpts = np.array(seq_data['keypoints'])
                for mouse_idx in range(raw_kpts.shape[1]):
                    if not np.all(np.isnan(raw_kpts[:, mouse_idx, :, :])):
                        expanded.append(f"{f}#{group_key}#{seq_name}#{mouse_idx}")
    return expanded

# PAIR-R24M ("PAIRS") markerDataset.csv holds three position variables per marker --
# centerOfmass, alignedPosition (egocentric, so SpineM is identically 0) and absolutePosition
# (arena coordinates). Only the absolute one is real 3D world data, which is what every other
# supported format provides, so that is the prefix we read.
PAIRS_MARKER_PREFIX = 'absolutePosition'

# Every open_and_extract_data branch returns coordinates in this fixed column order regardless
# of file_type, so 'x'/'y'/'z' names the same axis everywhere -- used by flatten_axis (below) to
# let a config say e.g. flatten_axis: z instead of the position-dependent flatten_axis: 2.
AXIS_NAME_TO_INDEX = {'x': 0, 'y': 1, 'z': 2}

# One MARS pose json is ~20 MB and is read once per mouse, so cache the parse. Single slot, for
# the same reason as _calms21_json_cache: the full MARS set is 132 sequences and holding every
# parsed one would be gigabytes for no benefit, since the main loop walks input_files in order.
_mars_json_cache = {}

def _load_mars_pose(json_path):
    """Return the raw {'keypoints': ..., 'scores': ..., ...} mapping for a MARS pose json."""
    if json_path not in _mars_json_cache:
        _mars_json_cache.clear()
        with open(json_path, 'r') as opened_file:
            _mars_json_cache[json_path] = json.load(opened_file)
    return _mars_json_cache[json_path]

def expand_mars_input_files(input_files):
    """
    MARS stores one sequence per DIRECTORY (pose json + annotations + the multi-GB .seq video),
    and each pose json holds TWO mice -- the resident and the intruder. Accept either a
    sequence directory, a split directory containing many of them (train/, validation/, test_1/,
    test_2/), or a pose json path directly, and expand to one virtual path per mouse:
    "{json_path}#{mouse_idx}".

    Listing the four split directories in input_files is therefore enough to pull in all 132
    sequences. Both pose file versions in the wild are matched ('*_pose_*.json' covers the
    v1_7 and v1_8 suffixes, which are mixed across splits).

    No data is read here: MARS keypoints contain no NaN at all, so unlike CalMS21 there is no
    all-NaN mouse to filter out, and the main loop's generic all-NaN skip covers it anyway if
    that ever changes. Mouse indices are emitted unconditionally and validated at extraction,
    where an out-of-range index raises and is logged by the main loop's handler.
    """
    expanded = []
    for f in input_files:
        if os.path.isdir(f):
            pose_files = sorted(glob.glob(os.path.join(f, '**', '*_pose_*.json'), recursive=True))
            if not pose_files:
                logging.error(f'[ERROR][CREATE_DATASET] No *_pose_*.json found under {f}, skipping.')
        else:
            pose_files = [f]
        for pose_file in pose_files:
            expanded.extend(f'{pose_file}#{mouse_idx}' for mouse_idx in range(2))
    return expanded

def expand_pairs_input_files(input_files):
    """
    One PAIR-R24M markerDataset.csv holds TWO animals side by side (columns
    absolutePosition_an1_* and absolutePosition_an2_*) rather than one continuous single-animal
    recording. Expand each csv path into one virtual path per animal -- "{csv_path}#{animal}" --
    mirroring each rat as its own sample, the same convention already used for CalMS21 mice in
    expand_calms21_input_files and in results/big_picture/visu.py.

    Only the header is read here (nrows=0), so this pass is essentially free -- these csvs are
    ~129 MB each and a full parse of all 40 would cost ~5 GB of I/O just to enumerate animals.
    Unlike the CalMS21 expansion this therefore does NOT drop all-NaN animals; that check needs
    the actual data and is done once, in the main per-file loop, where it is already loaded.
    It matters here: in 14 of the 40 recordings animal 2 is MARKERLESS (its rat id carries an
    'm' suffix -- SR4m/SR6m/SR11m) and every one of its marker columns is NaN.
    """
    expanded = []
    for f in input_files:
        header = pd.read_csv(f, nrows=0).columns
        animals = sorted({c.split('_')[1] for c in header
                          if c.startswith(f'{PAIRS_MARKER_PREFIX}_') and c.endswith(('_x', '_y', '_z'))})
        if not animals:
            logging.error(f'[ERROR][CREATE_DATASET] No {PAIRS_MARKER_PREFIX}_* columns in {f}, skipping.')
            continue
        expanded.extend(f'{f}#{animal}' for animal in animals)
    return expanded

# One SDANNCE session .mat is ~50-100 MB (90000 frames x 23 joints x 3 for each animal) and the
# full release is ~1400 of them, so never hold more than the one being read; m1 and m2 are read
# back to back, so a single slot still halves the I/O.
_sdannce_mat_cache = {}

def _load_sdannce_session(mat_path):
    """Return the 'sdannce' struct of one SDANNCE session mat."""
    if mat_path not in _sdannce_mat_cache:
        _sdannce_mat_cache.clear()
        _sdannce_mat_cache[mat_path] = scipy.io.loadmat(mat_path)['sdannce'][0, 0]
    return _sdannce_mat_cache[mat_path]

def expand_sdannce_input_files(input_files):
    """
    SDANNCE stores one recording session per .mat, holding a struct whose 'm1' and 'm2' fields
    are the two rats' 3D trajectories (T, 3, 23). Expand each session into one virtual path per
    animal -- "{mat_path}#m1" / "{mat_path}#m2".

    Accepts directories (the DVN_* folders) as well as file paths. Session mats sit alongside
    DANNCE project files that look similar but are not trajectories -- sparse Label3D
    hand-annotations (a few dozen labelled frames), COM files, per-camera parameters, network
    predictions -- so membership is decided by scipy.io.whosmat, which reads only the .mat
    variable directory and never the arrays: a file counts only if it actually contains an
    'sdannce' variable.

    'm2' is emitted unconditionally even though ~230 sessions are solo recordings (issoc=0)
    where it is empty: checking would mean loading ~100 GB of mats twice. Those come back as
    zero-length arrays and are dropped by the main loop's empty/all-NaN skip.

    '*-1.mat' files are skipped: re-exports of the same session as their non-suffixed
    counterpart (verified by content diff -- identical m1/m2 kinematics, only the downstream
    sz_joint tSNE annotation differs), so keeping them would inject literal duplicate frames
    into the dataset.
    """
    expanded = []
    for f in input_files:
        candidates = sorted(glob.glob(os.path.join(f, '**', '*.mat'), recursive=True)) \
            if os.path.isdir(f) else [f]
        n_before = len(expanded)
        for mat_path in candidates:
            if mat_path.endswith('-1.mat'):
                continue
            try:
                variables = [name for name, _, _ in scipy.io.whosmat(mat_path)]
            except Exception as e:
                logging.debug(f'[CREATE_DATASET] Skipping unreadable mat {mat_path}: {e}')
                continue
            if 'sdannce' not in variables:
                continue
            expanded.extend(f'{mat_path}#{field}' for field in ('m1', 'm2'))
        if os.path.isdir(f) and len(expanded) == n_before:
            logging.error(f'[ERROR][CREATE_DATASET] No sdannce session mat found under {f}, skipping.')
    return expanded

# MABe22 packs thousands of 1-minute clips into a handful of large .npy files (the train file
# alone is ~850 MB), so cache the parse; expansion and the main loop each walk it in order.
_mabe_npy_cache = {}

def _load_mabe_sequences(npy_path):
    """Return the {sequence_id: {'keypoints': ...}} mapping of one MABe22 npy."""
    if npy_path not in _mabe_npy_cache:
        _mabe_npy_cache.clear()
        _mabe_npy_cache[npy_path] = np.load(npy_path, allow_pickle=True).item()['sequences']
    return _mabe_npy_cache[npy_path]

def expand_mabe_input_files(input_files):
    """
    One MABe22 mouse .npy holds thousands of independent 1-minute clips, each with THREE mice,
    rather than one continuous recording. Expand into one virtual path per animal --
    "{npy_path}#{sequence_id}#{mouse_idx}".

    The distributed files (mouse_triplet_train, mouse_user_train, mouse_triplet_test,
    mouse_submission_keypoints) hold disjoint sequence ids -- verified, zero overlap between any
    pair -- so listing several of them cannot duplicate a clip into more than one partition.
    Clips are already 1800 frames each and are NOT continuous with one another, which is exactly
    why every clip becomes its own input file here.
    """
    expanded = []
    for f in input_files:
        sequences = _load_mabe_sequences(f)
        for seq_name, seq_data in sequences.items():
            n_animals = np.asarray(seq_data['keypoints']).shape[1]
            expanded.extend(f'{f}#{seq_name}#{mouse_idx}' for mouse_idx in range(n_animals))
    return expanded

# CRIM13's labels csv is small (a curated set of individually labelled frames, not continuous
# per-frame tracking -- a few thousand rows total), so cache the whole file grouped by sequence
# rather than the raw dataframe: the main loop and expansion pass both walk every (seq, mouse)
# pair in order, and re-grouping per lookup would repeat the same groupby for every mouse.
_crim13_csv_cache = {}

def _load_crim13_sequences(csv_path):
    """Return {seq_name: seq_df} for one CRIM13 labels csv, grouped by labelled-clip directory."""
    if csv_path not in _crim13_csv_cache:
        _crim13_csv_cache.clear()
        df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)
        # the left-most column holds paths like
        # "labeled-data_InD/012609_A29_Block12_BCma1_t/img00010035.png" -- the parent directory
        # names the clip that groups these individually labelled frames together.
        df['seq_name'] = [str(idx).split('/')[-2] for idx in df.index]
        _crim13_csv_cache[csv_path] = dict(list(df.groupby('seq_name')))
    return _crim13_csv_cache[csv_path]

def expand_crim13_input_files(input_files):
    """
    One CRIM13 labels csv (labels_InD.csv / labels_OOD.csv) pools together labelled frames from
    MANY clips, each holding TWO mice (resident/black, intruder/white). Expand each csv into one
    virtual path per (clip, mouse): "{csv_path}#{seq_name}#{mouse}", mouse in ('black', 'white').
    """
    expanded = []
    for f in input_files:
        sequences = _load_crim13_sequences(f)
        for seq_name in sequences:
            expanded.extend(f'{f}#{seq_name}#{mouse}' for mouse in ('black', 'white'))
    return expanded

def _provenance_label(f, file_type):
    """
    Short but unambiguous source name, stored as the h5 'file_N' attr. For calms21_json, f is a
    virtual path whose seq_name itself contains '/' (e.g. 'task1/train/mouse079_...'), so a
    plain os.path.basename would silently drop both the json file and the group key -- and two
    groups can reuse a sequence name. Keep the whole virtual path, minus the json's directory.
    For pairs_csv the basename is useless on its own -- every one of the 40 recordings is called
    'markerDataset.csv' and only the parent directory identifies the session -- so prepend the
    parent directory. The result matches the 'File' column written by
    results/big_picture/visu.py, so provenance labels join directly against the cohort metadata
    TSVs.
    """
    if file_type == 'calms21_json' and '#' in f:
        json_path, rest = f.split('#', 1)
        return f'{os.path.basename(json_path)}#{rest}'
    if file_type == 'pairs_csv' and '#' in f:
        csv_path, animal = f.rsplit('#', 1)
        return f'{os.path.basename(os.path.dirname(csv_path))}_{os.path.basename(csv_path)}_{animal}'
    if file_type == 'mars_json' and '#' in f:
        # the json basename already carries mouse id + date + time, so it is unique on its own
        json_path, mouse_idx = f.rsplit('#', 1)
        return f'{os.path.basename(json_path)}#{mouse_idx}'
    if file_type in ('sdannce_mat', 'mabe_npy') and '#' in f:
        # sdannce_mat: "{session}.mat#m1"; mabe_npy: "{file}.npy#{sequence_id}#{mouse_idx}".
        # Both basenames are unique across the release, so only the directory is dropped.
        source_path, rest = f.split('#', 1)
        return f'{os.path.basename(source_path)}#{rest}'
    if file_type == 'crim13_csv' and '#' in f:
        # "{csv_path}#{seq_name}#{mouse}" -- both csvs (InD/OOD) are called labels_*.csv, so
        # keep the basename too, not just seq_name#mouse.
        csv_path, rest = f.split('#', 1)
        return f'{os.path.basename(csv_path)}#{rest}'
    return os.path.basename(f)

_SDANNCE_SESSION_RE = re.compile(r'^(.+?)_[A-Za-z0-9]+_(\d{8})_(\d+)_[A-Za-z0-9]+\.mat$')

def _sdannce_session_key(mat_path):
    """
    Normalize a SDANNCE session .mat path to the physical RECORDING it belongs to, not the
    file. A social session is commonly exported as TWO separate .mat files, one per
    participant (e.g. CNTNAP_M6_20210831_0751_S.mat and CNTNAP_M2_20210831_0751_S.mat) --
    verified: same date, same recording uid (0751), m1/m2 swapped between the two files
    (ratid=M6/ratp_id=M2 in one, ratid=M2/ratp_id=M6 in the other). Grouping by raw mat_path
    (as compute_partition_groups used to) treats these as two unrelated files, so the SAME
    session's frames could land in different train/val/test partitions -- confirmed on the
    CNTNAP2 cohort: 19 of 52 reciprocal file-pairs (36.5%) split across partitions. Dropping
    the per-participant ratid token from the filename (<prefix>_<ratid>_<date>_<uid>_<L|S>.mat)
    collapses both files of one session onto the same key, same as m1/m2 already share within
    one file.

    Falls back to the raw path when the filename doesn't match this cohort's naming
    convention -- safe: that file just doesn't get merged with a reciprocal export it might
    have, no worse than the old behavior.
    """
    base = os.path.basename(mat_path)
    m = _SDANNCE_SESSION_RE.match(base)
    if not m:
        return mat_path
    prefix, date, uid = m.groups()
    return os.path.join(os.path.dirname(mat_path), f'{prefix}_{date}_{uid}')

def compute_partition_groups(input_files, file_type):
    """
    Map each entry in input_files to a partition-group index, so train/val/test assignment
    (group_index % 10, see the main per-file loop) is computed per GROUP rather than per raw
    file -- ensuring files that must stay together in the same split land in the same
    partition. For calms21_json, both mice of one sequence share a virtual-path prefix
    ("{json_path}#{group_key}#{seq_name}") and are grouped together, so a sequence's two mice
    never get split across train/val/test. pairs_csv and mars_json work the same way: both
    animals share the source-file prefix, which matters more there than anywhere else -- the two
    animals are in the same arena at the same timestamps, so letting an1 land in train and an2
    in test would leak the test session's behaviour (and its social interaction partner)
    straight into training. sdannce_mat keys on _sdannce_session_key rather than the raw
    mat_path, since one session's two participants are often exported as two different files
    (see that function) -- keying on mat_path alone would only catch m1/m2 within a single
    file, not across the pair. When sequential is false, this group index picks the WHOLE group's
    single partition (group_index % 10, see the main per-file loop) -- the group never gets time-
    sliced at all. When sequential is true, the main loop instead uses this same group index to
    key group_split_boundaries, so every animal in the group gets IDENTICAL 70/15/15 time cutoffs
    instead of each computing its own from its own (NaN-modality-dependent) row count -- see the
    note by group_split_boundaries for why per-animal cutoffs would otherwise drift apart.
    Every other format has exactly one file per group (group
    index == position among input_files), so this is a no-op there -- identical behavior to
    using i_file directly.
    """
    group_key_to_index = {}
    groups = []
    for f in input_files:
        if file_type == 'sdannce_mat':
            key = _sdannce_session_key(f.rsplit('#', 1)[0])
        elif file_type in ('calms21_json', 'pairs_csv', 'mars_json', 'mabe_npy', 'crim13_csv'):
            key = f.rsplit('#', 1)[0]
        else:
            key = f
        if key not in group_key_to_index:
            group_key_to_index[key] = len(group_key_to_index)
        groups.append(group_key_to_index[key])
    return groups

def chop_coordinates_in_timeseries(time_vect: np.array,
                                   coordinates: np.array,
                                   stride: int = 1,
                                   length: int = 1,
                                   th_std: float = 0):
    """
    :param time_vect: 1D numpy array
    :param coordinates: 3D numpy array (timepoints, keypoints, 3)
    Should be in _cfg:
    :param length: in timepoints
    :param stride: in timepoints
    :param th_std: to remove sequences that are too flat (used for DF3D)

    :return:
    dataset: numpy array of chopped sequences
    lengths: 1D numpy array of lengths of these sequences
    times: 1D numpy array of the starting timepoint of these sequences
    """

    # gap_positions[k] = k means time_vect[k+1] - time_vect[k] > 1, i.e. a gap sits between
    # compact indices k and k+1. Segments are built directly as (start, end) index pairs rather
    # than via a "+1 past this breakpoint" convention applied uniformly to every entry -- the old
    # version prepended a sentinel breakpoint of 0 to mark the sequence start and then added +1
    # to EVERY breakpoint including that sentinel, which is only correct for a real gap (where
    # breakpoints[k] is the LAST index before the gap, so +1 reaches the next segment's first
    # index). The sentinel 0 already IS the first segment's first index, so +1 silently dropped
    # every sequence's very first valid frame from its first segment. Building segment_starts/
    # segment_ends explicitly sidesteps that: no shared offset that means different things
    # depending on which entry it's applied to, and it stays correct even if a real gap happens
    # to sit at compact index 0 (a lone valid frame immediately followed by a gap).
    gap_positions = np.where(np.diff(list(time_vect)) > 1)[0]
    segment_starts = np.concatenate(([0], gap_positions + 1))
    segment_ends = np.concatenate((gap_positions + 1, [len(time_vect)]))
    good_segments = np.where(segment_ends - segment_starts >= length)[0]  # is the segment longer than our lower bound
    dataset = []
    lengths = []
    times = []
    if len(good_segments) == 0:
        logging.debug('No long enough segments.')
    for index_good_segment in good_segments:
        data = coordinates[segment_starts[index_good_segment]: segment_ends[index_good_segment]]

        i = 0
        while len(data) - i * stride > length:
            subdata = data[int(i * stride): int(i * stride) + length, ...]
            # Standard sub_std calc (ignores NaNs naturally if present, or works on standard 3D)
            std_calc_data = subdata[..., :3] if subdata.shape[-1] >= 3 else subdata
            with warnings.catch_warnings():
                # The np.any(~np.isnan(...)) guard only checks the WHOLE window has some real
                # data somewhere -- a single keypoint's own column can still be fully NaN within
                # it (common in real mocap with per-marker dropout), which is a legitimate
                # nanstd/nanmean-of-empty-slice case, not something to warn about per occurrence.
                warnings.simplefilter("ignore", category=RuntimeWarning)
                sub_std = np.max(np.nanmean(np.nanstd(std_calc_data, axis=0), axis=1)) if np.any(~np.isnan(std_calc_data)) else 0

            if th_std == 0 or (th_std > 0 and sub_std > th_std):
                times.append(time_vect[segment_starts[index_good_segment] + int(i * stride)])
                lengths.append(length)
                dataset.append(subdata.reshape(length, -1))
            i += 1
    dataset = np.array(dataset) if len(dataset) > 0 else np.array([])
    lengths = np.array(lengths) if len(lengths) > 0 else np.array([])
    times = np.array(times) if len(times) > 0 else np.array([])
    return dataset, lengths, times


def find_hole_nan(mask):
    # data shape (time, columns)
    out = []
    for ic in range(mask.shape[1]):
        start = 0
        while start < mask.shape[0]:
            if not np.any(np.isnan(mask[start:, ic])):
                break
            index_start_nan = np.where(np.isnan(mask[start:, ic]))
            start += index_start_nan[0][0]
            if np.any(~(np.isnan(mask[start:, ic]))):
                length_nan = np.where(~(np.isnan(mask[start:, ic])))[0][0]
            else:
                # the nans go until the end of the vector
                length_nan = mask.shape[0] - start
            out.append((start, length_nan, ic))
            start = start + length_nan
    return out  # returns a list of tuples (start, length_nan, keypoint_name)


def open_and_extract_data(f, file_type, dlc_likelihood_threshold=DLC_LIKELIHOOD_THRESHOLD_DEFAULT, mars_score_threshold=MARS_SCORE_THRESHOLD_DEFAULT):
    """
    :args f: (str) path to data file

    Supported formats:
       - .mat from QUALISYS software
       - .csv format with 3 columns per keypoints with names {kp}_x, {kp}_y, {kp}_z
       - calms21_json: CalMS21 (2D, 7 keypoints per mouse); f must be a virtual path produced
         by expand_calms21_input_files, not a raw .json path
       - pairs_csv: PAIR-R24M (3D, 12 markers per rat); f must be a virtual path produced by
         expand_pairs_input_files, not a raw .csv path
       - mars_json: MARS (2D top view, 7 keypoints per mouse); f must be a virtual path produced
         by expand_mars_input_files, not a raw .json path
       - rodent3d_csv: Rodent3D (3D, single animal per file); f is a raw .csv path, semicolon
         delimited, one column per keypoint holding a stringified "[x, y, z]" per frame
       - sdannce_mat: SDANNCE (3D, 23 joints per rat); f must be a virtual path produced by
         expand_sdannce_input_files, not a raw .mat path
       - mabe_npy: MABe22 mouse triplets (2D, 12 keypoints per mouse); f must be a virtual path
         produced by expand_mabe_input_files, not a raw .npy path
       - crim13_csv: CRIM13 (2D, 7 keypoints per mouse, resident-intruder pairs); f must be a
         virtual path produced by expand_crim13_input_files, not a raw .csv path

    If keypoints not found in file, then they will be named '0', '1', '2', ...

    :return data: numpy array of shape (timesteps, n_keypoints, 2D or 3D)
    :return keypoints: list of keypoint names as strings
    :return quality_mask: 1D bool array (timesteps,) marking the frames the SOURCE dataset
        itself vouches for, or None when the format ships no such annotation (every format
        except pairs_csv). Used only to keep unreliable frames out of the
        max_dist_bw_keypoints statistic -- it never filters the data itself.
    """
    quality_mask = None
    if file_type == 'mat_dannce':
        mat = scipy.io.loadmat(f)
        # for Rat7M dataset
        data = np.moveaxis(np.array(list(mat['mocap'][0][0])), 1, 0)
        keypoints = list(mat['mocap'][0][0].dtype.fields.keys())

    elif file_type == 'mat_qualisys':
        # for in house mouse data, QUALISYS software
        mat = scipy.io.loadmat(f)
        exp_name = [m for m in mat.keys() if m[:2] != '__'][0]  ## TOCHANGE
        data = np.moveaxis(mat[exp_name][0, 0]['Trajectories'][0, 0]['Labeled']['Data'][0, 0],
                           2, 0)
        keypoints = [label[0].replace('coordinate', 'coord') for label in
                     mat[exp_name][0, 0]['Trajectories'][0, 0]['Labeled']['Labels'][0, 0][0]]

        # very important
        # make sure the keypoints are always in the same order even if not saved so in the original files
        new_order = np.argsort(keypoints)
        keypoints = [keypoints[n] for n in new_order]
        data = data[:, new_order, :]

    elif file_type == 'simple_csv':
        ## for fish data from Liam
        df = pd.read_csv(f)  # columns time, keypoint_x, kp_y, kp_z
        # sort the keypoints with np.unique
        keypoints = list(np.unique([c.rstrip('_xyz') for c in df.columns if c.endswith('_x') or c.endswith('_y') or c.endswith('_z')]))
        columns = []
        for k in keypoints:
            columns.extend([k + '_x', k + '_y', k + '_z'])
        # get the columns corresponding to sorted keypoints so the data can be stacked
        data = df.loc[:, columns].values.reshape((df.shape[0], len(keypoints), -1))

    elif file_type == 'npy':
        ## for human MoCap files
        data = np.array(np.load(f))
        logging.info(f'[WARNING][CREATE_DATASET][OPEN_AND_EXTRACT_DATA function][NPY INPUT FILES] keypoints cannot be loaded from input files. '
                     f'Expected behavior: the columns correspond to the keypoints and are in fixed order')
        # WARNING - here no information about keypoint, so we expect that the columns match for every file
        keypoints = [f'{i:02d}' for i in range(data.shape[1])]

    elif file_type == 'df3d_pkl':
        ## for DeepFly data
        with open(f, 'rb') as openedf:
            pkl_content = pickle.load(openedf)
        data = pkl_content['points3d']
        logging.info(f'[WARNING][CREATE_DATASET][OPEN_AND_EXTRACT_DATA function][PKL INPUT FILES] keypoints cannot be loaded from input files. '
                     f'Expected behavior: the columns correspond to the keypoints and are in fixed order')
        keypoints = [f'{i:02d}' for i in range(data.shape[1])]

    elif file_type == 'dlc_csv':
        ## for csv from DeepLabCut
        df = pd.read_csv(f, header=[1, 2])
        keypoints = [bp for bp in df.columns.levels[0] if bp != 'bodyparts']
        keypoints.sort()
        coordinates = [c for c in df.columns.levels[1] if c != 'likelihood' and c != 'coords']
        likelihood_columns = []
        for k in keypoints:
            likelihood_columns.append((k, 'likelihood'))

        columns = []
        for k in keypoints:
            for c in coordinates:
                df.loc[df.loc[:, (k, 'likelihood')] <= dlc_likelihood_threshold, (k, c)] = np.nan
                columns.append((k, c))
        data = df.loc[:, columns].values.reshape((df.shape[0], len(keypoints), -1))

    elif file_type == 'dlc_h5':
        content = h5py.File(f)
        extracted_content = np.vstack([c[1] for c in content['df_with_missing']['table'][:]])
        mask_columns_likelihood = np.all((extracted_content <= 1) * (extracted_content >= 0), axis=0)
        likelihood_columns = extracted_content[:, mask_columns_likelihood] <= dlc_likelihood_threshold
        coordinates_columns = extracted_content[:, ~mask_columns_likelihood]
        n_dim = coordinates_columns.shape[1] / likelihood_columns.shape[1]
        assert int(n_dim) == n_dim
        n_dim = int(n_dim)
        for i_dim in range(n_dim):
            coordinates_columns[:, i_dim::n_dim][likelihood_columns] = np.nan
        data = coordinates_columns.reshape((coordinates_columns.shape[0], -1, n_dim))
        keypoints = [f'{i:02d}' for i in range(data.shape[1])]

    elif file_type == 'sleap_h5':
        ## compatibility with SLEAP analysis h5 files
        with h5py.File(f, 'r') as openedf:
            if 'tracks_3D_smooth' in openedf.keys():
                data = openedf['tracks_3D_smooth'][:]
                data = np.moveaxis(data, 1, 3)
                keypoints = [str(i) for i in range(data.shape[1])]
            else:
                data = openedf['tracks'][:].T
                keypoints = [n.decode() for n in openedf["node_names"][:]]

        if data.shape[3] > 1:
            new_keypoints = []
            for animal_id in range(data.shape[3]):
                new_keypoints.extend([f'animal{animal_id}_{k}' for k in keypoints])
            keypoints = new_keypoints
            data = np.moveaxis(data, 3, 1).reshape(data.shape[0], -1, data.shape[2])
        else:
            data = data[..., 0]

        new_order = np.argsort(keypoints)
        keypoints = [keypoints[n] for n in new_order]
        data = data[:, new_order]

    elif file_type == 'calms21_json':
        ## for CalMS21 (2D mouse social behavior); f is a virtual path produced by
        ## expand_calms21_input_files: "{json_path}#{group_key}#{seq_name}#{mouse_idx}"
        json_path, group_key, seq_name, mouse_idx = f.rsplit('#', 3)
        mouse_idx = int(mouse_idx)
        sequences = _load_calms21_sequences(json_path)[group_key]
        raw_kpts = np.array(sequences[seq_name]['keypoints'])
        # raw_kpts is (T, mouse, xy, keypoint) -- transpose the last two axes after slicing a
        # mouse so it becomes (T, keypoint, xy), matching this function's (timesteps,
        # n_keypoints, 2D or 3D) return convention.
        data = raw_kpts[:, mouse_idx, :, :].transpose(0, 2, 1)
        keypoints = CALMS21_KEYPOINTS.copy()

    elif file_type == 'pairs_csv':
        ## for PAIR-R24M (3D rat social behaviour); f is a virtual path produced by
        ## expand_pairs_input_files: "{csv_path}#{animal}"
        csv_path, animal = f.rsplit('#', 1)
        prefix = f'{PAIRS_MARKER_PREFIX}_{animal}_'
        header = pd.read_csv(csv_path, nrows=0).columns
        marker_columns = [c for c in header if c.startswith(prefix) and c.endswith(('_x', '_y', '_z'))]
        if not marker_columns:
            raise ValueError(f'No {prefix}* columns found in {csv_path}')
        # Sort the marker names so the keypoint axis is in the same order for every recording
        # AND for both animals -- an1 and an2 then share one keypoint config, so the two rats
        # pool into a single 12-keypoint dataset instead of two near-duplicate configs.
        keypoints = sorted({c[len(prefix):].rsplit('_', 1)[0] for c in marker_columns})
        coords = [c for c in ('_x', '_y', '_z') if f'{prefix}{keypoints[0]}{c}' in header]
        columns = [f'{prefix}{k}{c}' for k in keypoints for c in coords]
        # goodFrame_{animal} is PAIR-R24M's own per-frame quality flag: 1 when every marker's
        # z-scored position in the egocentric frame is within 4 SD. Read it in the same pass --
        # a second read of a 129 MB csv would cost as much as the first.
        goodframe_column = f'goodFrame_{animal}'
        wanted = columns + ([goodframe_column] if goodframe_column in header else [])
        # usecols keeps this to 37 of the 157 columns; read_csv returns them in FILE order, so
        # reindex by `columns` before reshaping or the coordinates would be silently scrambled.
        df = pd.read_csv(csv_path, usecols=wanted)
        data = df[columns].values.reshape((-1, len(keypoints), len(coords)))
        if goodframe_column in header:
            quality_mask = df[goodframe_column].values.astype(bool)

    elif file_type == 'mars_json':
        ## for MARS (2D top-view mouse social behaviour); f is a virtual path produced by
        ## expand_mars_input_files: "{json_path}#{mouse_idx}"
        json_path, mouse_idx = f.rsplit('#', 1)
        mouse_idx = int(mouse_idx)
        pose = _load_mars_pose(json_path)
        raw_kpts = np.array(pose['keypoints'])
        if mouse_idx >= raw_kpts.shape[1]:
            raise ValueError(f'{json_path} holds {raw_kpts.shape[1]} animal(s), no index {mouse_idx}')
        # raw_kpts is (T, mouse, xy, keypoint) -- exactly CalMS21's layout -- so transpose the
        # last two axes after slicing a mouse to get (T, keypoint, xy).
        data = raw_kpts[:, mouse_idx, :, :].transpose(0, 2, 1).astype(float)
        keypoints = MARS_KEYPOINTS.copy()
        if mars_score_threshold > 0 and 'scores' in pose:
            # MARS ships a per-(frame, keypoint) detector confidence and NO NaN at all, so
            # without this the cohort has zero missing data. Thresholding turns low-confidence
            # detections into genuine gaps -- the thing DISK is meant to impute -- and, as a
            # side effect, keeps them out of max_dist_bw_keypoints, since the pdist there
            # already drops NaN points.
            # Pick the threshold deliberately: scores here sit around a median of ~0.72, so the
            # dlc_likelihood_threshold default of 0.8 would blank over half the dataset. That is
            # why this is a separate knob, defaulting to 0.0 (keep everything).
            scores = np.array(pose['scores'])[:, mouse_idx, :]
            data[scores < mars_score_threshold] = np.nan

    elif file_type == 'rodent3d_csv':
        ## for Rodent3D (3D, single animal per file); every keypoint column holds a
        ## stringified list "[x, y, z]", or a non-bracketed value (e.g. blank/NaN) for a
        ## missing frame -- rows without a leading '[' are left as NaN rather than parsed.
        df = pd.read_csv(f, sep=';')
        keypoints = [c for c in df.columns if c and 'Unnamed' not in c and c.lower() != 'behaviour']

        n_frames = len(df)
        data = np.full((n_frames, len(keypoints), 3), np.nan)
        for i, kp in enumerate(keypoints):
            raw_col = df[kp].astype(str)
            valid_mask = raw_col.str.startswith('[')
            if valid_mask.any():
                parsed_coords = raw_col[valid_mask].str.strip('[]').str.split(',', expand=True).astype(float).values
                data[valid_mask, i, :parsed_coords.shape[1]] = parsed_coords

    elif file_type == 'sdannce_mat':
        ## for SDANNCE (3D rat social behaviour, 23 joints); f is a virtual path produced by
        ## expand_sdannce_input_files: "{mat_path}#m1" or "#m2"
        mat_path, field = f.rsplit('#', 1)
        session = _load_sdannce_session(mat_path)
        raw = np.array(session[field], dtype=float)
        keypoints = SDANNCE_KEYPOINTS.copy()
        if raw.size == 0:
            # solo session (issoc=0): m2 exists but is empty. Return a well-shaped empty array
            # so the main loop's skip drops it quietly instead of this raising per session.
            data = np.empty((0, len(keypoints), 3))
        else:
            # stored (T, 3, 23) -- coordinates before joints, like CalMS21/MARS -- so transpose
            # the last two axes to reach the (timesteps, n_keypoints, dims) convention.
            data = raw.transpose(0, 2, 1)

    elif file_type == 'mabe_npy':
        ## for MABe22 mouse triplets (2D top view, 12 keypoints x 3 mice); f is a virtual path
        ## produced by expand_mabe_input_files: "{npy_path}#{sequence_id}#{mouse_idx}"
        npy_path, seq_name, mouse_idx = f.rsplit('#', 2)
        sequences = _load_mabe_sequences(npy_path)
        raw_kpts = np.asarray(sequences[seq_name]['keypoints'])
        # NOTE raw_kpts is (T, mouse, keypoint, xy) -- the last two axes are ALREADY in the
        # order this function returns, unlike CalMS21/MARS/SDANNCE which put coordinates first.
        # Do not add a transpose here; it would silently swap keypoints and dimensions.
        # Stored as int32 pixel coordinates, so cast for the NaN-based machinery downstream.
        data = raw_kpts[:, int(mouse_idx), :, :].astype(float)
        keypoints = MABE22_MOUSE_KEYPOINTS.copy()

    elif file_type == 'crim13_csv':
        ## for CRIM13 (2D top-view resident-intruder mouse pairs, 7 keypoints per mouse); f is a
        ## virtual path produced by expand_crim13_input_files: "{csv_path}#{seq_name}#{mouse}"
        csv_path, seq_name, mouse = f.rsplit('#', 2)
        seq_df = _load_crim13_sequences(csv_path)[seq_name]
        annotator = seq_df.columns.levels[0][0]
        # CRIM13 keeps its OWN keypoint names (nose, right_ear, left_ear, top_of_neck,
        # right_rear_knee, left_rear_knee, base_of_tail) -- never rewritten onto CalMS21
        # equivalents, per the same "never map keypoint sets" rule as MARS_KEYPOINTS above.
        kp_cols = [bp for bp in seq_df.columns.levels[1] if bp.startswith(f'{mouse}_mouse')]
        keypoints = [k.replace(f'{mouse}_mouse_', '') for k in kp_cols]
        cols = [(annotator, k, c) for k in kp_cols for c in ('x', 'y')]
        data = seq_df[cols].values.reshape((len(seq_df), len(keypoints), 2)).astype(float)

    else:
        raise ValueError(f'File format not understood {f}, should be one of the following: mat_dannce, '
                         f'mat_qualisys, simple_csv, dlc_csv, npy, df3d_pkl, dlc_h5, sleap_h5, calms21_json, '
                         f'pairs_csv, mars_json, rodent3d_csv, sdannce_mat, mabe_npy, crim13_csv')

    keypoints = [k.replace(' ', '_') for k in keypoints]
    return data, keypoints, quality_mask


def max_dist_over_frames(data, quality_mask=None, n_sample=5000, seed=0):
    """
    Max pairwise distance between keypoints within a frame, over a random subsample of frames.

    This is the scale constant stored as the 'max_dist_bw_keypoints' h5 attr and used downstream
    by the NormalizeCube transform, so an outlier frame sets it for the whole dataset. When the
    source dataset tells us which frames it trusts, honour that: for PAIR-R24M, frames flagged
    goodFrame=0 include marker-tracking failures that put two markers of one rat ~50 cm apart,
    which is not anatomically possible. Measured on 30k frames of
    20210203_Recording_SR1_SR2_social_wvid: max 538.7 mm over all frames vs 280.0 mm over
    goodFrame=1 only, while the median is unchanged (164.4 vs 164.5 mm) -- so this drops the
    artifacts without shrinking the real range. Every frame >400 mm was goodFrame=0.

    Frames are subsampled (rather than all of them scanned) to keep this O(n_sample) per file,
    matching what _append_to_h5_partition already did. Returns None if no frame has 2+
    simultaneously-present keypoints, so the caller can fall back.
    """
    if quality_mask is not None:
        data = data[quality_mask[:len(data)]]
    if len(data) == 0:
        return None
    idx = np.random.RandomState(seed).choice(len(data), min(n_sample, len(data)), replace=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dists = []
        for frame in data[idx]:
            valid_points = frame[~np.isnan(frame).any(axis=1)]
            if len(valid_points) > 1:
                dists.append(np.max(pdist(valid_points)))
    return float(np.max(dists)) if dists else None


def _append_to_h5_partition(grp, config_name, keypoints_list, c_data, c_len=None, c_time=None, c_file=None, is_full_length=False, max_dist_override=None):
    cfg_grp = grp.require_group(config_name)
    if 'keypoints' not in cfg_grp.attrs:
        cfg_grp.attrs['keypoints'] = json.dumps(keypoints_list)

    if is_full_length:
        ds_idx = len([k for k in cfg_grp.keys() if k.startswith('X_')])
        cfg_grp.create_dataset(f'X_{ds_idx}', data=c_data, dtype=np.float32)
        cfg_grp.create_dataset(f'time_{ds_idx}', data=c_time, dtype=np.float64)
        cfg_grp.attrs[f'file_{ds_idx}'] = c_file
        
        # Compute max/min for this full-length array (K, T, C)
        new_max = np.nanmax(c_data, axis=(0, 1))  # shape (C,)
        new_min = np.nanmin(c_data, axis=(0, 1))  # shape (C,)
        
        # Extract a subsample of frames for distance calculation: (T, K, C)
        T = c_data.shape[1]
        idx = np.random.choice(T, min(1000, T), replace=False)
        subsample = c_data[:, idx, :].transpose(1, 0, 2)
        
    else:
        if 'X' not in cfg_grp:
            trailing = c_data.shape[1:]
            chunk_size = max(1, (1024 * 1024) // (np.prod(trailing) * 4))
            cfg_grp.create_dataset('X', shape=(0, *trailing), maxshape=(None, *trailing), chunks=(chunk_size, *trailing), dtype=np.float32)
            cfg_grp.create_dataset('lengths', shape=(0,), maxshape=(None,), chunks=(chunk_size,), dtype=np.int64)
        
        old_size = cfg_grp['X'].shape[0]
        n_new = c_data.shape[0]
        
        cfg_grp['X'].resize(old_size + n_new, axis=0)
        cfg_grp['X'][old_size:] = c_data
        
        cfg_grp['lengths'].resize(old_size + n_new, axis=0)
        cfg_grp['lengths'][old_size:] = c_len
        
        # Compute max/min for supervised data (N, K, T, C)
        new_max = np.nanmax(c_data, axis=(0, 1, 2))  # shape (C,)
        new_min = np.nanmin(c_data, axis=(0, 1, 2))  # shape (C,)
        
        # Extract a subsample of frames for distance calculation: (N*T, K, C)
        N, K_num, T, C = c_data.shape
        flat_data = c_data.transpose(0, 2, 1, 3).reshape(N * T, K_num, C)
        idx = np.random.choice(N * T, min(1000, N * T), replace=False)
        subsample = flat_data[idx]

    if 'max_dataset' not in cfg_grp.attrs:
        cfg_grp.attrs['max_dataset'] = new_max
        cfg_grp.attrs['min_dataset'] = new_min
    else:
        # Update with new extremes if this is not the first append
        old_max = cfg_grp.attrs['max_dataset']
        old_min = cfg_grp.attrs['min_dataset']
        cfg_grp.attrs['max_dataset'] = np.maximum(old_max, new_max)
        cfg_grp.attrs['min_dataset'] = np.minimum(old_min, new_min)
        
    # Calculate Max Pairwise Distance across valid keypoints. max_dist_override is supplied by
    # the caller for formats that ship a per-frame quality flag (see max_dist_over_frames): the
    # statistic is then computed once per file, on trusted frames only, in the original time
    # order -- which is why it cannot be recomputed here, where chopping has already reshuffled
    # frames into windows and the frame->quality correspondence is gone.
    if max_dist_override is not None:
        chunk_max_dist = max_dist_override
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dists = []
            for frame in subsample:
                # Filter out missing keypoints before computing pdist
                valid_points = frame[~np.isnan(frame).any(axis=1)]
                if len(valid_points) > 1:
                    dists.append(np.max(pdist(valid_points)))
            chunk_max_dist = np.max(dists) if len(dists) > 0 else 1.0

    # Store or update the absolute maximum distance in the group attributes
    if 'max_dist_bw_keypoints' not in cfg_grp.attrs:
        cfg_grp.attrs['max_dist_bw_keypoints'] = float(chunk_max_dist)
    else:
        cfg_grp.attrs['max_dist_bw_keypoints'] = max(cfg_grp.attrs['max_dist_bw_keypoints'], float(chunk_max_dist))

def write_constants_py(out_dir, kps, cfg, divider=3):
    constant_file_path = os.path.join(out_dir, 'constants.py')
    logging.info(f'Writing constants.py to {constant_file_path}...')
    with open(constant_file_path, 'w') as opened_file:
        txt = f"NUM_FEATURES = {len(kps) * divider}\n"
        txt += f"KEYPOINTS = {kps}\n"
        txt += f"N_KEYPOINTS = {len(kps)}\n"
        txt += f"DIVIDER = {divider}\n"
        txt += f"ORIG_FREQ = {cfg.original_freq}\n"
        txt += f"FREQ = {cfg.subsampling_freq}\n"
        txt += f"SEQ_LENGTH = {cfg.length}\n"
        txt += f"STRIDE = {cfg.stride}\n"
        txt += f"W_RESIDUALS = False\n"
        txt += f"FILE_TYPE = '{cfg.file_type}'\n"
        txt += f"DLC_LIKELIHOOD_THRESHOLD = {DLC_LIKELIHOOD_THRESHOLD_DEFAULT}\n"
        txt += f"RANDOMIZED_KEYPOINT_ORDER = {cfg.get('random_kp', False)}\n"
        txt += f"KEYPOINT_ORDER_SEED = {cfg.get('random_kp_seed', 42)}\n"
        opened_file.write(txt)

def write_constants_h5(h5_path, cfg, keypoints, extra=None, divider=3):
    extra = extra or {}
    attrs = {
        'NUM_FEATURES': len(keypoints) * divider,
        'KEYPOINTS': json.dumps(list(keypoints)),
        'N_KEYPOINTS': len(keypoints),
        'DIVIDER': divider,
        'ORIG_FREQ': cfg.original_freq,
        'FREQ': cfg.subsampling_freq,
        'SEQ_LENGTH': cfg.length,
        'STRIDE': cfg.stride,
        'W_RESIDUALS': False,
        'FILE_TYPE': cfg.file_type,
        'DLC_LIKELIHOOD_THRESHOLD': DLC_LIKELIHOOD_THRESHOLD_DEFAULT,
        'RANDOMIZED_KEYPOINT_ORDER': cfg.get('random_kp', False),
        'KEYPOINT_ORDER_SEED': cfg.get('random_kp_seed', 42),
    }
    attrs.update(extra)

    with h5py.File(h5_path, 'a') as h5f:
        for k, v in attrs.items():
            h5f.attrs[k] = v

def run_visual_skeleton(basedir, dataset_names, visual_skeleton_cfg):
    """
    Generate skeleton visualizations for already-created datasets. Shared by both the normal
    end-of-create_dataset flow and visual_skeleton.only's early-exit path (see create_dataset),
    so the two never drift out of sync.
    """
    logging.info("==================================================")
    logging.info("Starting automatic skeleton visualization...")

    from DISK.utils.visualize_transforms import generate_all_visualizations_for_dataset
    transform_names = list(visual_skeleton_cfg.get('transforms', []) or [])
    avg_mode = visual_skeleton_cfg.get('avg_mode', False)
    num_samples = visual_skeleton_cfg.get('num_samples', 50)
    seed = visual_skeleton_cfg.get('seed', None)

    for dataset_name in dataset_names:
        dataset_path = os.path.join(basedir, 'datasets', dataset_name)
        plots_dir = os.path.join(dataset_path, 'plots')
        try:
            out_files = generate_all_visualizations_for_dataset(
                dataset_path, transform_names, avg_mode, num_samples=num_samples,
                root_path=basedir, output_dir=plots_dir, seed=seed,
            )
            logging.info(f"Generated {len(out_files)} skeleton visualization(s) for {dataset_name}:")
            for out_file in out_files:
                logging.info(f"  {out_file}")
        except Exception as e:
            logging.error(f"[ERROR][CREATE_DATASET] Skeleton visualization failed for {dataset_name}: {e}")


@hydra.main(version_base=None, config_path="conf", config_name="conf_create_dataset")
def create_dataset(_cfg: DictConfig) -> None:
    basedir = hydra.utils.get_original_cwd()
    logging.info(f'[BASEDIR] {basedir}')
    outputdir = os.path.join(basedir, 'datasets', _cfg.dataset_name)

    visual_skeleton_cfg = _cfg.get('visual_skeleton', {})
    if visual_skeleton_cfg.get('only', False):
        # Skip dataset creation entirely (can take minutes) and just (re-)generate
        # visualizations for a dataset that already exists on disk -- e.g. to iterate on
        # visual_skeleton.transforms/avg_mode/num_samples without re-running the full pipeline.
        # NOTE: outputdir itself always exists by this point -- Hydra creates hydra.run.dir
        # (datasets/${dataset_name}) before create_dataset()'s body even runs -- so check for
        # actual dataset content (constants.py for npz, or a dataset_w-*.h5 file), not just
        # directory existence.
        has_npz_constants = os.path.exists(os.path.join(outputdir, 'constants.py'))
        has_h5_dataset = len(glob.glob(os.path.join(outputdir, 'dataset_w-*.h5'))) > 0
        if not (has_npz_constants or has_h5_dataset):
            raise FileNotFoundError(
                f"visual_skeleton.only=True but no dataset found at {outputdir} "
                f"(no constants.py or dataset_w-*.h5) -- create it first with visual_skeleton.only=False."
            )
        if not visual_skeleton_cfg.get('enabled', False):
            raise ValueError("visual_skeleton.only=True requires visual_skeleton.enabled=True as well.")
        logging.info(f"visual_skeleton.only=True: skipping dataset creation, "
                     f"visualizing existing dataset at {outputdir}")
        run_visual_skeleton(basedir, [_cfg.dataset_name], visual_skeleton_cfg)
        print('______ End of create_dataset (visual_skeleton.only) ______')
        return

    os.makedirs(outputdir, exist_ok=True)

    th_std = 0.2 if 'DF3D' in _cfg.dataset_name else 0
    logging.info(f'THRESHOLD TO REMOVE FLAT SAMPLES: {th_std}')

    # None (default) drops nothing. Accepts a single axis name ('z') or a list of them (['y',
    # 'z']) -- parsed once here rather than per file since the mapping itself never varies.
    flatten_axis_cfg = _cfg.get('flatten_axis', None)
    flatten_drop_indices = set()
    if flatten_axis_cfg is not None:
        axis_names = [flatten_axis_cfg] if isinstance(flatten_axis_cfg, str) else list(flatten_axis_cfg)
        try:
            flatten_drop_indices = {AXIS_NAME_TO_INDEX[name.lower()] for name in axis_names}
        except KeyError as bad_axis:
            raise ValueError(f"flatten_axis entries must be one of 'x'/'y'/'z', got {axis_names}") from bad_axis

    p_train_val_test = np.array([0, 0.7, 0.85, 1])
    nan_modalities = [0, 1, np.inf]
    nan_modalities_names = ['0', '1', 'all']
    partitions = ['train', 'val', 'test']

    dataset_format = _cfg.get('format', 'h5')  # Auto-default to h5, fallback to npz if requested
    # Empty/null (default) disables data_salad. A filename enables it AND names which yaml under
    # DISK/conf/ to read -- e.g. data_salad: data_salad.yaml, or a dataset-specific one -- rather
    # than a bare boolean that always pointed at the one hardcoded data_salad.yaml.
    data_salad_filename = _cfg.get('data_salad', None)
    use_data_salad = bool(data_salad_filename)

    file_to_source = {}
    if use_data_salad:
        ds_yaml_path = os.path.join(basedir, 'DISK', 'conf', data_salad_filename)
        if not os.path.exists(ds_yaml_path):
            raise FileNotFoundError(f"Expected to find {ds_yaml_path} but it does not exist.")
            
        with open(ds_yaml_path, 'r') as yaml_file:
            external_ds = yaml.safe_load(yaml_file).get('data_salad', {})
            
        input_files = []
        for src, files in external_ds.items():
            input_files.extend(files)
            for f in files:
                file_to_source[f] = src
        # Override input_files dynamically
        _cfg.input_files = input_files

    if _cfg.file_type == 'calms21_json':
        # A CalMS21 json file holds many sequences x 2 mice rather than one continuous
        # recording -- expand each configured json path into one virtual per-mouse-sequence
        # path before the main per-file loop below, which otherwise expects one input file to
        # be one continuous recording.
        _cfg.input_files = expand_calms21_input_files(_cfg.input_files)

    if _cfg.file_type == 'pairs_csv':
        # One PAIR-R24M markerDataset.csv holds two rats side by side -- expand each configured
        # csv path into one virtual per-animal path before the main per-file loop below, which
        # otherwise expects one input file to be one continuous single-animal recording.
        _cfg.input_files = expand_pairs_input_files(_cfg.input_files)

    if _cfg.file_type == 'mars_json':
        # One MARS pose json holds a resident and an intruder mouse, and sequences are laid out
        # one per directory -- expand configured directories (or json paths) into one virtual
        # per-mouse path before the main per-file loop.
        _cfg.input_files = expand_mars_input_files(_cfg.input_files)

    if _cfg.file_type == 'sdannce_mat':
        # One SDANNCE session mat holds both rats as separate struct fields -- expand each
        # session (or each configured DVN_* directory) into one virtual per-animal path.
        _cfg.input_files = expand_sdannce_input_files(_cfg.input_files)

    if _cfg.file_type == 'mabe_npy':
        # One MABe22 npy holds thousands of independent 1-minute clips x 3 mice -- expand into
        # one virtual path per (clip, mouse), since the clips are not continuous with each other.
        _cfg.input_files = expand_mabe_input_files(_cfg.input_files)

    if _cfg.file_type == 'crim13_csv':
        # One CRIM13 labels csv pools together labelled frames from many clips, each with a
        # resident and an intruder mouse -- expand into one virtual path per (clip, mouse).
        _cfg.input_files = expand_crim13_input_files(_cfg.input_files)

    # Initialize storage structures depending on format
    config_registry = {}
    if dataset_format == 'h5':
        generated_dataset_names = [_cfg.dataset_name]
        h5_files = {}
        for nan_name in nan_modalities_names:
            h5_path = os.path.join(outputdir, f'dataset_w-{nan_name}-nans.h5')
            h5_files[nan_name] = h5py.File(h5_path, 'w')
            for p in partitions:
                h5_files[nan_name].require_group(p)
                h5_files[nan_name].require_group(f'fulllength_{p}')
    else:
        generated_dataset_names = []          # <-- ONLY this line, delete the loop that follows it
        # Use nested defaultdicts for dynamic folder generation
        npz_ds = defaultdict(lambda: defaultdict(list))
        npz_len = defaultdict(lambda: defaultdict(list))
        npz_fl_data = defaultdict(lambda: defaultdict(list))
        npz_fl_time = defaultdict(lambda: defaultdict(list))
        npz_fl_maxlen = defaultdict(lambda: defaultdict(list))
        npz_fl_files = defaultdict(lambda: defaultdict(list))
        subds_to_keypoints = {}
        subds_to_files = defaultdict(list)
        subds_to_divider = {}

    canonical_keypoint_order = None
    old_keypoints = None
    observed_divider = None

    partition_groups = compute_partition_groups(_cfg.input_files, _cfg.file_type)
    group_to_ifiles = defaultdict(list)
    for i_f, g in enumerate(partition_groups):
        group_to_ifiles[g].append(i_f)
    # Process by GROUP rather than by raw file, so a paired-animal group (pairs_csv, sdannce_mat,
    # mars_json, calms21_json, mabe_npy, crim13_csv -- see compute_partition_groups) is handled as
    # a unit. Ordered by the group's first appearance so iteration order matches the original
    # input_files order for every non-grouped file_type, where each group is exactly one file.
    ordered_group_ids = sorted(group_to_ifiles.keys(), key=lambda g: group_to_ifiles[g][0])

    # Sanity-check bookkeeping only: group_cutoffs (below) targets a 70/15/15 split of VALID
    # FRAME count, not of actual CLIP count -- those two can diverge sharply when corruption is
    # spaced close to `length` frames apart, since every gap-free run then falls just short of
    # `length` and yields few or zero clips even from a stretch that is almost entirely NaN-free
    # by raw frame count. This counter doesn't change the split; it only lets the post-loop
    # summary below report the discrepancy instead of it being silently baked into the dataset.
    clip_ratio_check = {nan_name: {p: 0 for p in partitions} for nan_name in nan_modalities_names}

    pbar = tqdm.tqdm(ordered_group_ids, total=len(ordered_group_ids))
    for group_idx in pbar:
        if group_idx % 10 == 1:
            partition = 'val'
        elif group_idx % 10 == 2:
            partition = 'test'
        else:
            partition = 'train'

        # ---- Extract + preprocess every member of this group first (a "member" is one animal
        # for a paired format, or the group's single file otherwise). This has to happen before
        # any writing, because sequential mode (below) must see every member's NaN pattern before
        # it can pick ONE shared set of split boundaries for the whole group.
        members = []
        for i_file in group_to_ifiles[group_idx]:
            f = _cfg.input_files[i_file]
            try:
                data, keypoints, quality_mask = open_and_extract_data(f, _cfg.file_type)
            except Exception as e:
                logging.error(f"[ERROR] Failed to extract data from {f}: {e}")
                continue

            if data.shape[0] == 0 or np.all(np.isnan(data)):
                # An empty or entirely unlabelled track carries no signal but would still be
                # written out by the 'all'-nans modality below (which allows an unlimited number
                # of NaNs per timestep), producing full-length arrays that are pure NaN. Drop it
                # here, where the data is already in hand. This is how pairs_csv's 14 markerless
                # animals and sdannce_mat's ~230 solo sessions (empty 'm2') get excluded -- see
                # the expansion helpers, which cannot afford the check themselves.
                reason = 'empty' if data.shape[0] == 0 else 'entirely NaN (no labelled keypoint)'
                logging.info(f"[SKIP] {f}: track is {reason}, skipping.")
                continue

            begin = _cfg.discard_beginning * _cfg.original_freq if _cfg.discard_beginning > 0 else 0
            end = - _cfg.discard_end * _cfg.original_freq if _cfg.discard_end > 0 else len(data)
            # keep at most 3 coordinate columns (drops e.g. a Qualisys residual/confidence 4th
            # column); for genuinely 2D data (last dim < 3) this slice is a no-op, so it never
            # truncates real coordinates
            data = data[begin: end, :, :3]

            if flatten_drop_indices:
                # Drop the requested coordinate axis/axes via a straight orthographic projection
                # (no camera geometry -- just discard the column(s)) to turn e.g. 3D mocap into a
                # 2D dataset, for a controlled dimensionality-ablation experiment: pretrain on a
                # flatten_axis-projected 3D dataset and compare downstream 2D transfer against
                # pretraining on the same dataset left in 3D, isolating dimensionality from every
                # other confound (species, task, recording setup, dataset size all stay fixed).
                # Only axes this file actually has are dropped (e.g. requesting 'z' against a
                # file that's already 2D is a no-op for it), matching the defensive style of the
                # divider slice above rather than erroring on it.
                this_file_drops = {i for i in flatten_drop_indices if i < data.shape[-1]}
                if this_file_drops:
                    kept_axes = [c for c in range(data.shape[-1]) if c not in this_file_drops]
                    if not kept_axes:
                        raise ValueError(
                            f"flatten_axis={axis_names} would drop every coordinate channel of "
                            f"{f} (it only has {data.shape[-1]}) -- nothing would be left to impute.")
                    data = data[..., kept_axes]

            observed_divider = data.shape[-1]
            if quality_mask is not None:
                quality_mask = quality_mask[begin: end]

            if _cfg.drop_keypoints is not None:
                indices = [keypoints.index(k) for k in _cfg.drop_keypoints if k in keypoints]
                other_indices = [i for i in range(len(keypoints)) if i not in indices]
                data = data[:, other_indices]
                keypoints = [keypoints[i] for i in other_indices]

            if _cfg.get('random_kp', False):
                if canonical_keypoint_order is None:
                    rng = np.random.RandomState(_cfg.get('keypoint_order_seed', 42))
                    canonical_keypoint_order = list(keypoints)
                    rng.shuffle(canonical_keypoint_order)
                reorder_indices = [keypoints.index(k) for k in canonical_keypoint_order]
                data = data[:, reorder_indices]
                keypoints = [keypoints[i] for i in reorder_indices]

            kp_tuple = tuple(keypoints)
            if kp_tuple not in config_registry:
                config_registry[kp_tuple] = f"skeleton_{len(config_registry):02d}"
            config_name = config_registry[kp_tuple]

            sub_ds = None
            if dataset_format == 'npz':
                if use_data_salad:
                    src_name = file_to_source.get(f, "UnknownSource")
                    sub_ds = f"{src_name}_{config_name}"
                else:
                    sub_ds = "default"
                    if old_keypoints is None:
                        old_keypoints = list(keypoints)
                    elif len(set(old_keypoints).symmetric_difference(set(keypoints))) > 0:
                        raise ValueError(f'Legacy NPZ format requires uniform keypoints. Mismatch found in {f}')

                subds_to_keypoints[sub_ds] = keypoints
                subds_to_files[sub_ds].append(f)
                subds_to_divider[sub_ds] = observed_divider

            if _cfg.fill_gap > 0:
                flattened_data = data.reshape(data.shape[0], -1)
                out = find_hole_nan(flattened_data)
                for start, length, index_column in out:
                    if length <= _cfg.fill_gap and start > 0 and start + length < data.shape[0]:
                        interp = np.linspace(flattened_data[start - 1, index_column], flattened_data[start + length, index_column], length)
                        flattened_data[start: start + length, index_column] = interp
                data = flattened_data.reshape(data.shape)

            if _cfg.subsampling_freq < _cfg.original_freq:
                factor = int(_cfg.original_freq / _cfg.subsampling_freq)
                with warnings.catch_warnings():
                    # A subsampling window can be entirely NaN (a marker dropout lasting >=
                    # factor frames -- common in real mocap), which is a legitimate all-missing
                    # result nanmean should just pass through as NaN, not something to warn about
                    # on every single occurrence across thousands of files.
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    data = np.nanmean(data[:(len(data) // factor) * factor].reshape(-1, factor, data.shape[1], data.shape[2]), axis=1)
                if quality_mask is not None:
                    # a subsampled frame is an average of `factor` source frames, so trust it only
                    # if every frame that went into it was trusted
                    quality_mask = quality_mask[:(len(quality_mask) // factor) * factor].reshape(-1, factor).all(axis=1)

            if _cfg.get('trim_missing_edges', False):
                # Drop the fully missing frames (no keypoint observed) at the start and end of the recording:
                # the animal being put into / taken out of the arena, not tracking gaps during the session.
                observed = np.where(~np.isnan(data[..., 0]).all(axis=1))[0]
                first, last = int(observed[0]), int(observed[-1]) + 1
                if first > 0 or last < len(data):
                    logging.info(f'[TRIM] {f}: dropped {first} leading and {len(data) - last} trailing fully '
                                 f'missing frames of {len(data)}')
                data = data[first:last]
                if quality_mask is not None:
                    quality_mask = quality_mask[first:last]

            # Computed once per file, in original time order, on the frames the source dataset
            # vouches for -- see max_dist_over_frames. Passed down to every _append_to_h5_partition
            # call for this file so the scale constant is not set by tracking artifacts. None for
            # formats without a quality flag, which keeps their existing behaviour exactly.
            # Always used when available (currently only pairs_csv, via PAIR-R24M's
            # goodFrame_{animal} column) -- not config-driven, since computing this scale constant
            # from untrusted frames is never actually desirable, only ever a debugging fallback.
            max_dist_override = None
            if quality_mask is not None:
                max_dist_override = max_dist_over_frames(data, quality_mask)
                if max_dist_override is None:
                    logging.warning(f'[CREATE_DATASET] {f}: no usable trusted frame for '
                                    f'max_dist_bw_keypoints, falling back to all frames.')

            members.append(dict(f=f, data=data, keypoints=keypoints, config_name=config_name,
                                 sub_ds=sub_ds, max_dist_override=max_dist_override))

        if not members:
            continue

        # ---- Sequential mode: pick 70/15/15 cutoffs from the USABLE (non-NaN) frame count
        # POOLED across every member of this group, not from raw wall-clock length and not from
        # each member's own count independently. Pooling matters for two reasons: (1) applying ONE
        # shared cutoff to every member below guarantees that two paired animals sharing a
        # timestamp always land in the same partition -- independently-computed per-animal cutoffs
        # would only coincide by chance, which is what let the old per-file version leak a
        # session's shared timestamps across train/val/test. (2) Cutting by raw wall-clock time
        # instead would let corruption clustered in e.g. the first part of a recording starve
        # train of usable samples and skew the actual train/val/test ratio away from 70/15/15,
        # even though the TIME proportions look correct -- pooling by USABLE frame count avoids
        # that. With exactly one member (every non-paired file_type, and a paired group whose
        # partner was dropped as all-NaN) this reduces to "70% of this file's own usable rows",
        # identical to the original single-file behaviour.
        group_cutoffs = {}
        if _cfg.sequential:
            group_len = max(m['data'].shape[0] for m in members)
            for nb_allowed_nans, nan_name in zip(nan_modalities, nan_modalities_names):
                pooled_valid = np.zeros(group_len, dtype=np.int64)
                for m in members:
                    nb_nans = np.sum(np.isnan(m['data'][..., 0]), axis=1)
                    pooled_valid[:len(nb_nans)] += (nb_nans <= nb_allowed_nans)
                cum = np.cumsum(pooled_valid)
                total_valid = int(cum[-1]) if group_len > 0 else 0
                if total_valid == 0:
                    group_cutoffs[nan_name] = (0, 0, 0, group_len)
                    continue
                t1 = int(np.searchsorted(cum, p_train_val_test[1] * total_valid))
                t2 = int(np.searchsorted(cum, p_train_val_test[2] * total_valid))
                group_cutoffs[nan_name] = (0, t1, t2, group_len)

        # ---- Chop + write every member, using the shared cutoffs above ----
        for m in members:
            f, data, keypoints = m['f'], m['data'], m['keypoints']
            config_name, sub_ds, max_dist_override = m['config_name'], m['sub_ds'], m['max_dist_override']

            time_vect = np.arange(data.shape[0])
            nb_nans_per_timestep = np.sum(np.isnan(data[..., 0]), axis=1)

            for nb_allowed_nans, nan_name in zip(nan_modalities, nan_modalities_names):
                mask_rows = nb_nans_per_timestep <= nb_allowed_nans
                new_data = data[mask_rows]
                new_time_vect = time_vect[mask_rows]

                if len(new_data) == 0:
                    continue

                if dataset_format == 'h5':
                    # HDF5 Streaming implementation
                    if _cfg.sequential:
                        cutoffs = group_cutoffs[nan_name]
                        for i_part, seq_partition in enumerate(partitions):
                            # searchsorted on the (post-NaN-mask) absolute time index, not a plain
                            # slice by row count -- see group_cutoffs above: the cutoffs are shared
                            # across the whole group, but each member's new_time_vect is a
                            # different subset of absolute time after its own NaN masking.
                            start_idx = np.searchsorted(new_time_vect, cutoffs[i_part])
                            end_idx = np.searchsorted(new_time_vect, cutoffs[i_part + 1])
                            if end_idx <= start_idx: continue
                            slice_data, slice_time = new_data[start_idx:end_idx], new_time_vect[start_idx:end_idx]

                            fl_data, fl_time = slice_data.transpose(1, 0, 2), slice_time / _cfg.subsampling_freq
                            _append_to_h5_partition(h5_files[nan_name][f'fulllength_{seq_partition}'], config_name, keypoints, fl_data, c_time=fl_time, c_file=_provenance_label(f, _cfg.file_type), is_full_length=True, max_dist_override=max_dist_override)

                            chopped_data, len_, _ = chop_coordinates_in_timeseries(slice_time, slice_data, length=_cfg.length, stride=_cfg.stride, th_std=th_std)
                            clip_ratio_check[nan_name][seq_partition] += len(chopped_data)
                            if len(chopped_data) > 0:
                                # Reshape flat back to (N, K, T, C)
                                chopped_3d = chopped_data.reshape(len(chopped_data), _cfg.length, len(keypoints), -1).transpose(0, 2, 1, 3)
                                _append_to_h5_partition(h5_files[nan_name][seq_partition], config_name, keypoints, chopped_3d, len_, max_dist_override=max_dist_override)
                    else:
                        chopped_data, len_, _ = chop_coordinates_in_timeseries(new_time_vect, new_data, length=_cfg.length, stride=_cfg.stride, th_std=th_std)
                        if len(chopped_data) > 0:
                            chopped_3d = chopped_data.reshape(len(chopped_data), _cfg.length, len(keypoints), -1).transpose(0, 2, 1, 3)
                            _append_to_h5_partition(h5_files[nan_name][partition], config_name, keypoints, chopped_3d, len_, max_dist_override=max_dist_override)

                        _append_to_h5_partition(h5_files[nan_name][f'fulllength_{partition}'], config_name, keypoints, new_data.transpose(1, 0, 2), c_time=new_time_vect / _cfg.subsampling_freq, c_file=_provenance_label(f, _cfg.file_type), is_full_length=True, max_dist_override=max_dist_override)
                else:
                    # Legacy NPZ RAM-Accumulation implementation
                    if _cfg.sequential:
                        cutoffs = group_cutoffs[nan_name]
                        for i_partition, part in enumerate(partitions):
                            # see the h5 branch above for why this is searchsorted on absolute
                            # time rather than a plain row-count slice.
                            start_idx = np.searchsorted(new_time_vect, cutoffs[i_partition])
                            end_idx = np.searchsorted(new_time_vect, cutoffs[i_partition + 1])
                            sub_slice = new_data[start_idx:end_idx]
                            sub_time = new_time_vect[start_idx:end_idx]
                            chopped_data, len_, _ = chop_coordinates_in_timeseries(sub_time, sub_slice, length=_cfg.length, stride=_cfg.stride, th_std=th_std)
                            clip_ratio_check[nan_name][part] += len(chopped_data)
                            if len(chopped_data) > 0:
                                npz_ds[sub_ds][(nan_name, part)].extend(chopped_data)
                                npz_len[sub_ds][(nan_name, part)].extend(len_)
                            crop_len = len(sub_slice)
                            if crop_len > 0:
                                npz_fl_data[sub_ds][(nan_name, part)].append(sub_slice.reshape(crop_len, -1))
                                npz_fl_time[sub_ds][(nan_name, part)].append(sub_time / _cfg.subsampling_freq)
                                npz_fl_maxlen[sub_ds][(nan_name, part)].append(crop_len)
                                npz_fl_files[sub_ds][(nan_name, part)].append(_provenance_label(f, _cfg.file_type))
                    else:
                        chopped_data, len_, _ = chop_coordinates_in_timeseries(new_time_vect, new_data, length=_cfg.length, stride=_cfg.stride, th_std=th_std)
                        if len(chopped_data) > 0:
                            npz_ds[sub_ds][(nan_name, partition)].extend(chopped_data)
                            npz_len[sub_ds][(nan_name, partition)].extend(len_)
                            npz_fl_data[sub_ds][(nan_name, partition)].append(new_data.reshape(new_data.shape[0], -1))
                            npz_fl_time[sub_ds][(nan_name, partition)].append(new_time_vect / _cfg.subsampling_freq)
                            npz_fl_maxlen[sub_ds][(nan_name, partition)].append(new_data.shape[0])
                            npz_fl_files[sub_ds][(nan_name, partition)].append(_provenance_label(f, _cfg.file_type))

            del data, new_data
            if dataset_format == 'npz':
                # Only npz mode accumulates OUTPUT samples in RAM across all files (h5 mode streams
                # each file's chunk straight to disk and retains no output), so this is where
                # gc.collect() has actual cyclic garbage to reclaim -- skip the full-scan cost for
                # h5 mode. Note this says nothing about INPUT: _calms21_json_cache sits upstream of
                # the streaming and holds parsed source json, so peak RAM in h5 mode is still
                # (largest single json parse + whatever that cache retains). That is why the cache
                # is bounded to one file rather than left to grow with len(input_files).
                gc.collect()

        del members

    if _cfg.sequential:
        # See clip_ratio_check above: report how far the ACTUAL clip-count split drifted from the
        # target VALID-FRAME-count split (p_train_val_test), per nan_modality. Only nan_modality
        # "0" is ever actually loaded for training/eval (see main_fillmissing.py /
        # test_fillmissing.py), so that is the one whose deviation matters in practice, but all
        # three are reported since they cost nothing extra to compute here.
        target = {'train': float(p_train_val_test[1] - p_train_val_test[0]),
                  'val': float(p_train_val_test[2] - p_train_val_test[1]),
                  'test': float(p_train_val_test[3] - p_train_val_test[2])}
        for nan_name in nan_modalities_names:
            total_clips = sum(clip_ratio_check[nan_name].values())
            if total_clips == 0:
                logging.info(f"[CREATE_DATASET][SANITY CHECK] nan_modality='{nan_name}': no clips "
                             f"produced, skipping ratio check.")
                continue
            actual = {p: clip_ratio_check[nan_name][p] / total_clips for p in partitions}
            max_dev = max(abs(actual[p] - target[p]) for p in partitions)
            msg = (f"[CREATE_DATASET][SANITY CHECK] nan_modality='{nan_name}': target "
                   f"train/val/test = {target['train']:.1%}/{target['val']:.1%}/{target['test']:.1%} "
                   f"(by valid-frame count) vs ACTUAL clip-count ratio = "
                   f"{actual['train']:.1%}/{actual['val']:.1%}/{actual['test']:.1%} "
                   f"(counts={clip_ratio_check[nan_name]}, n={total_clips} clips)")
            if max_dev > 0.10:
                logging.warning(msg + f" -- deviates by up to {max_dev:.1%} from the frame-based "
                                      f"target, likely because corruption is fragmenting usable "
                                      f"runs below length={_cfg.length} in one partition.")
            else:
                logging.info(msg)

    # Finalize HDF5 vs NPZ Saving
    if dataset_format == 'h5':
        if not config_registry:
            raise ValueError(
                'No input file was successfully processed (config_registry is empty) -- '
                'check the [ERROR] logs above for why each input file failed to load.'
            )
        for nan_name, h5f in h5_files.items():
            h5f.close()
            h5_path = os.path.join(outputdir, f'dataset_w-{nan_name}-nans.h5')
            keypoints = list(config_registry.keys())[0]
            write_constants_h5(h5_path, _cfg, keypoints, divider=observed_divider or 3)
        create_dataset_summary(outputdir, file_format='h5')
    else:
        for sub_ds in npz_ds.keys():
            # Create a separate folder for each source/config pair
            current_outdir = outputdir if sub_ds == "default" else os.path.join(outputdir, sub_ds)
            os.makedirs(current_outdir, exist_ok=True)
            
            for nb_allowed_nans, nan_name in zip(nan_modalities, nan_modalities_names):
                for i_ttv, partition in enumerate(partitions):
                    if len(npz_ds[sub_ds][(nan_name, partition)]) == 0:
                        continue
                    
                    subdata = np.stack(npz_ds[sub_ds][(nan_name, partition)], axis=0)
                    sublengths = np.array(npz_len[sub_ds][(nan_name, partition)])

                    sub_fulllength_data = np.ones((len(npz_fl_maxlen[sub_ds][(nan_name, partition)]), max(npz_fl_maxlen[sub_ds][(nan_name, partition)]), subdata.shape[-1])) * (-1)
                    for i_length, length in enumerate(npz_fl_maxlen[sub_ds][(nan_name, partition)]):
                        sub_fulllength_data[i_length, :length] = npz_fl_data[sub_ds][(nan_name, partition)][i_length]

                    sub_fulllength_time = np.ones((len(npz_fl_maxlen[sub_ds][(nan_name, partition)]), max(npz_fl_maxlen[sub_ds][(nan_name, partition)]))) * (-1)
                    for i_length, length in enumerate(npz_fl_maxlen[sub_ds][(nan_name, partition)]):
                        sub_fulllength_time[i_length, :length] = npz_fl_time[sub_ds][(nan_name, partition)][i_length]

                    outputfile = os.path.join(current_outdir, f'{partition}_dataset_w-{nan_name}-nans')
                    np.savez(outputfile, X=subdata, lengths=sublengths)

                    outputfile = os.path.join(current_outdir, f'{partition}_fulllength_dataset_w-{nan_name}-nans')
                    np.savez(outputfile, X=sub_fulllength_data, time=sub_fulllength_time, files=np.array(npz_fl_files[sub_ds][(nan_name, partition)]))
            
            # Write independent constants.py and summary for each generated directory
            write_constants_py(current_outdir, subds_to_keypoints[sub_ds], _cfg, divider=subds_to_divider.get(sub_ds, 3))
            create_dataset_summary(current_outdir, file_format='npz')

            local_cfg = _cfg.copy()
            if sub_ds != "default":
                local_cfg.dataset_name = f"{_cfg.dataset_name}/{sub_ds}"
            local_cfg.input_files = list(subds_to_files[sub_ds]) 
            
            config_path = os.path.join(current_outdir, 'config.yaml')
            logging.info(f"Writing Hydra config to {config_path}...")
            OmegaConf.save(config=local_cfg, f=config_path)

            generated_dataset_names.append(local_cfg.dataset_name)
    
    ### AUTO PROBA MISSING FILES GENERATION
    auto_create_proba = _cfg.get('auto_create_proba_missing_files', True)
    if auto_create_proba:
        logging.info("==================================================")
        logging.info("Starting automatic probability missing files generation...")

        script_path = os.path.join(basedir, "DISK", "create_proba_missing_files.py")

        for dataset_name in generated_dataset_names:                # <-- NEW: loop over every generated folder
            logging.info(f"--- Generating proba files for {dataset_name} ---")

            # No missing value anywhere in the original train windows -> there is no hole
            # distribution to estimate: create_proba_missing_files would scan every window only to
            # fall back to a uniform distribution (hours on a large dataset, e.g. s_DANNCE's DANNCE
            # predictions, which are complete). Write that uniform distribution directly instead.
            # The missing proportion comes from the _SUMMARY.tsv create_dataset_summary just wrote.
            dataset_dir = os.path.join(basedir, 'datasets', dataset_name)
            summary = pd.read_csv(os.path.join(dataset_dir, f'{os.path.basename(dataset_name)}_SUMMARY.tsv'),
                                  sep='\t', skiprows=1)
            train_all_nans = summary[(summary['Split'] == 'train') & (summary['Variant'] == 'w-all-nans')]
            if not train_all_nans.empty and (train_all_nans['Missing_Proportion'].astype(float) == 0).all():
                logging.info(f"No missing values in the original train data of {dataset_name}: "
                             f"writing the uniform missing probability, skipping create_proba_missing_files.")
                write_uniform_proba(dataset_dir, _cfg.length)
                logging.info(f"Probability missing files generation completed for {dataset_name} (uniform).")
                continue

            cmd = [
                sys.executable,
                script_path,
                f"dataset_name={dataset_name}",
                "indep_keypoints=True",
                "merge_keypoints=False",
                "hydra.run.dir=.hydra_proba_temp",
                "hydra.job.chdir=False",
            ]

            logging.info(f"Running command: {' '.join(cmd)}")

            try:
                subprocess.run(
                    cmd, 
                    cwd=basedir, 
                    check=True
                )

                logging.info(f"Probability missing files generation completed for {dataset_name}.")
            except subprocess.CalledProcessError as e:
                logging.error(f"[ERROR][CREATE_DATASET] Subprocess failed for {dataset_name} with exit code {e.returncode}")

    ### AUTO SKELETON VISUALIZATION (post-transform)
    visual_skeleton_cfg = _cfg.get('visual_skeleton', {})
    if visual_skeleton_cfg.get('enabled', False):
        run_visual_skeleton(basedir, generated_dataset_names, visual_skeleton_cfg)

    print('______ End of create_dataset ______')


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='[%(levelname)s][%(asctime)s] %(message)s', datefmt='%d-%b-%y %H:%M:%S')
    create_dataset()