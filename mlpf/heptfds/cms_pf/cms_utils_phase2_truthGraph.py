import bz2
import pickle
import datetime

import awkward as ak
import numpy as np
import tensorflow_datasets as tfds

tfds.disable_progress_bar()

#ELEM_LABELS_TICL = [0, 1, 2, 3, 3]
#ELEM_NAMES_TICL = ["NONE", "TRACK", "GSF_TRACK", "HAD_TS", "EM_TS"]

ELEM_NAMES_TICL = ["NONE", "TRACK", "GSF_TRACK", "TICL_TS"]


CLASS_LABELS_TICL = [0, 211, 130, 22, 11, 13]
CLASS_NAMES_TICL = ["none", "ch.had", "n.had", "gamma", "ele", "mu"]

X_FEATURES = [
    "typ_idx",
    "pt", "eta", "sin_phi", "cos_phi", "energy",
    "charge", "px", "py", "pz",
    "em_energy", "bary_z", "nhits",
    "min_dR_track",
    "near_track_pt",
    "shower_depth",
    "sum_pt_dR10",
    "n_trk_dR01",
    "n_trk_dR02",
    "n_trk_dR03",
    "n_trk_dR04",
    "n_trk_dR05",
    "n_clusters",
    # trackster timing (ts_time/ts_time_err) dropped: not a discriminating
    # feature for this dataset, removed per explicit instruction.
    "track_muon_type",
    "track_muon_dt_hits",
    "track_muon_csc_hits",
    # GSF-vs-general-track pt ratio (GSF elements only; see
    # compute_gsf_track_features in postprocessing_truthbranch_nano.py).
    # Replaces track_gsf_type, which only duplicated typ_idx (2 for every
    # GSF element) with no extra information -- dropped per explicit
    # instruction, same reasoning as cms_utils_phase2_bewv2.py.
    "near_track_pt_ratio",
    "track_pt_err",
    "track_eta_err",
    "track_phi_err",
    "track_lambda_err",
    "track_qoverp_err",
    "track_vx",
    "track_vy",
    "track_vz",
    # PFCluster shower depth (PFCluster::depth() -- real segmentation index
    # for HCAL, ~1 for ECAL; 0 for any non-PFCluster element). New: computed
    # in elem_branches but previously unused by any X_FEATURES list.
    "pfcl_depth",
    # Nearby opposite-calorimeter-type energy fraction ("H/E"-style
    # discriminant, NEW): dR<0.1-matched nearby HCAL energy fraction for an
    # ECAL cluster, and symmetrically nearby ECAL energy fraction for an HCAL
    # cluster; 0 for every other element type. See
    # compute_pfcluster_hoe_features in postprocessing_truthbranch_nano.py.
    "pfcl_hoe",
    # Electron-ID features (GsfElectron, merged onto its GsfTrack row; 0 for
    # every non-GSF element or a GSF row with no GsfElectron pointing at it).
    # New: computed in elem_branches but previously unused by any X_FEATURES
    # list -- added because electron matching was found to be one of the two
    # weakest species this study, and these are the standard electron-ID
    # discriminants that give the model signal beyond bare kinematics.
    "gsfele_dnn_sig_iso",
    "gsfele_dnn_sig_noniso",
    "gsfele_dnn_bkg_noniso",
    "gsfele_dnn_bkg_tau",
    "gsfele_dnn_bkg_photon",
    "gsfele_eSuperClusterOverP",
    "gsfele_eSeedClusterOverP",
    "gsfele_deltaEtaSuperClusterTrackAtVtx",
    "gsfele_deltaPhiSuperClusterTrackAtVtx",
    "gsfele_ecalDrivenSeed",
    "gsfele_trackerDrivenSeed",
]

Y_FEATURES = [
    "typ_idx",
    "charge", "pt", "eta", "sin_phi", "cos_phi", "energy",
    "ispu", "generatorStatus", "simulatorStatus", "cp_to_track", "cp_to_cluster", "jet_idx",
]

NUM_SPLITS = 50


def map_pdgid_to_candid(pdgid, charge):
    if pdgid == 0:
        return 0
    if pdgid in [22, 11, 13]:
        return pdgid
    if abs(charge) > 0:
        return 211
    return 130


def prepare_data_ticl(fn):
    Xs, ytargets, ycands, genmets, genjets, targetjets, ypythias = [], [], [], [], [], [], []
    try:
        data = pickle.load(open(fn, "rb"))
    except Exception as e:
        print(f"Could not open file {fn}: {e}")
        return Xs, ytargets, ycands, genmets, genjets, targetjets, ypythias

    for event in data:
        Xelem   = ak.Array(event["Xelem"])
        ytarget = ak.Array(event["ytarget"])
        # No ycand (existing baseline-PF candidate) in this pipeline's pkl
        # output -- postprocessing_truthGraph_nano.py never computes one (no
        # NanoAOD PFCandidate collection exists at all; only the HGCal-
        # endcap-only TICLCandidate, a different scope). Placeholder = ytarget
        # only so PFDataset.py's unconditional ycand indexing still works --
        # any "model vs. baseline PF" comparison plot for this dataset is
        # meaningless and must be ignored.
        ycand = ytarget

        # Add sin/cos phi to Xelem
        Xelem["sin_phi"] = np.sin(Xelem["phi"])
        Xelem["cos_phi"] = np.cos(Xelem["phi"])

        # Map typ to index — vectorized
        typ_arr = ak.to_numpy(Xelem["typ"]).astype(int)
        #typ_map = np.zeros(max(ELEM_LABELS_TICL)+1, dtype=np.float32)
        #for idx, label in enumerate(ELEM_LABELS_TICL):
        #    typ_map[label] = idx
        #Xelem["typ_idx"] = typ_map[np.clip(typ_arr, 0, len(typ_map)-1)]
        Xelem["typ_idx"] = np.minimum(typ_arr, 3).astype(np.float32)

        # Add generatorStatus as zeros (not available in TICL data)
        ytarget["generatorStatus"] = np.zeros(len(ytarget), dtype=np.float32)

        # Map pid to class index — vectorized
        cls_map = {pid: idx for idx, pid in enumerate(CLASS_LABELS_TICL)}

        pids = ak.to_numpy(ytarget["pid"]).astype(int)
        charges = ak.to_numpy(ytarget["charge"])
        pids_remapped = np.array([map_pdgid_to_candid(abs(int(p)), q)
                                  for p, q in zip(pids, charges)], dtype=int)
        ytarget["typ_idx"] = np.array(
            [cls_map.get(p, 0) for p in pids_remapped], dtype=np.float32)
        # ycand is ytarget (see placeholder note above) -- typ_idx/generatorStatus
        # already set on it via the ytarget assignments above.

        Xelem_flat   = ak.to_numpy(np.stack([Xelem[k]   for k in X_FEATURES], axis=-1))
        ytarget_flat = ak.to_numpy(np.stack([ytarget[k] for k in Y_FEATURES], axis=-1))
        ycand_flat   = ak.to_numpy(np.stack([ycand[k]   for k in Y_FEATURES], axis=-1))

        # Fix empty array shapes for tfds tensor shape requirements
        genjet   = event["genjet"]
        targetjet = event["targetjet"]
        pythia   = event["pythia"]

        if len(genjet) == 0:
            genjet = np.zeros((0, 4), dtype=np.float32)
        if len(targetjet) == 0:
            targetjet = np.zeros((0, 4), dtype=np.float32)
        if len(pythia) == 0:
            pythia = np.zeros((0, 5), dtype=np.float32)

        Xs.append(Xelem_flat)
        ytargets.append(ytarget_flat)
        ycands.append(ycand_flat)
        genmets.append(float(event["genmet"][0]))
        genjets.append(genjet)
        targetjets.append(targetjet)
        ypythias.append(pythia)

    return Xs, ytargets, ycands, genmets, genjets, targetjets, ypythias


def generate_examples(files):
    for fi in files:
        print(datetime.datetime.now(), "started reading file", fi)
        Xs, ytargets, ycands, genmets, genjets, targetjets, ypythias = prepare_data_ticl(str(fi))
        if len(Xs) == 0:
            print(f"Error: file {fi} is broken")
            continue
        for ii in range(len(Xs)):
            yield str(fi) + "_" + str(ii), {
                "X":          Xs[ii].astype(np.float32),
                "ytarget":    ytargets[ii].astype(np.float32),
                "ycand":      ycands[ii].astype(np.float32),
                "genmet":     np.float32(genmets[ii]),
                "genjets":    genjets[ii].astype(np.float32),
                "targetjets": targetjets[ii].astype(np.float32),
                "pythia":     ypythias[ii].astype(np.float32),
            }


def split_list(lst, x):
    sublist_size = len(lst) // x
    result = [lst[i * sublist_size:(i + 1) * sublist_size] for i in range(x - 1)]
    result.append(lst[(x - 1) * sublist_size:])
    return result


def split_sample(path, builder_config, num_splits=NUM_SPLITS, train_frac=0.8):
    files = sorted(list(path.glob("*.pkl*")))
    print(f"Found {len(files)} files in {path}")
    assert len(files) > 0
    idx_test = int(train_frac * len(files))
    files_train = files[:idx_test]
    files_test  = files[idx_test:]
    assert len(files_train) > 0
    assert len(files_test) > 0

    split_index = int(builder_config.name) - 1
    files_train_split = split_list(files_train, num_splits)
    files_test_split  = split_list(files_test,  num_splits)
    return {
        "train": generate_examples(files_train_split[split_index]),
        "test":  generate_examples(files_test_split[split_index]),
    }
