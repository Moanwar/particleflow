import argparse
import math
import os
import pickle
import traceback
import multiprocessing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import networkx as nx
from tqdm import tqdm

try:
    import fastjet
    _HAVE_FASTJET = True
except ImportError as _e:
    # Pre-existing environment issue (seen independently of this script: a bare
    # "import fastjet" fails the same way) -- jet clustering is degraded to
    # "no jets" rather than blocking the rest of the pipeline (truth matching,
    # element/feature building) on an unrelated environment problem.
    fastjet = None
    _HAVE_FASTJET = False
    print(f"WARNING: fastjet unavailable ({_e}); genjet/targetjet/jet_idx will be empty.")

"""
Truth-graph postprocessing (NanoAOD) -- the canonical pipeline. Formerly
"postprocessing_truthbranch_nano_scenario2.py"; this module now also absorbs
the shared NanoAOD-reading / element-feature-building infrastructure that
used to live in the separate postprocessing_truthbranch_nano.py ("v1"), which
has been retired -- this file is self-contained, nothing is imported from it
any more. Only the "which truth branch wins which element(s)" resolution
logic below is specific to this (formerly "scenario-2") design; the ELEM_*/
SCORE_THRESHOLD_*/elem_branches/read_all_events/compute_*_features/jet+MET
helpers above (originally v1's) are unchanged carry-overs, still used
as-is.

What changes vs. v1's retired _priority_chain + split_truth_branches, per
the design discussion:

1. Admission is untouched: a (truth branch, element) connection still has to
   pass the same per-(elem_type, species) SCORE_THRESHOLD_RECO2TRUTH/TRUTH2RECO
   gates as v1 (see collect_connections below -- a straight copy of v1's,
   plus a 'shared_energy' field pulled from the TruthBranch2<X>_sharedEnergy
   branches, which v1 reads into `ev` but never uses downstream).

2. Per-species TYPE priority is now eta-aware for neutral species (photon,
   neutral_hadron), not a single fixed order:
     - charged (muon/charged_hadron) and electron: SAME fixed chains as v1
       (Track/GSF-first, species-based) -- no eta dependence, per explicit
       agreement that Track/GSF are simply the better object for charged
       particles regardless of boundary position.
     - photon/neutral_hadron: away from the EB/EE and endcap/forward
       boundary strips, the particle's own |eta| picks its natural calo
       type directly (barrel -> ECAL/HCAL, endcap -> Trackster, forward ->
       PFClusterHF). INSIDE a boundary strip, the two geometrically
       plausible types are ordered by comparing the SUM of shared_energy
       across that truth branch's own connections of each type (raw sum,
       not normalized -- comparing a truth branch's own numbers against
       itself, so normalizing by its own total energy would not change
       which type is larger). See _priority_chain / ETA_* constants below.
     - PFClusterHF DOES compete for "primary" in the forward boundary
       strip (per explicit instruction). ELEM_PFCLUSTER_HF now has a real
       admission cut (r2t<=0.6, t2r<=0.95, set from the forward-region
       ttbar/qcd/zll study) rather than the earlier 1.0/1.0 no-op, so a
       "win" there now reflects a real, if still single-"default"-value,
       match-quality gate -- see SCORE_THRESHOLD_RECO2TRUTH/TRUTH2RECO
       below.

3. Resolution is now GLOBAL and ITERATIVE across all truth branches in the
   event, not independent per truth branch (see resolve_truth_branches):
     - each truth branch claims the first type in its own priority chain
       that it has any connection to (same idea as v1's winning-type pick,
       just with the eta-aware chain above)
     - if the SAME element is claimed by more than one truth branch, it is
       "contested" and resolved:
         * Track contested between charged species: muon > electron >
           charged_hadron (fixed priority, agreed explicitly), tie broken
           by shared_energy on that one connection
         * any other contested element: whichever claimant has the larger
           shared_energy on that one connection wins
     - the loser permanently loses that one element (not retried) and
       FALLS BACK to the next usable type in its own chain, which may
       introduce new contests with other truth branches -- the whole
       event is re-scanned for contested elements and re-resolved until
       stable (no element claimed by >1 truth branch), or a truth branch
       runs out of candidates entirely (-> unmatched, same semantics as
       v1's "zero connections" case -- nothing special needed there).
     - BECAUSE this converges to at most one truth-branch owner per
       element, the "multiple truth branches sum onto the same element"
       pathway that existed in v1's final-assembly step cannot occur here
       any more -- each element's eventual single owner gets the normal
       within-type, reco-energy-weighted energy split (identical formula
       to v1's split_truth_branches), nothing is summed across different
       truth branches' separate claims.

4. New diagnostic: resolve_truth_branches also returns, per species, how
   many truth branches started with literally zero admitted connections
   (pure admission-gate failure, identical in v1 and here) vs. how many HAD
   at least one connection but lost everything through the resolution/
   fold-back process (a failure mode that is new to this scenario-2 design
   -- in v1 nothing can ever be "taken away" from a truth branch once it
   has a connection). Aggregated and printed by main().

Usage:
    python3 postprocessing_truthGraph_nano.py --input NanoAOD.root --output out.pkl --num-events 10
"""

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# =====================================================================================
# =====================================================================================
# Shared infrastructure (formerly in the now-retired postprocessing_truthbranch_nano.py
# "v1" module): element-type constants, admission thresholds, NanoAOD branch
# reading, per-element feature computation (tracks/GSF/tracksters/PFClusters,
# including the H/E-style pfcl_hoe and electron-ID gsfele_* features), and the
# jet/MET helpers. None of this is scenario-2-specific -- unchanged carry-overs.
# =====================================================================================
ELEM_TRACK = 1
ELEM_GSF = 2
ELEM_TRACKSTER = 3
ELEM_PFCLUSTER_ECAL = 4
ELEM_PFCLUSTER_HCAL = 5
ELEM_PFCLUSTER_HF = 6
ELEM_TRACKSTER_EG = 7

# =====================================================================================
# TruthBranch association score thresholds -- the single place to retune matching.
#
# A (truth branch, element) connection is kept only if BOTH its scores pass:
#   - RECO2TRUTH: the element's own best X2TruthBranch self-score (1 - that
#     element's own RECO-side purity)
#   - TRUTH2RECO: the TruthBranch2X score for that specific link (1 - the
#     truth branch's own purity as captured by this element)
# Both conventions: 0 = perfect match, 1 = worst (BranchHitAssociator.cc). A
# connection is REJECTED if either score is STRICTLY GREATER than its
# threshold here -- i.e. matching is threshold-based, not "take whichever
# element has the (locally) best/minimum score".
#
# Keyed per (elem_type, species) -- not just elem_type -- since species is
# already known at cut time (TruthBranch_pdgId, read before the cut; see
# _species_key/collect_connections) and a single shared value per elem_type
# forces an unnecessary compromise between species that want different
# working points (e.g. muon vs. generic charged hadron on ELEM_TRACK).
# species keys: "muon", "electron", "photon", "charged_hadron" (any other
# charged species -- pion/kaon/proton/etc., all lumped together, validated
# via pion as the stand-in), "neutral_hadron" (any other neutral species --
# neutron/K0L/Lambda/etc., validated via a 130-seeded gun sample), and
# "default" -- the catch-all for any (elem_type, species) combination with
# no dedicated study. "default" is intentionally NOT a no-op: these combos
# are almost always a FALLBACK path in _priority_chain (the species' own
# preferred element type failed to connect, e.g. an electron whose GSF
# didn't connect falling back to ELEM_TRACK) -- a fallback should only be
# trusted when it's a genuinely strong, unambiguous match, not merely "any
# link at all", so default is a real (if loose) cut (r2t<=0.2, t2r<=0.5),
# deliberately tighter than most of the species-specific values below.
# ELEM_PFCLUSTER_HF: first real cut (r2t<=0.6, t2r<=0.95), set from the
# forward-region ttbar/qcd/zll study's score distributions (no gun-sample
# study exists for it -- v3-only collection, not even in gun samples) --
# no longer a 1.0/1.0 no-op. Still a single "default" value for every
# species; revisit per-species once there's dedicated calibration data.
SCORE_THRESHOLD_RECO2TRUTH = {
    ELEM_TRACK:          {"muon": 0.1, "charged_hadron": 0.2, "default": 0.2},
    ELEM_GSF:            {"electron": 0.18, "default": 0.2},
    ELEM_TRACKSTER:      {"photon": 0.6, "neutral_hadron": 0.8, "default": 0.2},
    ELEM_PFCLUSTER_ECAL: {"photon": 0.4, "neutral_hadron": 0.6, "default": 0.2},
    ELEM_PFCLUSTER_HCAL: {"neutral_hadron": 0.6, "default": 0.2},
    ELEM_PFCLUSTER_HF:   {"default": 0.6},
}
SCORE_THRESHOLD_TRUTH2RECO = {
    ELEM_TRACK:          {"muon": 0.95, "charged_hadron": 0.95, "default": 0.5},
    ELEM_GSF:            {"electron": 0.99, "default": 0.5},
    ELEM_TRACKSTER:      {"photon": 0.9, "neutral_hadron": 1.0, "default": 0.5},
    # neutral_hadron ECAL/HCAL t2r raised to 1.0 (from 0.9/0.95): the
    # diagnose_electron_neutralhadron_failures.py study on ttbar found the
    # vast majority of neutral_hadron candidates failing these two cuts sat
    # in a tight spike just ~0.05-0.1 above the old cutoff (not a broad
    # spread), i.e. real candidates landing just outside a too-tight cut --
    # same situation PFClusterHF was in before its t2r was given a real
    # value. r2t (self-score, <=0.6 for both) is unchanged and remains the
    # real selective cut for these two, same role t2r<=1.0 already plays for
    # ELEM_TRACKSTER's neutral_hadron entry above.
    ELEM_PFCLUSTER_ECAL: {"photon": 0.95, "neutral_hadron": 1.0, "default": 0.5},
    ELEM_PFCLUSTER_HCAL: {"neutral_hadron": 1.0, "default": 0.5},
    ELEM_PFCLUSTER_HF:   {"default": 0.95},
}


def _species_key(pid, is_charged):
    """Groups a truth branch into the same species buckets the threshold
    dicts above (and _priority_chain below) use -- by abs(pid) for the 3
    individually-studied species, else by charge alone (not a pid-list
    guess -- see the is_charged computation in collect_connections for why,
    e.g. proton 2212 / Lambda 3122 would be missed by a hardcoded pid list)."""
    apid = abs(pid)
    if apid == 13:
        return "muon"
    if apid == 11:
        return "electron"
    if apid == 22:
        return "photon"
    return "charged_hadron" if is_charged else "neutral_hadron"

elem_branches = [
    "typ", "pt", "eta", "phi", "energy", "charge", "px", "py", "pz",
    "em_energy", "bary_z", "nhits",
    "min_dR_track", "near_track_pt", "shower_depth", "sum_pt_dR10",
    "n_trk_dR01", "n_trk_dR02", "n_trk_dR03", "n_trk_dR04", "n_trk_dR05",
    # trackster features
    "n_clusters", "ts_time", "ts_time_err",
    # track features
    "track_muon_type", "track_muon_dt_hits", "track_muon_csc_hits",
    "near_track_pt_ratio",
    "track_pt_err", "track_eta_err", "track_phi_err",
    "track_lambda_err", "track_qoverp_err",
    "track_vx", "track_vy", "track_vz",
    # PFCluster (ECAL/HCAL) shower-shape features, MLPFModel.cc-equivalent.
    # depth is the cluster's own PFCluster::depth() (real segmentation index
    # for HCAL, always ~1 for ECAL -- see class doc above).
    "pfcl_depth", "pfcl_size", "pfcl_time", "pfcl_timeerror",
    "pfcl_sigma_x", "pfcl_sigma_y", "pfcl_sigma_z",
    "pfcl_pterror", "pfcl_etaerror", "pfcl_phierror",
    "pfcl_etaerror1", "pfcl_phierror1", "pfcl_etaerror2", "pfcl_phierror2",
    "pfcl_etaerror3", "pfcl_phierror3", "pfcl_etaerror4", "pfcl_phierror4",
    # Nearby opposite-calorimeter-type energy fraction ("H/E"-style
    # discriminant, NEW): for an ECAL cluster, the fraction of (own +
    # dR-matched nearby HCAL) energy that is HCAL, and symmetrically for an
    # HCAL cluster w.r.t. nearby ECAL energy; 0 for PFClusterHF (no ECAL/HCAL
    # pair in that forward region in this analysis). See
    # compute_pfcluster_hoe_features below -- same dR-matching technique as
    # near_track_pt/sum_pt_dR10 above, purely from this cluster's own
    # eta/phi/correctedEnergy and the other collection's, no truth involved.
    "pfcl_hoe",
    # GsfElectron-only features, merged onto the GSFTrack row it points to
    # (0 when no GsfElectron points at this GsfTrack row)
    "gsfele_dnn_sig_iso", "gsfele_dnn_sig_noniso", "gsfele_dnn_bkg_noniso",
    "gsfele_dnn_bkg_tau", "gsfele_dnn_bkg_photon",
    "gsfele_eSuperClusterOverP", "gsfele_eSeedClusterOverP",
    "gsfele_deltaEtaSuperClusterTrackAtVtx", "gsfele_deltaPhiSuperClusterTrackAtVtx",
    "gsfele_ecalDrivenSeed", "gsfele_trackerDrivenSeed",

    # TruthBranch association scores -- placeholder data, no cut applied (see
    # module docstring). Both directions, same convention as
    # BranchHitAssociator.cc: 0 = perfect match, 1 = worst.
    #   truth_score_reco2truth: this element's own best X2TruthBranch score
    #     (1 - this element's own RECO-side purity). Present whenever the
    #     element has ANY truth-branch link at all, independent of which
    #     truth branch ends up "winning" the target assignment below.
    #   truth_score_truth2reco: the TruthBranch2X score for the specific
    #     (truth branch, element) link that won this element's target (the
    #     highest-energy contributor in split_truth_branches), i.e. 1 - that
    #     truth branch's own purity as captured by this one element.
    "truth_score_reco2truth", "truth_score_truth2reco",
]

particle_feature_order = [
    "pid", "typ_idx", "charge", "pt", "eta", "sin_phi", "cos_phi", "energy",
    "ispu", "simulatorStatus", "cp_to_track", "cp_to_cluster", "jet_idx"
]

_NEUTRINO_PIDS = frozenset([12, 14, 16])

# Mirrors mlpf.heptfds.cms_pf.cms_utils_phase2.CLASS_LABELS_TICL /
# map_pdgid_to_candid exactly -- that module recomputes typ_idx itself from
# pid+charge when it loads this pickle, so keeping a duplicate here (rather
# than importing, which isn't on this script's path -- see the mlpf package
# not being installed in this venv) is purely for visibility/debugging at
# this earlier stage; keep the two definitions in sync if that one changes.
CLASS_LABELS_TICL = [0, 211, 130, 22, 11, 13]  # none, ch.had, n.had, gamma, ele, mu
_TICL_CLASS_MAP = {pid: idx for idx, pid in enumerate(CLASS_LABELS_TICL)}


def map_pdgid_to_candid(pdgid, charge):
    if pdgid == 0:
        return 0
    if pdgid in (22, 11, 13):
        return pdgid
    if abs(charge) > 0:
        return 211
    return 130


def typ_idx_of(pid, charge):
    """pid, charge: the already-abs(pid)'d pid and the real (signed) charge,
    as stored in ytarget. Returns the CLASS_LABELS_TICL class index."""
    return _TICL_CLASS_MAP.get(map_pdgid_to_candid(int(abs(pid)), charge), 0)


# =====================================================================================
# NanoAOD ragged-collection helper (same as v2)
# =====================================================================================
def _self_score_per_element(n_elements, score_flat, row_counts):
    """<X>2TruthBranch is keyed by element row directly (one outer row per
    element of X, not per truth branch) -- the per-row count there (e.g.
    Track2TruthBranch_nTrack2TruthBranchLinks) already splits the flat
    index/score arrays one list per ELEMENT. Returns one score per element:
    the best (lowest = best, see BranchHitAssociator.cc) among that
    element's own links, 0 if it has none. NOTE: 0 is ALSO a perfect score
    (see BranchHitAssociator.cc: 0 = best, 1 = worst), so "score == 0" does
    not mean "no match" -- check the companion truth_score_truth2reco /
    ytarget.pid instead if "was this element matched at all" is the actual
    question."""
    score_lists = _split_by_counts(score_flat, row_counts)
    out = np.zeros(n_elements)
    for i, scores in enumerate(score_lists):
        if i >= n_elements:
            break
        if len(scores) > 0:
            out[i] = float(np.min(scores))
    return out


def _split_by_counts(flat, counts):
    counts = np.asarray(counts, dtype=np.int64)
    flat = np.asarray(flat)
    if len(counts) == 0:
        return []
    if len(flat) == 0:
        return [np.array([], dtype=flat.dtype) for _ in counts]
    edges = np.cumsum(counts)[:-1]
    return np.split(flat, edges)


def _weighted_mean(values, weights):
    w = np.asarray(weights, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    wsum = w.sum()
    if wsum <= 0:
        return float(np.mean(v)) if len(v) else 0.0
    return float(np.sum(w * v) / wsum)


def _weighted_stddev(values, weights):
    """ROOT TMath::StdDev convention: reliability-weighted, Bessel-corrected
    standard deviation. Matches what MLPFModel.cc uses (TMath::StdDev with
    weights) for the cluster shower-shape features. Needs >=2 entries with
    nonzero weight sum; returns 0 otherwise (same "0, not NaN" convention the
    rest of this pipeline uses)."""
    w = np.asarray(weights, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if len(v) < 2:
        return 0.0
    wsum = w.sum()
    if wsum <= 0:
        return 0.0
    mean = np.sum(w * v) / wsum
    num = np.sum(w * (v - mean) ** 2)
    w2sum = np.sum(w * w)
    denom = wsum - (w2sum / wsum)
    if denom <= 0:
        return 0.0
    return float(math.sqrt(num / denom))


def _xyz_to_eta_phi(x, y, z):
    phi = math.atan2(y, x)
    r = math.hypot(x, y)
    theta = math.atan2(r, z)
    s = math.sin(theta / 2.0)
    c = math.cos(theta / 2.0)
    if s <= 0:
        eta = 99.0 if z > 0 else -99.0
    else:
        eta = -math.log(max(s, 1e-12) / max(c, 1e-12)) if c > 0 else 99.0
    return eta, phi


def _delta_phi(phi1, phi2):
    return math.atan2(math.sin(phi1 - phi2), math.cos(phi1 - phi2))


# -- Jet / MET (unchanged from v2) -----------------------------------------------------
def _make_pseudojets(pts, etas, phis, energies):
    px = pts * np.cos(phis)
    py = pts * np.sin(phis)
    safe_eta = np.where(np.abs(etas) < 10, etas, 0.0)
    pz = pts * np.sinh(safe_eta)
    return [fastjet.PseudoJet(float(px[i]), float(py[i]), float(pz[i]), float(energies[i]))
            for i in range(len(pts))]


_JET_DEF = fastjet.JetDefinition(fastjet.antikt_algorithm, 0.4) if _HAVE_FASTJET else None


def compute_truth_jets(g, pt_min=3.0):
    if not _HAVE_FASTJET:
        return np.array([])
    stable = [
        n for n in g.nodes
        if n[0] == "gen"
        and g.nodes[n].get("status", 0) == 1
        and g.nodes[n].get("num_daughters", 0) == 0
        and g.nodes[n].get("pid", 0) not in _NEUTRINO_PIDS
    ]
    if not stable:
        return np.array([])
    attrs = g.nodes
    pts = np.array([attrs[n]["pt"] for n in stable], dtype=np.float64)
    etas = np.array([attrs[n]["eta"] for n in stable], dtype=np.float64)
    phis = np.array([attrs[n]["phi"] for n in stable], dtype=np.float64)
    energies = np.array([attrs[n]["energy"] for n in stable], dtype=np.float64)
    try:
        pjs = _make_pseudojets(pts, etas, phis, energies)
        cluster = fastjet.ClusterSequence(pjs, _JET_DEF)
        jets = cluster.inclusive_jets(ptmin=pt_min)
        return np.array([[j.pt(), j.eta(), j.phi(), j.e()] for j in jets]) \
               if jets else np.array([])
    except Exception as e:
        print(f"Warning: truth jet clustering failed: {e}")
        return np.array([])


def compute_target_jets(ytarget, pt_min=3.0):
    if not _HAVE_FASTJET:
        return np.zeros((0, 4), dtype=np.float32)
    valid = ytarget["pid"] != 0
    if not np.any(valid):
        return np.zeros((0, 4), dtype=np.float32)
    pts = ytarget["pt"][valid].astype(np.float64)
    etas = ytarget["eta"][valid].astype(np.float64)
    phis = np.arctan2(ytarget["sin_phi"][valid], ytarget["cos_phi"][valid]).astype(np.float64)
    energies = ytarget["energy"][valid].astype(np.float64)
    try:
        pjs = _make_pseudojets(pts, etas, phis, energies)
        cluster = fastjet.ClusterSequence(pjs, _JET_DEF)
        jets = cluster.inclusive_jets(ptmin=pt_min)
        return np.array([[j.pt(), j.eta(), j.phi(), j.e()] for j in jets], dtype=np.float32) \
               if jets else np.zeros((0, 4), dtype=np.float32)
    except Exception as e:
        print(f"Warning: target jet clustering failed: {e}")
        return np.zeros((0, 4), dtype=np.float32)


def compute_genmet(g):
    gen_nodes = [n for n in g.nodes if n[0] == "gen"]
    attrs = g.nodes
    neutrinos = [
        n for n in gen_nodes
        if attrs[n].get("status", 0) == 1
        and attrs[n].get("pid", 0) in _NEUTRINO_PIDS
        and attrs[n].get("num_daughters", 0) == 0
    ]
    if not neutrinos:
        return np.array([0.0, 0.0])
    pts = np.array([attrs[n]["pt"] for n in neutrinos])
    phis = np.array([attrs[n]["phi"] for n in neutrinos])
    sum_px = np.sum(pts * np.cos(phis))
    sum_py = np.sum(pts * np.sin(phis))
    return np.array([math.hypot(sum_px, sum_py), math.atan2(sum_py, sum_px)])


def assign_jet_indices(ytarget, targetjets, pt_min=3.0):
    ytarget_copy = ytarget.copy()
    ytarget_copy["jet_idx"] = -1
    if not _HAVE_FASTJET:
        return ytarget_copy
    valid = ytarget["pid"] != 0
    if not np.any(valid) or len(targetjets) == 0:
        return ytarget_copy
    pts = ytarget["pt"][valid].astype(np.float64)
    etas = ytarget["eta"][valid].astype(np.float64)
    phis = np.arctan2(ytarget["sin_phi"][valid], ytarget["cos_phi"][valid]).astype(np.float64)
    energies = ytarget["energy"][valid].astype(np.float64)
    valid_indices = np.where(valid)[0]
    try:
        pjs = _make_pseudojets(pts, etas, phis, energies)
        cluster = fastjet.ClusterSequence(pjs, _JET_DEF)
        jets = cluster.inclusive_jets(ptmin=pt_min)
        if hasattr(cluster, 'constituent_index'):
            indices = cluster.constituent_index(ptmin=pt_min)
        else:
            indices = []
            for jet in jets:
                consts = jet.constituents()
                jet_indices = [i for i, p in enumerate(pjs) if any(
                    abs(p.pt() - c.pt()) < 1e-6 for c in consts)]
                indices.append(jet_indices)
        for jet_idx, const_indices in enumerate(indices):
            for ci in const_indices:
                if ci < len(valid_indices):
                    ytarget_copy["jet_idx"][valid_indices[ci]] = jet_idx
    except Exception as e:
        print(f"Warning: jet index assignment failed: {e}")
    return ytarget_copy


# =====================================================================================
# NanoAOD branches
# =====================================================================================
_COMMON_BRANCHES = [
    # tracksters (post-linking)
    "ticlTracksterLinks_raw_energy", "ticlTracksterLinks_raw_pt",
    "ticlTracksterLinks_barycenter_eta", "ticlTracksterLinks_barycenter_phi",
    "ticlTracksterLinks_barycenter_z", "ticlTracksterLinks_raw_em_energy",
    "ticlTracksterLinks_time", "ticlTracksterLinks_timeError",
    "ticlTracksterLinks_nticlTracksterLinksvertices", "ticlTracksterLinksvertices_vertices",

    # EG-supercluster tracksters
    "ticlTracksterLinksSuperclusteringDNN_raw_energy", "ticlTracksterLinksSuperclusteringDNN_raw_pt",
    "ticlTracksterLinksSuperclusteringDNN_barycenter_eta", "ticlTracksterLinksSuperclusteringDNN_barycenter_phi",
    "ticlTracksterLinksSuperclusteringDNN_barycenter_z", "ticlTracksterLinksSuperclusteringDNN_raw_em_energy",
    "ticlTracksterLinksSuperclusteringDNN_time", "ticlTracksterLinksSuperclusteringDNN_timeError",

    # layer clusters (for trackster shower depth)
    "HGCalLayerClusters_position_z", "HGCalLayerClusters_energy",

    # gen particles
    "HGCalGenPart_pdgId", "HGCalGenPart_mass", "HGCalGenPart_eta", "HGCalGenPart_phi",
    "HGCalGenPart_status", "HGCalGenPart_pt", "HGCalGenPart_energy",

    # general tracks
    "GeneralTrack_pt", "GeneralTrack_p", "GeneralTrack_eta", "GeneralTrack_phi", "GeneralTrack_charge",
    "GeneralTrack_missingOuterHits", "GeneralTrack_nhits",
    "GeneralTrack_muon_type", "GeneralTrack_muon_dt_hits", "GeneralTrack_muon_csc_hits",
    "GeneralTrack_etaErr", "GeneralTrack_phiErr", "GeneralTrack_lambdaErr",
    "GeneralTrack_ptErr", "GeneralTrack_qoverpErr",
    "GeneralTrack_vx", "GeneralTrack_vy", "GeneralTrack_vz",
    "GeneralTrack_hgcal_eta", "GeneralTrack_hgcal_phi",

    # PFClusters ECAL/HCAL + constituent rechits
    "PFClusterECAL_energy", "PFClusterECAL_correctedEnergy", "PFClusterECAL_eta", "PFClusterECAL_phi",
    "PFClusterECAL_x", "PFClusterECAL_y", "PFClusterECAL_z", "PFClusterECAL_depth",
    "PFClusterECAL_time", "PFClusterECAL_timeError", "PFClusterECAL_nRecHits",
    "PFClusterECALRecHits_recHitIndex", "PFClusterECALRecHits_fraction",
    "PFRecHitECAL_energy", "PFRecHitECAL_time", "PFRecHitECAL_depth",
    "PFRecHitECAL_x", "PFRecHitECAL_y", "PFRecHitECAL_z",

    "PFClusterHCAL_energy", "PFClusterHCAL_correctedEnergy", "PFClusterHCAL_eta", "PFClusterHCAL_phi",
    "PFClusterHCAL_x", "PFClusterHCAL_y", "PFClusterHCAL_z", "PFClusterHCAL_depth",
    "PFClusterHCAL_time", "PFClusterHCAL_timeError", "PFClusterHCAL_nRecHits",
    "PFClusterHCALRecHits_recHitIndex", "PFClusterHCALRecHits_fraction",
    "PFRecHitHBHE_energy", "PFRecHitHBHE_time", "PFRecHitHBHE_depth",
    "PFRecHitHBHE_x", "PFRecHitHBHE_y", "PFRecHitHBHE_z",

    # PFClusterHF (forward calorimeter, v3 samples only -- NEW)
    "PFClusterHF_energy", "PFClusterHF_correctedEnergy", "PFClusterHF_eta", "PFClusterHF_phi",
    "PFClusterHF_x", "PFClusterHF_y", "PFClusterHF_z", "PFClusterHF_depth",
    "PFClusterHF_time", "PFClusterHF_timeError", "PFClusterHF_nRecHits",
    "PFClusterHFRecHits_recHitIndex", "PFClusterHFRecHits_fraction",
    "PFRecHitHF_energy", "PFRecHitHF_time", "PFRecHitHF_depth",
    "PFRecHitHF_x", "PFRecHitHF_y", "PFRecHitHF_z",

    # TruthBranch (the truth target list)
    "TruthBranch_pdgId", "TruthBranch_charge", "TruthBranch_pt", "TruthBranch_eta",
    "TruthBranch_phi", "TruthBranch_energy", "TruthBranch_isSignal",

    # truth -> reco-element (the direction used for building targets)
    "TruthBranch2TrackLinks_index", "TruthBranch2TrackLinks_score",
    "TruthBranch2TrackLinks_sharedEnergy", "TruthBranch2Track_nTruthBranch2TrackLinks",

    "TruthBranch2TracksterLinksLinks_index", "TruthBranch2TracksterLinksLinks_score",
    "TruthBranch2TracksterLinksLinks_sharedEnergy", "TruthBranch2TracksterLinks_nTruthBranch2TracksterLinksLinks",

    "TruthBranch2PFClusterECALLinks_index", "TruthBranch2PFClusterECALLinks_score",
    "TruthBranch2PFClusterECALLinks_sharedEnergy", "TruthBranch2PFClusterECAL_nTruthBranch2PFClusterECALLinks",

    "TruthBranch2PFClusterHCALLinks_index", "TruthBranch2PFClusterHCALLinks_score",
    "TruthBranch2PFClusterHCALLinks_sharedEnergy", "TruthBranch2PFClusterHCAL_nTruthBranch2PFClusterHCALLinks",

    "TruthBranch2PFClusterHFLinks_index", "TruthBranch2PFClusterHFLinks_score",
    "TruthBranch2PFClusterHFLinks_sharedEnergy", "TruthBranch2PFClusterHF_nTruthBranch2PFClusterHFLinks",

    # reco-element -> truth (the element's own "self" score; score = 1 - RECO
    # purity here, vs 1 - TRUTH purity for the TruthBranch2<X> direction above
    # -- see BranchHitAssociator.cc. Carried through as a placeholder feature,
    # same as the truth->reco score; no cut applied on either yet.)
    "Track2TruthBranchLinks_index", "Track2TruthBranchLinks_score",
    "Track2TruthBranch_nTrack2TruthBranchLinks",

    "TracksterLinks2TruthBranchLinks_index", "TracksterLinks2TruthBranchLinks_score",
    "TracksterLinks2TruthBranch_nTracksterLinks2TruthBranchLinks",

    "PFClusterECAL2TruthBranchLinks_index", "PFClusterECAL2TruthBranchLinks_score",
    "PFClusterECAL2TruthBranch_nPFClusterECAL2TruthBranchLinks",

    "PFClusterHCAL2TruthBranchLinks_index", "PFClusterHCAL2TruthBranchLinks_score",
    "PFClusterHCAL2TruthBranch_nPFClusterHCAL2TruthBranchLinks",

    "PFClusterHF2TruthBranchLinks_index", "PFClusterHF2TruthBranchLinks_score",
    "PFClusterHF2TruthBranch_nPFClusterHF2TruthBranchLinks",
]

_GSFTRACK_BRANCHES = [
    "GSFTrack_ptMode", "GSFTrack_pMode", "GSFTrack_pxMode", "GSFTrack_pyMode", "GSFTrack_pzMode",
    "GSFTrack_etaMode", "GSFTrack_etaModeError", "GSFTrack_phiMode", "GSFTrack_phiModeError",
    "GSFTrack_ptModeError", "GSFTrack_vx", "GSFTrack_vy", "GSFTrack_vz",
    "GSFTrack_qoverpModeError", "GSFTrack_nhits", "GSFTrack_charge",
    "TruthBranch2GSFTrackLinks_index", "TruthBranch2GSFTrackLinks_score",
    "TruthBranch2GSFTrackLinks_sharedEnergy", "TruthBranch2GSFTrack_nTruthBranch2GSFTrackLinks",
    "GSFTrack2TruthBranchLinks_index", "GSFTrack2TruthBranchLinks_score",
    "GSFTrack2TruthBranch_nGSFTrack2TruthBranchLinks",
]

# GsfElectron has no truth association of its own and no kinematics of its
# own are used here either -- per MLPFModel.cc's getElementProperties() for
# PFBlockElement::GSF, the element is always built from the GsfTrack; a
# GsfElectron is only consulted (by its gsfTrackIndex, same as that code's
# ref-equality match) to merge its DNN/supercluster-matching features onto
# that same GsfTrack-built element.
_GSFELECTRON_BRANCHES = [
    "GsfElectron_gsfTrackIndex",
    "GsfElectron_dnnSignalIsolated", "GsfElectron_dnnSignalNonIsolated", "GsfElectron_dnnBkgNonIsolated",
    "GsfElectron_dnnBkgTau", "GsfElectron_dnnBkgPhoton",
    "GsfElectron_eSuperClusterOverP", "GsfElectron_eSeedClusterOverP",
    "GsfElectron_deltaEtaSuperClusterTrackAtVtx", "GsfElectron_deltaPhiSuperClusterTrackAtVtx",
    "GsfElectron_ecalDrivenSeed", "GsfElectron_trackerDrivenSeed",
]


def _branches_for(use_superclustering):
    br = list(_COMMON_BRANCHES)
    br += _GSFTRACK_BRANCHES
    br += _GSFELECTRON_BRANCHES
    return br


def read_all_events(events_tree, start_event, num_events, use_superclustering):
    branches = _branches_for(use_superclustering)
    a = events_tree.arrays(
        branches, entry_start=start_event, entry_stop=start_event + num_events, library="np"
    )

    events = []
    n = len(a["TruthBranch_pdgId"])
    for i in range(n):
        ev = {}

        # -- tracksters (post-linking) ------------------------------------------------
        ev["ts_energy"] = a["ticlTracksterLinks_raw_energy"][i]
        ev["ts_pt"] = a["ticlTracksterLinks_raw_pt"][i]
        ev["ts_eta"] = a["ticlTracksterLinks_barycenter_eta"][i]
        ev["ts_phi"] = a["ticlTracksterLinks_barycenter_phi"][i]
        ev["ts_z"] = a["ticlTracksterLinks_barycenter_z"][i]
        ev["ts_em_energy"] = a["ticlTracksterLinks_raw_em_energy"][i]
        ev["ts_time"] = a["ticlTracksterLinks_time"][i]
        ev["ts_time_err"] = a["ticlTracksterLinks_timeError"][i]

        ts_vtx_idx_lists = _split_by_counts(
            a["ticlTracksterLinksvertices_vertices"][i],
            a["ticlTracksterLinks_nticlTracksterLinksvertices"][i],
        )
        lc_z = a["HGCalLayerClusters_position_z"][i]
        lc_e = a["HGCalLayerClusters_energy"][i]
        n_lc = len(lc_z)
        ev["ts_vertices_z"] = [
            lc_z[idxs[(idxs >= 0) & (idxs < n_lc)].astype(np.int64)] for idxs in ts_vtx_idx_lists
        ]
        ev["ts_vertices_e"] = [
            lc_e[idxs[(idxs >= 0) & (idxs < n_lc)].astype(np.int64)] for idxs in ts_vtx_idx_lists
        ]

        # -- EG-supercluster tracksters -------------------------------------------------
        ev["tsEG_energy"] = a["ticlTracksterLinksSuperclusteringDNN_raw_energy"][i]
        ev["tsEG_pt"] = a["ticlTracksterLinksSuperclusteringDNN_raw_pt"][i]
        ev["tsEG_eta"] = a["ticlTracksterLinksSuperclusteringDNN_barycenter_eta"][i]
        ev["tsEG_phi"] = a["ticlTracksterLinksSuperclusteringDNN_barycenter_phi"][i]
        ev["tsEG_z"] = a["ticlTracksterLinksSuperclusteringDNN_barycenter_z"][i]
        ev["tsEG_em_energy"] = a["ticlTracksterLinksSuperclusteringDNN_raw_em_energy"][i]
        ev["tsEG_time"] = a["ticlTracksterLinksSuperclusteringDNN_time"][i]
        ev["tsEG_time_err"] = a["ticlTracksterLinksSuperclusteringDNN_timeError"][i]

        # -- gen particles ---------------------------------------------------------------
        ev["genpar_pdgid"] = a["HGCalGenPart_pdgId"][i]
        ev["genpar_mass"] = a["HGCalGenPart_mass"][i]
        ev["genpar_eta"] = a["HGCalGenPart_eta"][i]
        ev["genpar_phi"] = a["HGCalGenPart_phi"][i]
        ev["genpar_status"] = a["HGCalGenPart_status"][i]
        ev["genpar_pt"] = a["HGCalGenPart_pt"][i]
        ev["genpar_energy"] = a["HGCalGenPart_energy"][i]

        # -- general tracks --------------------------------------------------------------
        ev["track_pt"] = a["GeneralTrack_pt"][i]
        ev["track_p"] = a["GeneralTrack_p"][i]
        ev["track_eta"] = a["GeneralTrack_eta"][i]
        # Vertex phi -- used for the Track element's own kinematics and for
        # matching against anything else that is itself vertex-level (GSF
        # tracks, barrel PFClusterECAL/HCAL, forward PFClusterHF). NOT the
        # HGCal-face extrapolation (track_hgcal_phi below), which only
        # compute_trackster_features needs, since Tracksters live at that face.
        ev["track_phi_vtx"] = a["GeneralTrack_phi"][i]
        ev["track_charge"] = a["GeneralTrack_charge"][i]
        ev["track_nhits"] = a["GeneralTrack_nhits"][i]
        ev["track_hgcal_eta"] = a["GeneralTrack_hgcal_eta"][i]
        ev["track_hgcal_phi"] = a["GeneralTrack_hgcal_phi"][i]
        ev["track_muon_type"] = a["GeneralTrack_muon_type"][i]
        ev["track_muon_dt_hits"] = a["GeneralTrack_muon_dt_hits"][i]
        ev["track_muon_csc_hits"] = a["GeneralTrack_muon_csc_hits"][i]
        ev["track_pt_err"] = a["GeneralTrack_ptErr"][i]
        ev["track_eta_err"] = a["GeneralTrack_etaErr"][i]
        ev["track_phi_err"] = a["GeneralTrack_phiErr"][i]
        ev["track_lambda_err"] = a["GeneralTrack_lambdaErr"][i]
        ev["track_qoverp_err"] = a["GeneralTrack_qoverpErr"][i]
        ev["track_vx"] = a["GeneralTrack_vx"][i]
        ev["track_vy"] = a["GeneralTrack_vy"][i]
        ev["track_vz"] = a["GeneralTrack_vz"][i]

        # -- GSF tracks (plain GSFTrack; always the element itself -- see module
        #    docstring / MLPFModel.cc getElementProperties()) ---------------------------
        ev["gsf_track_etaMode"] = a["GSFTrack_etaMode"][i]
        ev["gsf_track_phiMode"] = a["GSFTrack_phiMode"][i]
        ev["gsf_track_ptMode"] = a["GSFTrack_ptMode"][i]
        ev["gsf_track_ptModeError"] = a["GSFTrack_ptModeError"][i]
        ev["gsf_track_pMode"] = a["GSFTrack_pMode"][i]
        ev["gsf_track_pxMode"] = a["GSFTrack_pxMode"][i]
        ev["gsf_track_pyMode"] = a["GSFTrack_pyMode"][i]
        ev["gsf_track_pzMode"] = a["GSFTrack_pzMode"][i]
        ev["gsf_track_etaModeError"] = a["GSFTrack_etaModeError"][i]
        ev["gsf_track_phiModeError"] = a["GSFTrack_phiModeError"][i]
        ev["gsf_track_vx"] = a["GSFTrack_vx"][i]
        ev["gsf_track_vy"] = a["GSFTrack_vy"][i]
        ev["gsf_track_vz"] = a["GSFTrack_vz"][i]
        ev["gsf_track_qoverpError"] = a["GSFTrack_qoverpModeError"][i]
        ev["gsf_track_nhits"] = a["GSFTrack_nhits"][i]
        ev["gsf_track_charge"] = a["GSFTrack_charge"][i]
        n_gsf = len(ev["gsf_track_ptMode"])

        # -- GsfElectron: no element of its own -- its DNN/SC-matching features
        # are merged onto the GSFTrack row it points to (gsfTrackIndex), per
        # MLPFModel.cc's own ref-equality match. track_to_gsfele_idx[row] is
        # -1 when no GsfElectron points at that GSFTrack row (the usual case).
        ele_track_idx = a["GsfElectron_gsfTrackIndex"][i].astype(np.int64)
        ev["gsfele_dnn_sig_iso"] = a["GsfElectron_dnnSignalIsolated"][i]
        ev["gsfele_dnn_sig_noniso"] = a["GsfElectron_dnnSignalNonIsolated"][i]
        ev["gsfele_dnn_bkg_noniso"] = a["GsfElectron_dnnBkgNonIsolated"][i]
        ev["gsfele_dnn_bkg_tau"] = a["GsfElectron_dnnBkgTau"][i]
        ev["gsfele_dnn_bkg_photon"] = a["GsfElectron_dnnBkgPhoton"][i]
        ev["gsfele_eSuperClusterOverP"] = a["GsfElectron_eSuperClusterOverP"][i]
        ev["gsfele_eSeedClusterOverP"] = a["GsfElectron_eSeedClusterOverP"][i]
        ev["gsfele_deltaEtaSCTrackAtVtx"] = a["GsfElectron_deltaEtaSuperClusterTrackAtVtx"][i]
        ev["gsfele_deltaPhiSCTrackAtVtx"] = a["GsfElectron_deltaPhiSuperClusterTrackAtVtx"][i]
        ev["gsfele_ecalDrivenSeed"] = a["GsfElectron_ecalDrivenSeed"][i]
        ev["gsfele_trackerDrivenSeed"] = a["GsfElectron_trackerDrivenSeed"][i]
        track_to_gsfele_idx = np.full(n_gsf, -1, dtype=np.int64)
        valid = (ele_track_idx >= 0) & (ele_track_idx < n_gsf)
        track_to_gsfele_idx[ele_track_idx[valid]] = np.nonzero(valid)[0]
        ev["gsf_track_to_gsfele_idx"] = track_to_gsfele_idx

        # -- PFClusters ECAL/HCAL + constituent rechits ---------------------------------
        for tag, clkey, rhkey, nrh_branch in (
            ("ecal", "PFClusterECAL", "PFRecHitECAL", "PFClusterECAL_nRecHits"),
            ("hcal", "PFClusterHCAL", "PFRecHitHBHE", "PFClusterHCAL_nRecHits"),
            ("hf", "PFClusterHF", "PFRecHitHF", "PFClusterHF_nRecHits"),
        ):
            ev[f"pfcl_{tag}_energy"] = a[f"{clkey}_energy"][i]
            # PFClusterHCAL_correctedEnergy / PFClusterHF_correctedEnergy are a
            # constant -1.0 placeholder in this NanoAOD production (confirmed
            # across every cluster, every v3 sample checked -- not a per-event
            # fluke); only PFClusterECAL_correctedEnergy is a real correction.
            # Falling back to the raw (uncorrected) energy for those two tags
            # keeps every downstream consumer of pfcl_{tag}_correctedEnergy
            # (element pt/energy/px/py/pz below, collect_connections' energy
            # weighting, compute_pfcluster_hoe_features) off that sentinel.
            ev[f"pfcl_{tag}_correctedEnergy"] = (
                a[f"{clkey}_energy"][i] if tag in ("hcal", "hf") else a[f"{clkey}_correctedEnergy"][i]
            )
            ev[f"pfcl_{tag}_eta"] = a[f"{clkey}_eta"][i]
            ev[f"pfcl_{tag}_phi"] = a[f"{clkey}_phi"][i]
            ev[f"pfcl_{tag}_x"] = a[f"{clkey}_x"][i]
            ev[f"pfcl_{tag}_y"] = a[f"{clkey}_y"][i]
            ev[f"pfcl_{tag}_z"] = a[f"{clkey}_z"][i]
            ev[f"pfcl_{tag}_depth"] = a[f"{clkey}_depth"][i]
            ev[f"pfcl_{tag}_time"] = a[f"{clkey}_time"][i]
            ev[f"pfcl_{tag}_timeError"] = a[f"{clkey}_timeError"][i]
            ev[f"pfcl_{tag}_nRecHits"] = a[nrh_branch][i]
            ev[f"pfcl_{tag}_rh_index"] = _split_by_counts(
                a[f"{clkey}RecHits_recHitIndex"][i], a[nrh_branch][i])
            ev[f"pfcl_{tag}_rh_fraction"] = _split_by_counts(
                a[f"{clkey}RecHits_fraction"][i], a[nrh_branch][i])
            ev[f"rh_{tag}_energy"] = a[f"{rhkey}_energy"][i]
            ev[f"rh_{tag}_time"] = a[f"{rhkey}_time"][i]
            ev[f"rh_{tag}_depth"] = a[f"{rhkey}_depth"][i]
            ev[f"rh_{tag}_x"] = a[f"{rhkey}_x"][i]
            ev[f"rh_{tag}_y"] = a[f"{rhkey}_y"][i]
            ev[f"rh_{tag}_z"] = a[f"{rhkey}_z"][i]

        # -- TruthBranch (truth target list) --------------------------------------------
        ev["tb_pdgid"] = a["TruthBranch_pdgId"][i]
        ev["tb_charge"] = a["TruthBranch_charge"][i]
        ev["tb_pt"] = a["TruthBranch_pt"][i]
        ev["tb_eta"] = a["TruthBranch_eta"][i]
        ev["tb_phi"] = a["TruthBranch_phi"][i]
        ev["tb_energy"] = a["TruthBranch_energy"][i]
        ev["tb_isSignal"] = a["TruthBranch_isSignal"][i]

        # -- truth -> reco-element links (per TruthBranch row) --------------------------
        ev["tb2track_idx"] = _split_by_counts(
            a["TruthBranch2TrackLinks_index"][i], a["TruthBranch2Track_nTruthBranch2TrackLinks"][i])
        ev["tb2track_score"] = _split_by_counts(
            a["TruthBranch2TrackLinks_score"][i], a["TruthBranch2Track_nTruthBranch2TrackLinks"][i])
        ev["tb2track_sharedE"] = _split_by_counts(
            a["TruthBranch2TrackLinks_sharedEnergy"][i], a["TruthBranch2Track_nTruthBranch2TrackLinks"][i])

        ev["tb2ts_idx"] = _split_by_counts(
            a["TruthBranch2TracksterLinksLinks_index"][i], a["TruthBranch2TracksterLinks_nTruthBranch2TracksterLinksLinks"][i])
        ev["tb2ts_score"] = _split_by_counts(
            a["TruthBranch2TracksterLinksLinks_score"][i], a["TruthBranch2TracksterLinks_nTruthBranch2TracksterLinksLinks"][i])
        ev["tb2ts_sharedE"] = _split_by_counts(
            a["TruthBranch2TracksterLinksLinks_sharedEnergy"][i], a["TruthBranch2TracksterLinks_nTruthBranch2TracksterLinksLinks"][i])

        ev["tb2pfcl_ecal_idx"] = _split_by_counts(
            a["TruthBranch2PFClusterECALLinks_index"][i], a["TruthBranch2PFClusterECAL_nTruthBranch2PFClusterECALLinks"][i])
        ev["tb2pfcl_ecal_score"] = _split_by_counts(
            a["TruthBranch2PFClusterECALLinks_score"][i], a["TruthBranch2PFClusterECAL_nTruthBranch2PFClusterECALLinks"][i])
        ev["tb2pfcl_ecal_sharedE"] = _split_by_counts(
            a["TruthBranch2PFClusterECALLinks_sharedEnergy"][i], a["TruthBranch2PFClusterECAL_nTruthBranch2PFClusterECALLinks"][i])

        ev["tb2pfcl_hcal_idx"] = _split_by_counts(
            a["TruthBranch2PFClusterHCALLinks_index"][i], a["TruthBranch2PFClusterHCAL_nTruthBranch2PFClusterHCALLinks"][i])
        ev["tb2pfcl_hcal_score"] = _split_by_counts(
            a["TruthBranch2PFClusterHCALLinks_score"][i], a["TruthBranch2PFClusterHCAL_nTruthBranch2PFClusterHCALLinks"][i])
        ev["tb2pfcl_hcal_sharedE"] = _split_by_counts(
            a["TruthBranch2PFClusterHCALLinks_sharedEnergy"][i], a["TruthBranch2PFClusterHCAL_nTruthBranch2PFClusterHCALLinks"][i])

        ev["tb2pfcl_hf_idx"] = _split_by_counts(
            a["TruthBranch2PFClusterHFLinks_index"][i], a["TruthBranch2PFClusterHF_nTruthBranch2PFClusterHFLinks"][i])
        ev["tb2pfcl_hf_score"] = _split_by_counts(
            a["TruthBranch2PFClusterHFLinks_score"][i], a["TruthBranch2PFClusterHF_nTruthBranch2PFClusterHFLinks"][i])
        ev["tb2pfcl_hf_sharedE"] = _split_by_counts(
            a["TruthBranch2PFClusterHFLinks_sharedEnergy"][i], a["TruthBranch2PFClusterHF_nTruthBranch2PFClusterHFLinks"][i])

        ev["tb2gsf_idx"] = _split_by_counts(
            a["TruthBranch2GSFTrackLinks_index"][i], a["TruthBranch2GSFTrack_nTruthBranch2GSFTrackLinks"][i])
        ev["tb2gsf_score"] = _split_by_counts(
            a["TruthBranch2GSFTrackLinks_score"][i], a["TruthBranch2GSFTrack_nTruthBranch2GSFTrackLinks"][i])
        ev["tb2gsf_sharedE"] = _split_by_counts(
            a["TruthBranch2GSFTrackLinks_sharedEnergy"][i], a["TruthBranch2GSFTrack_nTruthBranch2GSFTrackLinks"][i])

        # -- reco-element -> truth "self" scores (placeholder, see elem_branches) ------
        ev["track_self_score"] = _self_score_per_element(
            len(ev["track_pt"]), a["Track2TruthBranchLinks_score"][i], a["Track2TruthBranch_nTrack2TruthBranchLinks"][i])
        ev["ts_self_score"] = _self_score_per_element(
            len(ev["ts_energy"]), a["TracksterLinks2TruthBranchLinks_score"][i],
            a["TracksterLinks2TruthBranch_nTracksterLinks2TruthBranchLinks"][i])
        ev["pfcl_ecal_self_score"] = _self_score_per_element(
            len(ev["pfcl_ecal_energy"]), a["PFClusterECAL2TruthBranchLinks_score"][i],
            a["PFClusterECAL2TruthBranch_nPFClusterECAL2TruthBranchLinks"][i])
        ev["pfcl_hcal_self_score"] = _self_score_per_element(
            len(ev["pfcl_hcal_energy"]), a["PFClusterHCAL2TruthBranchLinks_score"][i],
            a["PFClusterHCAL2TruthBranch_nPFClusterHCAL2TruthBranchLinks"][i])
        ev["pfcl_hf_self_score"] = _self_score_per_element(
            len(ev["pfcl_hf_energy"]), a["PFClusterHF2TruthBranchLinks_score"][i],
            a["PFClusterHF2TruthBranch_nPFClusterHF2TruthBranchLinks"][i])
        # Keyed by GSFTrack row -- the GSF element row itself, 1:1.
        ev["gsftrack_self_score"] = _self_score_per_element(
            len(ev["gsf_track_etaMode"]), a["GSFTrack2TruthBranchLinks_score"][i],
            a["GSFTrack2TruthBranch_nGSFTrack2TruthBranchLinks"][i])

        events.append(ev)
    return events, n


# =====================================================================================
# Trackster features (dR to nearest track, shower depth) -- unchanged from v2
# =====================================================================================
def compute_trackster_features(ev):
    trk_pt = ev["track_pt"]
    trk_eta = ev["track_eta"]
    good = trk_pt >= 1
    tk_eta = ev["track_hgcal_eta"][good]
    tk_phi = ev["track_hgcal_phi"][good]
    tk_pt = trk_pt[good]

    def get_min_dR(ts_eta, ts_phi):
        if len(tk_eta) == 0:
            return 99.0, 0.0
        deta = tk_eta - ts_eta
        dphi = np.arctan2(np.sin(tk_phi - ts_phi), np.cos(tk_phi - ts_phi))
        dR = np.sqrt(deta**2 + dphi**2)
        idx = np.argmin(dR)
        return float(dR[idx]), float(tk_pt[idx])

    n_ts = len(ev["ts_energy"])
    ts_min_dR = np.zeros(n_ts)
    ts_near_pt = np.zeros(n_ts)
    ts_depth = np.zeros(n_ts)

    for i in range(n_ts):
        ts_min_dR[i], ts_near_pt[i] = get_min_dR(float(ev["ts_eta"][i]), float(ev["ts_phi"][i]))
        vz = np.abs(np.asarray(ev["ts_vertices_z"][i], dtype=np.float64))
        ve = np.asarray(ev["ts_vertices_e"][i], dtype=np.float64)
        if len(vz) > 0 and ve.sum() > 0:
            ts_depth[i] = float(np.sum(vz * ve) / np.sum(ve))
        else:
            ts_depth[i] = float(np.abs(ev["ts_z"][i]))

    ts_sum_pt10 = np.zeros(n_ts)
    ts_n_trk01 = np.zeros(n_ts)
    ts_n_trk02 = np.zeros(n_ts)
    ts_n_trk03 = np.zeros(n_ts)
    ts_n_trk04 = np.zeros(n_ts)
    ts_n_trk05 = np.zeros(n_ts)
    for i in range(n_ts):
        ts_eta_i = float(ev["ts_eta"][i])
        ts_phi_i = float(ev["ts_phi"][i])
        if len(tk_eta) > 0:
            deta = tk_eta - ts_eta_i
            dphi = np.arctan2(np.sin(tk_phi - ts_phi_i), np.cos(tk_phi - ts_phi_i))
            dR = np.sqrt(deta**2 + dphi**2)
            ts_sum_pt10[i] = float(np.sum(tk_pt[dR < 0.10]))
            ts_n_trk01[i] = float(np.sum(dR < 0.01))
            ts_n_trk02[i] = float(np.sum(dR < 0.02))
            ts_n_trk03[i] = float(np.sum(dR < 0.03))
            ts_n_trk04[i] = float(np.sum(dR < 0.04))
            ts_n_trk05[i] = float(np.sum(dR < 0.05))

    return ts_min_dR, ts_near_pt, ts_depth, ts_sum_pt10, \
           ts_n_trk01, ts_n_trk02, ts_n_trk03, ts_n_trk04, ts_n_trk05


def compute_gsf_track_features(gsf_eta, gsf_phi, gsf_pt, ev):
    # gsf_eta/gsf_phi (etaMode/phiMode) are vertex-level, like the general
    # track's own eta/track_phi_vtx -- NOT track_hgcal_eta/phi, which is
    # specifically the HGCal-face extrapolation Trackster matching needs
    # (see compute_trackster_features); matching two vertex-level tracks
    # against each other needs no such propagation.
    trk_pt = ev["track_pt"]
    trk_eta = ev["track_eta"]
    trk_phi = ev["track_phi_vtx"]
    good = trk_pt >= 1
    tk_eta = trk_eta[good]
    tk_phi = trk_phi[good]
    tk_pt = trk_pt[good]

    n_gsf = len(gsf_pt)
    gsf_min_dR = np.full(n_gsf, 99.0)
    gsf_near_pt = np.zeros(n_gsf)
    gsf_near_pt_ratio = np.zeros(n_gsf)

    if len(tk_eta) > 0:
        for i in range(n_gsf):
            deta = tk_eta - float(gsf_eta[i])
            dphi = np.arctan2(np.sin(tk_phi - float(gsf_phi[i])), np.cos(tk_phi - float(gsf_phi[i])))
            dR = np.sqrt(deta**2 + dphi**2)
            idx = np.argmin(dR)
            gsf_min_dR[i] = float(dR[idx])
            gsf_near_pt[i] = float(tk_pt[idx])
            if gsf_near_pt[i] > 0:
                gsf_near_pt_ratio[i] = float(gsf_pt[i]) / gsf_near_pt[i]

    return gsf_min_dR, gsf_near_pt, gsf_near_pt_ratio


def compute_near_track_features(obj_eta, obj_phi, trk_eta, trk_phi, trk_pt):
    """Near-general-track dR-matching (min_dR_track, near_track_pt,
    sum_pt_dR10, n_trk_dR01..05) for an arbitrary calo-type object's own
    (eta, phi) arrays -- the same formulas as compute_trackster_features'
    own track-proximity block, factored out so compute_pfcluster_features
    can reuse it for PFClusterECAL/HCAL/HF too (NEW -- those columns used to
    be Trackster-only, left at the Xelem.fill(0.0) default for every
    PFCluster row). trk_eta/trk_phi/trk_pt must already be a matched,
    consistent (eta, phi) pair at the SAME reference surface as obj_eta/
    obj_phi -- the caller picks which one (track_hgcal_eta/phi for
    Tracksters at the HGCal face, track_eta/track_phi_vtx for the barrel/
    forward PFCluster collections, which aren't at that face)."""
    good = trk_pt >= 1
    tk_eta = trk_eta[good]; tk_phi = trk_phi[good]; tk_pt = trk_pt[good]

    n = len(obj_eta)
    min_dR = np.full(n, 99.0)
    near_pt = np.zeros(n)
    sum_pt10 = np.zeros(n)
    n_trk01 = np.zeros(n); n_trk02 = np.zeros(n); n_trk03 = np.zeros(n)
    n_trk04 = np.zeros(n); n_trk05 = np.zeros(n)
    if len(tk_eta) == 0:
        return min_dR, near_pt, sum_pt10, n_trk01, n_trk02, n_trk03, n_trk04, n_trk05
    for i in range(n):
        deta = tk_eta - float(obj_eta[i])
        dphi = np.arctan2(np.sin(tk_phi - float(obj_phi[i])), np.cos(tk_phi - float(obj_phi[i])))
        dR = np.sqrt(deta**2 + dphi**2)
        idx = np.argmin(dR)
        min_dR[i] = float(dR[idx])
        near_pt[i] = float(tk_pt[idx])
        sum_pt10[i] = float(np.sum(tk_pt[dR < 0.10]))
        n_trk01[i] = float(np.sum(dR < 0.01))
        n_trk02[i] = float(np.sum(dR < 0.02))
        n_trk03[i] = float(np.sum(dR < 0.03))
        n_trk04[i] = float(np.sum(dR < 0.04))
        n_trk05[i] = float(np.sum(dR < 0.05))
    return min_dR, near_pt, sum_pt10, n_trk01, n_trk02, n_trk03, n_trk04, n_trk05


# =====================================================================================
# PFCluster shower-shape features (MLPFModel.cc-equivalent, see module docstring)
# =====================================================================================
def compute_pfcluster_features(ev, tag):
    """tag: 'ecal', 'hcal' or 'hf'. Returns a dict of per-cluster numpy
    arrays, one entry per feature in elem_branches' pfcl_* columns PLUS the
    (shared-name, not pfcl_-prefixed) near-track columns min_dR_track/
    near_track_pt/sum_pt_dR10/n_trk_dR01..05 -- see compute_near_track_features."""
    n_cl = len(ev[f"pfcl_{tag}_energy"])
    out = {k: np.zeros(n_cl) for k in (
        "sigma_x", "sigma_y", "sigma_z", "pterror", "etaerror", "phierror",
        "etaerror1", "phierror1", "etaerror2", "phierror2",
        "etaerror3", "phierror3", "etaerror4", "phierror4",
    )}
    out["min_dR_track"], out["near_track_pt"], out["sum_pt_dR10"], \
        out["n_trk_dR01"], out["n_trk_dR02"], out["n_trk_dR03"], out["n_trk_dR04"], out["n_trk_dR05"] = \
        compute_near_track_features(ev[f"pfcl_{tag}_eta"], ev[f"pfcl_{tag}_phi"],
                                     ev["track_eta"], ev["track_phi_vtx"], ev["track_pt"])
    rh_energy = ev[f"rh_{tag}_energy"]
    rh_depth = ev[f"rh_{tag}_depth"]
    rh_x = ev[f"rh_{tag}_x"]
    rh_y = ev[f"rh_{tag}_y"]
    rh_z = ev[f"rh_{tag}_z"]
    n_rh = len(rh_energy)

    for ic in range(n_cl):
        idxs = np.asarray(ev[f"pfcl_{tag}_rh_index"][ic], dtype=np.int64)
        fracs = np.asarray(ev[f"pfcl_{tag}_rh_fraction"][ic], dtype=np.float64)
        valid = (idxs >= 0) & (idxs < n_rh)
        idxs, fracs = idxs[valid], fracs[valid]
        if len(idxs) == 0:
            continue
        cl_phi = float(ev[f"pfcl_{tag}_phi"][ic])

        hitE = rh_energy[idxs] * fracs
        hx, hy, hz = rh_x[idxs], rh_y[idxs], rh_z[idxs]
        depths = rh_depth[idxs]

        eta_phi = [_xyz_to_eta_phi(hx[k], hy[k], hz[k]) for k in range(len(idxs))]
        hit_eta = np.array([p[0] for p in eta_phi])
        hit_phi_rel = np.array([_delta_phi(p[1], cl_phi) for p in eta_phi])

        if len(idxs) > 1:
            out["sigma_x"][ic] = _weighted_stddev(hx, hitE)
            out["sigma_y"][ic] = _weighted_stddev(hy, hitE)
            out["sigma_z"][ic] = _weighted_stddev(hz, hitE)
            out["pterror"][ic] = _weighted_stddev(hitE, np.ones_like(hitE))
            out["etaerror"][ic] = _weighted_stddev(hit_eta, hitE)
            out["phierror"][ic] = _weighted_stddev(hit_phi_rel, hitE)

        for d in (1, 2, 3, 4):
            sel = (depths == d) if d < 4 else (depths >= d)
            if np.sum(sel) > 1:
                out[f"etaerror{d}"][ic] = _weighted_stddev(hit_eta[sel], hitE[sel])
                out[f"phierror{d}"][ic] = _weighted_stddev(hit_phi_rel[sel], hitE[sel])
    return out


def compute_pfcluster_hoe_features(ev, dR_cut=0.1):
    """Nearby opposite-calorimeter-type energy fraction ("H/E"-style
    discriminant) for PFClusterECAL/HCAL. For each ECAL cluster: the
    fraction of (own + dR-matched nearby HCAL) energy that is HCAL, within
    dR_cut; symmetric for each HCAL cluster w.r.t. nearby ECAL energy.
    Purely RECO-level (only this cluster's own eta/phi/correctedEnergy and
    the other collection's -- no truth), same dR-matching technique
    compute_trackster_features already uses for near_track_pt/sum_pt_dR10,
    so it's reproducible online from the same PFCluster collections.
    dR_cut=0.1 matches that function's own tight-cone convention (the two
    calorimeter sections sit at consecutive z in the same HGCal endcap, so a
    single shower's ECAL/HCAL barycenters stay well within this cone).
    Returns (hoe_ecal, hoe_hcal), one array per collection."""
    ecal_eta = ev["pfcl_ecal_eta"]; ecal_phi = ev["pfcl_ecal_phi"]
    ecal_e = ev["pfcl_ecal_correctedEnergy"].astype(np.float64)
    hcal_eta = ev["pfcl_hcal_eta"]; hcal_phi = ev["pfcl_hcal_phi"]
    hcal_e = ev["pfcl_hcal_correctedEnergy"].astype(np.float64)

    def _nearby_sum(seed_eta, seed_phi, other_eta, other_phi, other_e):
        n = len(seed_eta)
        out = np.zeros(n)
        if len(other_eta) == 0:
            return out
        for k in range(n):
            deta = other_eta - float(seed_eta[k])
            dphi = np.arctan2(np.sin(other_phi - float(seed_phi[k])), np.cos(other_phi - float(seed_phi[k])))
            dR = np.sqrt(deta**2 + dphi**2)
            out[k] = float(np.sum(other_e[dR < dR_cut]))
        return out

    nearby_hcal_for_ecal = _nearby_sum(ecal_eta, ecal_phi, hcal_eta, hcal_phi, hcal_e)
    nearby_ecal_for_hcal = _nearby_sum(hcal_eta, hcal_phi, ecal_eta, ecal_phi, ecal_e)

    eps = 1e-6
    hoe_ecal = nearby_hcal_for_ecal / (ecal_e + nearby_hcal_for_ecal + eps)
    hoe_hcal = nearby_ecal_for_hcal / (hcal_e + nearby_ecal_for_hcal + eps)
    return hoe_ecal, hoe_hcal
# =====================================================================================
# End of shared infrastructure. Everything below is this module's own
# (formerly "scenario-2") truth-resolution logic.
# =====================================================================================

# Boundary-strip half-widths around the two physical transitions. Centers are
# standard CMS geometry (EB/EE) / the forward-region study's own findings
# (endcap/forward: PFClusterHF genuine reach starts ~2.9, TracksterLinks'
# genuine reach fades by ~3.0-3.2). Half-widths are a first guess, NOT
# empirically tuned yet (unlike the forward-region boundary, the EB/EE strip
# has not been separately studied) -- easy to retune here once we have data.
ETA_EB_EE = 1.479
ETA_EB_EE_HALF = 0.1
ETA_EE_FWD = 3.0
ETA_EE_FWD_HALF = 0.2

# Fixed species priority for resolving a contested ELEM_TRACK -- lower wins.
# Agreed explicitly: muon's track identification is more distinctive/reliable
# than a generic charged hadron's; an electron only ever reaches Track at all
# after its own GSF has already failed, so it keeps that same edge over a
# generic hadron once it gets there.
TRACK_SPECIES_PRIORITY = {"muon": 0, "electron": 1, "charged_hadron": 2}


def collect_connections(ev, elem_type, idx_key, score_key, sharedE_key, self_score_arr, elem_energy_arr,
                         offset=0, pt_min=None):
    """Same admission gate as v1's collect_connections (unchanged thresholds,
    unchanged per-species lookup) -- the only additions are 'shared_energy'
    per connection (read from the TruthBranch2<X>_sharedEnergy branches that
    v1 already pulls into `ev` but never uses downstream), and an optional
    pt_min gate on the TRUTH branch's own pt (not the reco element's), applied
    identically in every one of the 6 calls per event (see make_graph) so a
    truth branch below pt_min is excluded from matching entirely -- it never
    becomes a connection, never counts toward n_zero_candidates/n_lost_all,
    exactly as if it were not in the event at all."""
    connections = []
    idx_lists = ev[idx_key]
    score_lists = ev[score_key]
    sharedE_lists = ev[sharedE_key]
    pdgid = ev["tb_pdgid"]
    tb_charge_arr = ev["tb_charge"]
    isSignal = ev["tb_isSignal"]
    eta = ev["tb_eta"]
    phi = ev["tb_phi"]
    energy = ev["tb_energy"]
    tb_pt = ev["tb_pt"]
    r2t_table = SCORE_THRESHOLD_RECO2TRUTH[elem_type]
    t2r_table = SCORE_THRESHOLD_TRUTH2RECO[elem_type]

    for tb_idx, (idx_arr, score_arr, se_arr) in enumerate(zip(idx_lists, score_lists, sharedE_lists)):
        if len(idx_arr) == 0:
            continue
        if pt_min is not None and float(tb_pt[tb_idx]) <= pt_min:
            continue
        pid = int(pdgid[tb_idx])
        tb_energy = float(energy[tb_idx])
        tb_eta = float(eta[tb_idx])
        tb_phi = float(phi[tb_idx])
        ispu = 0.0 if isSignal[tb_idx] else 1.0
        is_charged = abs(float(tb_charge_arr[tb_idx])) > 0
        skey = _species_key(pid, is_charged)
        r2t_max = r2t_table.get(skey, r2t_table["default"])
        t2r_max = t2r_table.get(skey, t2r_table["default"])
        for elem_idx, score, se in zip(idx_arr, score_arr, se_arr):
            raw_idx = int(elem_idx)
            if score > t2r_max:
                continue
            if raw_idx < len(self_score_arr) and self_score_arr[raw_idx] > r2t_max:
                continue
            elem_energy = float(elem_energy_arr[raw_idx]) if raw_idx < len(elem_energy_arr) else 0.0
            connections.append({
                'tb_idx': tb_idx, 'pid': pid, 'charge': float(tb_charge_arr[tb_idx]),
                'tb_energy': tb_energy, 'tb_eta': tb_eta, 'tb_phi': tb_phi, 'ispu': ispu,
                'element_idx': offset + raw_idx, 'element_type': elem_type,
                'elem_energy': elem_energy, 'truth2reco_score': float(score),
                'is_charged': is_charged, 'shared_energy': float(se),
            })
    return connections


def _priority_chain(pid, is_charged, tb_eta, by_type):
    """Eta-aware priority chain for this ONE truth branch. Charged species
    and electron: identical fixed chains to v1 (no eta dependence). Neutral
    species (photon/neutral_hadron): eta-zone picks the front of the chain,
    with shared_energy (summed over this truth branch's own connections of
    each type) breaking the tie inside the two boundary strips -- see
    ETA_EB_EE/ETA_EE_FWD above and the module docstring point 2."""
    apid = abs(pid)
    if apid == 13:
        return (ELEM_TRACK, ELEM_GSF, ELEM_TRACKSTER, ELEM_PFCLUSTER_HCAL, ELEM_PFCLUSTER_ECAL, ELEM_PFCLUSTER_HF)
    if apid == 11:
        return (ELEM_GSF, ELEM_TRACK, ELEM_TRACKSTER, ELEM_PFCLUSTER_ECAL, ELEM_PFCLUSTER_HCAL, ELEM_PFCLUSTER_HF)
    if is_charged:
        # Generic charged hadron (pion/kaon/proton/... -- anything charged
        # that isn't muon/electron, which are already handled above). Same
        # Track-first treatment as muon, just without GSF (GSF is
        # electron-specific); contested-Track resolution still falls back to
        # TRACK_SPECIES_PRIORITY. Previously this fell through into the
        # neutral-species branch below (which only ever checks apid==22, not
        # is_charged), so charged hadrons never had ELEM_TRACK in their chain
        # at all -- a real bug found via the eta-region loss diagnostic, not
        # the agreed design (see module docstring point 2).
        return (ELEM_TRACK, ELEM_TRACKSTER, ELEM_PFCLUSTER_HCAL, ELEM_PFCLUSTER_ECAL, ELEM_PFCLUSTER_HF)

    is_photon = apid == 22
    calo_primary = ELEM_PFCLUSTER_ECAL if is_photon else ELEM_PFCLUSTER_HCAL
    calo_secondary = ELEM_PFCLUSTER_HCAL if is_photon else ELEM_PFCLUSTER_ECAL
    abs_eta = abs(tb_eta)

    def typesum(t):
        cs = by_type.get(t)
        return sum(c['shared_energy'] for c in cs) if cs else 0.0

    if abs_eta < ETA_EB_EE - ETA_EB_EE_HALF:
        order = [calo_primary, ELEM_TRACKSTER, calo_secondary]
    elif abs_eta < ETA_EB_EE + ETA_EB_EE_HALF:
        a, b = (ELEM_TRACKSTER, calo_primary) if typesum(ELEM_TRACKSTER) >= typesum(calo_primary) \
            else (calo_primary, ELEM_TRACKSTER)
        order = [a, b, calo_secondary]
    elif abs_eta < ETA_EE_FWD - ETA_EE_FWD_HALF:
        order = [ELEM_TRACKSTER, calo_primary, calo_secondary]
    elif abs_eta < ETA_EE_FWD + ETA_EE_FWD_HALF:
        a, b = (ELEM_TRACKSTER, ELEM_PFCLUSTER_HF) if typesum(ELEM_TRACKSTER) >= typesum(ELEM_PFCLUSTER_HF) \
            else (ELEM_PFCLUSTER_HF, ELEM_TRACKSTER)
        order = [a, b, calo_primary, calo_secondary]
    else:
        order = [ELEM_PFCLUSTER_HF, ELEM_TRACKSTER, calo_primary, calo_secondary]

    if ELEM_PFCLUSTER_HF not in order:
        order.append(ELEM_PFCLUSTER_HF)
    return tuple(order)


def resolve_truth_branches(connections, all_truth_species):
    """Global iterative resolution -- see module docstring point 3 for the
    algorithm. Returns (split, stats); `split` has the same schema as v1's
    split_truth_branches output (consumed unchanged by prepare_normalized_table).
    `stats['n_zero_candidates']` / `stats['n_lost_all']`: dict species -> count,
    see module docstring point 4.

    `all_truth_species`: dict tb_idx -> species_key for EVERY truth branch
    under consideration (i.e. every truth branch passing the pt_min gate),
    independent of whether it has any admitted connection at all. Needed
    because a truth branch with literally zero admitted connections in every
    element type never appears in `connections` -- without this, it would
    silently vanish from both n_zero_candidates and n_lost_all (neither
    counter would ever see it), undercounting the true unmatched rate."""
    by_tb = defaultdict(list)
    for c in connections:
        by_tb[c['tb_idx']].append(c)

    tb_info = {}
    for tb_idx, conns in by_tb.items():
        by_type = defaultdict(list)
        for c in conns:
            by_type[c['element_type']].append(c)
        pid = conns[0]['pid']; is_charged = conns[0]['is_charged']; tb_eta = conns[0]['tb_eta']
        tb_phi = conns[0]['tb_phi']
        skey = _species_key(pid, is_charged)
        chain = _priority_chain(pid, is_charged, tb_eta, by_type)
        tb_info[tb_idx] = dict(pid=pid, is_charged=is_charged, skey=skey, chain=chain, by_type=by_type,
                                tb_energy=conns[0]['tb_energy'], tb_eta=tb_eta, tb_phi=tb_phi,
                                ispu=conns[0]['ispu'], charge=conns[0]['charge'])

    n_zero_candidates = defaultdict(int)
    n_lost_all = defaultdict(int)

    # Truth branches with literally zero admitted connections in ANY element
    # type never entered tb_info above -- count them here directly, since
    # the advance()-based loop below only ever sees tb_idx values that are
    # already in tb_info.
    for tb_idx, skey in all_truth_species.items():
        if tb_idx not in tb_info:
            n_zero_candidates[skey] += 1

    claim_type = {}
    claim_elems = {}
    chain_pos = {}
    forbidden = defaultdict(set)

    def advance(tb_idx):
        info = tb_info[tb_idx]
        chain = info['chain']; by_type = info['by_type']
        pos = chain_pos.get(tb_idx, -1) + 1
        while pos < len(chain):
            t = chain[pos]
            cands = by_type.get(t)
            if cands:
                elems = {c['element_idx'] for c in cands if c['element_idx'] not in forbidden[tb_idx]}
                if elems:
                    chain_pos[tb_idx] = pos
                    claim_type[tb_idx] = t
                    claim_elems[tb_idx] = elems
                    return True
            pos += 1
        chain_pos[tb_idx] = len(chain)
        claim_type[tb_idx] = None
        claim_elems[tb_idx] = set()
        return False

    for tb_idx in tb_info:
        if not advance(tb_idx):
            n_zero_candidates[tb_info[tb_idx]['skey']] += 1

    active = {tb_idx for tb_idx in tb_info if claim_type[tb_idx] is not None}
    while True:
        owners = defaultdict(list)
        for tb_idx in active:
            for e in claim_elems[tb_idx]:
                owners[e].append(tb_idx)
        contested = {e: tbs for e, tbs in owners.items() if len(tbs) > 1}
        if not contested:
            break

        losers_to_retry = set()
        for e, tbs in contested.items():
            elem_type = claim_type[tbs[0]]
            if elem_type == ELEM_TRACK and all(tb_info[t]['is_charged'] for t in tbs):
                claimants = []
                for t in tbs:
                    se = next(c['shared_energy'] for c in tb_info[t]['by_type'][ELEM_TRACK] if c['element_idx'] == e)
                    claimants.append((t, tb_info[t]['skey'], se))
                winner = min(claimants, key=lambda c: (TRACK_SPECIES_PRIORITY.get(c[1], 99), -c[2], c[0]))[0]
            else:
                claimants = []
                for t in tbs:
                    se = next(c['shared_energy'] for c in tb_info[t]['by_type'][elem_type] if c['element_idx'] == e)
                    claimants.append((t, se))
                winner = max(claimants, key=lambda c: (c[1], -c[0]))[0]

            for t in tbs:
                if t == winner:
                    continue
                claim_elems[t].discard(e)
                forbidden[t].add(e)
                losers_to_retry.add(t)

        for t in losers_to_retry:
            if not claim_elems[t]:
                if not advance(t):
                    n_lost_all[tb_info[t]['skey']] += 1
                    active.discard(t)

    split = []
    new_idx = 0
    for tb_idx, info in tb_info.items():
        elems = claim_elems.get(tb_idx)
        t = claim_type.get(tb_idx)
        if not elems or t is None:
            continue
        chosen = [c for c in info['by_type'][t] if c['element_idx'] in elems]
        total_energy = sum(c['elem_energy'] for c in chosen)
        if total_energy <= 0:
            total_energy = float(len(chosen)); weights = [1.0] * len(chosen)
        else:
            weights = [c['elem_energy'] for c in chosen]
        for c, w in zip(chosen, weights):
            sf = w / total_energy
            split.append({
                'original_idx': tb_idx, 'new_idx': new_idx,
                'element_idx': c['element_idx'], 'element_type': c['element_type'],
                'energy': info['tb_energy'] * sf, 'pid': info['pid'], 'charge': info['charge'],
                'eta': info['tb_eta'], 'phi': info['tb_phi'], 'ispu': info['ispu'], 'weight': w,
                'truth2reco_score': c['truth2reco_score'],
            })
            new_idx += 1

    stats = dict(n_zero_candidates=dict(n_zero_candidates), n_lost_all=dict(n_lost_all))
    return split, stats


# =====================================================================================
# Graph assembly -- element-building is an EXACT copy of v1's make_graph (unchanged
# physics/features); only the truth-branch -> reco-element section at the end differs.
# =====================================================================================
def make_graph(ev, use_superclustering=False, pt_min=None):
    g = nx.DiGraph()

    n_ts = len(ev["ts_energy"])
    n_tracks = len(ev["track_pt"])
    n_ts_eg = len(ev["tsEG_energy"]) if use_superclustering else 0

    # -- tracksters ------------------------------------------------------------------
    ts_min_dR, ts_near_pt, ts_depth, ts_sum_pt10, \
        ts_n_trk01, ts_n_trk02, ts_n_trk03, ts_n_trk04, ts_n_trk05 = compute_trackster_features(ev)

    ts_eta = ev["ts_eta"]; ts_phi = ev["ts_phi"]
    ts_pt = ev["ts_pt"]; ts_en = ev["ts_energy"]
    _theta = 2.0 * np.arctan(np.exp(-ts_eta.astype(np.float64)))
    _px = ts_pt * np.cos(ts_phi); _py = ts_pt * np.sin(ts_phi); _pz = ts_en * np.cos(_theta)

    g.add_nodes_from(
        (("elem", i), dict(
            typ=ELEM_TRACKSTER, pt=float(ts_pt[i]), energy=float(ts_en[i]),
            eta=float(ts_eta[i]), phi=float(ts_phi[i]), charge=0.0,
            px=float(_px[i]), py=float(_py[i]), pz=float(_pz[i]),
            em_energy=float(ev["ts_em_energy"][i]), bary_z=float(ev["ts_z"][i]),
            # nhits: number of constituent LayerClusters (the Trackster's own
            # "vertices" ARE LayerCluster refs -- same count n_clusters below
            # already uses; previously hardcoded 0.0, never actually computed).
            nhits=float(len(ev["ts_vertices_z"][i])),
            min_dR_track=float(ts_min_dR[i]), near_track_pt=float(ts_near_pt[i]),
            shower_depth=float(ts_depth[i]), sum_pt_dR10=float(ts_sum_pt10[i]),
            n_trk_dR01=float(ts_n_trk01[i]), n_trk_dR02=float(ts_n_trk02[i]),
            n_trk_dR03=float(ts_n_trk03[i]), n_trk_dR04=float(ts_n_trk04[i]),
            n_trk_dR05=float(ts_n_trk05[i]),
            n_clusters=float(len(ev["ts_vertices_z"][i])),
            ts_time=float(ev["ts_time"][i]) if len(ev["ts_time"]) > i else 0.0,
            ts_time_err=float(ev["ts_time_err"][i]) if len(ev["ts_time_err"]) > i else 0.0,
            truth_score_reco2truth=float(ev["ts_self_score"][i]),
        ))
        for i in range(n_ts)
    )

    # -- general tracks ----------------------------------------------------------------
    # phi: vertex phi (track_phi_vtx), NOT track_phi (= hgcal_phi, the
    # HGCal-face extrapolation) -- a track's own kinematics (phi/px/py) must
    # be at the same reference surface as its eta (vertex) and its reported
    # track_phi_err (a vertex-level fit uncertainty), not mixed across two
    # different surfaces that can differ by O(1) rad for low-pt tracks.
    trk_pt = ev["track_pt"]; trk_p = ev["track_p"]
    trk_eta = ev["track_eta"]; trk_phi = ev["track_phi_vtx"]; trk_chg = ev["track_charge"]
    safe_eta = np.where(np.abs(trk_eta) < 10, trk_eta, 0.0)
    _pz_trk = trk_pt * np.sinh(safe_eta.astype(np.float64))

    track_nodes = []
    for itrk in range(n_tracks):
        track_nodes.append((("elem", n_ts + itrk), dict(
            typ=ELEM_TRACK, pt=float(trk_pt[itrk]), energy=float(trk_p[itrk]),
            eta=float(trk_eta[itrk]), phi=float(trk_phi[itrk]), charge=float(trk_chg[itrk]),
            px=float(trk_pt[itrk] * math.cos(trk_phi[itrk])),
            py=float(trk_pt[itrk] * math.sin(trk_phi[itrk])), pz=float(_pz_trk[itrk]),
            nhits=float(ev["track_nhits"][itrk]),
            track_muon_type=float(ev["track_muon_type"][itrk]),
            track_muon_dt_hits=float(ev["track_muon_dt_hits"][itrk]),
            track_muon_csc_hits=float(ev["track_muon_csc_hits"][itrk]),
            track_pt_err=float(ev["track_pt_err"][itrk]),
            track_eta_err=float(ev["track_eta_err"][itrk]),
            track_phi_err=float(ev["track_phi_err"][itrk]),
            track_lambda_err=float(ev["track_lambda_err"][itrk]),
            track_qoverp_err=float(ev["track_qoverp_err"][itrk]),
            track_vx=float(ev["track_vx"][itrk]), track_vy=float(ev["track_vy"][itrk]),
            track_vz=float(ev["track_vz"][itrk]),
            truth_score_reco2truth=float(ev["track_self_score"][itrk]),
        )))
    g.add_nodes_from(track_nodes)

    # -- GSF element ---------------------------------------------------------------------
    gsf_pt = ev["gsf_track_ptMode"]; gsf_eta = ev["gsf_track_etaMode"]; gsf_phi = ev["gsf_track_phiMode"]
    n_gsf = len(gsf_pt)
    gsf_offset = n_ts + n_tracks + (n_ts_eg if use_superclustering else 0)
    gsf_min_dR, gsf_near_pt, gsf_near_pt_ratio = compute_gsf_track_features(gsf_eta, gsf_phi, gsf_pt, ev)

    track_to_gsfele_idx = ev["gsf_track_to_gsfele_idx"]
    for igsf in range(n_gsf):
        node = dict(
            typ=ELEM_GSF, pt=float(gsf_pt[igsf]), eta=float(gsf_eta[igsf]), phi=float(gsf_phi[igsf]),
            min_dR_track=float(gsf_min_dR[igsf]), near_track_pt=float(gsf_near_pt[igsf]),
            near_track_pt_ratio=float(gsf_near_pt_ratio[igsf]),
            truth_score_reco2truth=float(ev["gsftrack_self_score"][igsf]),
            energy=float(ev["gsf_track_pMode"][igsf]), charge=float(ev["gsf_track_charge"][igsf]),
            px=float(ev["gsf_track_pxMode"][igsf]), py=float(ev["gsf_track_pyMode"][igsf]),
            pz=float(ev["gsf_track_pzMode"][igsf]), nhits=float(ev["gsf_track_nhits"][igsf]),
            track_pt_err=float(ev["gsf_track_ptModeError"][igsf]),
            track_eta_err=float(ev["gsf_track_etaModeError"][igsf]),
            track_phi_err=float(ev["gsf_track_phiModeError"][igsf]),
            track_qoverp_err=float(ev["gsf_track_qoverpError"][igsf]),
            track_vx=float(ev["gsf_track_vx"][igsf]), track_vy=float(ev["gsf_track_vy"][igsf]),
            track_vz=float(ev["gsf_track_vz"][igsf]),
        )
        iele = int(track_to_gsfele_idx[igsf])
        if iele >= 0:
            node.update(
                gsfele_dnn_sig_iso=float(ev["gsfele_dnn_sig_iso"][iele]),
                gsfele_dnn_sig_noniso=float(ev["gsfele_dnn_sig_noniso"][iele]),
                gsfele_dnn_bkg_noniso=float(ev["gsfele_dnn_bkg_noniso"][iele]),
                gsfele_dnn_bkg_tau=float(ev["gsfele_dnn_bkg_tau"][iele]),
                gsfele_dnn_bkg_photon=float(ev["gsfele_dnn_bkg_photon"][iele]),
                gsfele_eSuperClusterOverP=float(ev["gsfele_eSuperClusterOverP"][iele]),
                gsfele_eSeedClusterOverP=float(ev["gsfele_eSeedClusterOverP"][iele]),
                gsfele_deltaEtaSuperClusterTrackAtVtx=float(ev["gsfele_deltaEtaSCTrackAtVtx"][iele]),
                gsfele_deltaPhiSuperClusterTrackAtVtx=float(ev["gsfele_deltaPhiSCTrackAtVtx"][iele]),
                gsfele_ecalDrivenSeed=float(bool(ev["gsfele_ecalDrivenSeed"][iele])),
                gsfele_trackerDrivenSeed=float(bool(ev["gsfele_trackerDrivenSeed"][iele])),
            )
        g.add_node(("elem", gsf_offset + igsf), **node)

    # -- EG-supercluster tracksters (optional) -----------------------------------------
    if use_superclustering:
        eg_eta = ev["tsEG_eta"]; eg_phi = ev["tsEG_phi"]; eg_pt = ev["tsEG_pt"]; eg_en = ev["tsEG_energy"]
        _theta_eg = 2.0 * np.arctan(np.exp(-eg_eta.astype(np.float64)))
        _px_eg = eg_pt * np.cos(eg_phi); _py_eg = eg_pt * np.sin(eg_phi); _pz_eg = eg_en * np.cos(_theta_eg)
        g.add_nodes_from(
            (("elem", n_ts + n_tracks + i), dict(
                typ=ELEM_TRACKSTER_EG, is_em=True, pt=float(eg_pt[i]), energy=float(eg_en[i]),
                eta=float(eg_eta[i]), phi=float(eg_phi[i]), charge=0.0,
                px=float(_px_eg[i]), py=float(_py_eg[i]), pz=float(_pz_eg[i]),
                em_energy=float(ev["tsEG_em_energy"][i]), bary_z=float(ev["tsEG_z"][i]),
            ))
            for i in range(n_ts_eg)
        )

    # -- PFClusters ECAL/HCAL/HF --------------------------------------------------------
    pfcl_offset = {}
    next_offset = gsf_offset + n_gsf + (n_ts_eg if use_superclustering else 0)
    hoe_ecal, hoe_hcal = compute_pfcluster_hoe_features(ev)
    hoe_by_tag = {"ecal": hoe_ecal, "hcal": hoe_hcal}
    for tag, elem_type in (("ecal", ELEM_PFCLUSTER_ECAL), ("hcal", ELEM_PFCLUSTER_HCAL), ("hf", ELEM_PFCLUSTER_HF)):
        pfcl_offset[tag] = next_offset
        feats = compute_pfcluster_features(ev, tag)
        n_cl = len(ev[f"pfcl_{tag}_energy"])
        eta = ev[f"pfcl_{tag}_eta"]; phi = ev[f"pfcl_{tag}_phi"]
        energy = ev[f"pfcl_{tag}_correctedEnergy"]
        theta = 2.0 * np.arctan(np.exp(-eta.astype(np.float64)))
        pt = energy * np.sin(theta)
        px = pt * np.cos(phi); py = pt * np.sin(phi); pz = energy * np.cos(theta)
        for ic in range(n_cl):
            g.add_node(("elem", pfcl_offset[tag] + ic), **dict(
                typ=elem_type, pt=float(pt[ic]), energy=float(energy[ic]),
                eta=float(eta[ic]), phi=float(phi[ic]), charge=0.0,
                px=float(px[ic]), py=float(py[ic]), pz=float(pz[ic]),
                em_energy=float(energy[ic]) if tag == "ecal" else 0.0,
                bary_z=float(ev[f"pfcl_{tag}_z"][ic]),
                nhits=float(ev[f"pfcl_{tag}_nRecHits"][ic]),
                pfcl_depth=float(ev[f"pfcl_{tag}_depth"][ic]),
                pfcl_size=float(ev[f"pfcl_{tag}_nRecHits"][ic]),
                pfcl_time=float(ev[f"pfcl_{tag}_time"][ic]),
                pfcl_timeerror=float(ev[f"pfcl_{tag}_timeError"][ic]),
                pfcl_sigma_x=float(feats["sigma_x"][ic]), pfcl_sigma_y=float(feats["sigma_y"][ic]),
                pfcl_sigma_z=float(feats["sigma_z"][ic]), pfcl_pterror=float(feats["pterror"][ic]),
                pfcl_etaerror=float(feats["etaerror"][ic]), pfcl_phierror=float(feats["phierror"][ic]),
                pfcl_etaerror1=float(feats["etaerror1"][ic]), pfcl_phierror1=float(feats["phierror1"][ic]),
                pfcl_etaerror2=float(feats["etaerror2"][ic]), pfcl_phierror2=float(feats["phierror2"][ic]),
                pfcl_etaerror3=float(feats["etaerror3"][ic]), pfcl_phierror3=float(feats["phierror3"][ic]),
                pfcl_etaerror4=float(feats["etaerror4"][ic]), pfcl_phierror4=float(feats["phierror4"][ic]),
                pfcl_hoe=float(hoe_by_tag[tag][ic]) if tag in ("ecal", "hcal") else 0.0,
                min_dR_track=float(feats["min_dR_track"][ic]), near_track_pt=float(feats["near_track_pt"][ic]),
                sum_pt_dR10=float(feats["sum_pt_dR10"][ic]),
                n_trk_dR01=float(feats["n_trk_dR01"][ic]), n_trk_dR02=float(feats["n_trk_dR02"][ic]),
                n_trk_dR03=float(feats["n_trk_dR03"][ic]), n_trk_dR04=float(feats["n_trk_dR04"][ic]),
                n_trk_dR05=float(feats["n_trk_dR05"][ic]),
                truth_score_reco2truth=float(ev[f"pfcl_{tag}_self_score"][ic]),
            ))
        next_offset += n_cl

    # -- truth-branch -> reco-element connections (scenario-2 logic) -------------------
    connections = []
    connections += collect_connections(ev, ELEM_TRACKSTER, "tb2ts_idx", "tb2ts_score", "tb2ts_sharedE",
                                        ev["ts_self_score"], ev["ts_energy"], pt_min=pt_min)
    connections += collect_connections(ev, ELEM_TRACK, "tb2track_idx", "tb2track_score", "tb2track_sharedE",
                                        ev["track_self_score"], ev["track_p"], offset=n_ts, pt_min=pt_min)
    connections += collect_connections(ev, ELEM_PFCLUSTER_ECAL, "tb2pfcl_ecal_idx", "tb2pfcl_ecal_score",
                                        "tb2pfcl_ecal_sharedE", ev["pfcl_ecal_self_score"],
                                        ev["pfcl_ecal_correctedEnergy"], offset=pfcl_offset["ecal"], pt_min=pt_min)
    connections += collect_connections(ev, ELEM_PFCLUSTER_HCAL, "tb2pfcl_hcal_idx", "tb2pfcl_hcal_score",
                                        "tb2pfcl_hcal_sharedE", ev["pfcl_hcal_self_score"],
                                        ev["pfcl_hcal_correctedEnergy"], offset=pfcl_offset["hcal"], pt_min=pt_min)
    connections += collect_connections(ev, ELEM_PFCLUSTER_HF, "tb2pfcl_hf_idx", "tb2pfcl_hf_score",
                                        "tb2pfcl_hf_sharedE", ev["pfcl_hf_self_score"],
                                        ev["pfcl_hf_correctedEnergy"], offset=pfcl_offset["hf"], pt_min=pt_min)
    connections += collect_connections(ev, ELEM_GSF, "tb2gsf_idx", "tb2gsf_score", "tb2gsf_sharedE",
                                        ev["gsftrack_self_score"], ev["gsf_track_pMode"], offset=gsf_offset,
                                        pt_min=pt_min)

    all_truth_species = {}
    tb_pdgid_all = ev["tb_pdgid"]; tb_charge_all = ev["tb_charge"]; tb_pt_all = ev["tb_pt"]
    for b in range(len(tb_pdgid_all)):
        if pt_min is not None and float(tb_pt_all[b]) <= pt_min:
            continue
        is_charged_b = abs(float(tb_charge_all[b])) > 0
        all_truth_species[b] = _species_key(int(tb_pdgid_all[b]), is_charged_b)

    split, stats = resolve_truth_branches(connections, all_truth_species)

    all_elements = sorted(g.nodes, key=lambda x: x[1])
    elem_to_splits = defaultdict(list)
    for sc in split:
        elem_to_splits[sc['element_idx']].append(sc)

    g.graph["elem_to_splits"] = elem_to_splits
    g.graph["all_elements"] = all_elements
    g.graph["resolve_stats"] = stats

    if "genpar_pdgid" in ev and len(ev["genpar_pdgid"]) > 0:
        n_gen = len(ev["genpar_pdgid"])
        pts = ev["genpar_pt"]; etas = ev["genpar_eta"]; phis = ev["genpar_phi"]; ens = ev["genpar_energy"]
        stats_ = ev["genpar_status"]
        gen_nodes_list = [
            (("gen", i), dict(
                pid=abs(int(ev["genpar_pdgid"][i])), pt=float(pts[i]), eta=float(etas[i]),
                phi=float(phis[i]), energy=float(ens[i]), status=int(stats_[i]), num_daughters=0,
            ))
            for i in range(n_gen)
        ]
        g.add_nodes_from(gen_nodes_list)

    return g


def prepare_normalized_table(g):
    """elem_branches is this same module's own (see the shared-infrastructure
    section above) -- make_graph's node attributes and this function's
    output schema always agree by construction."""
    all_elements = g.graph["all_elements"]
    elem_to_splits = g.graph["elem_to_splits"]
    attrs = g.nodes

    n = len(all_elements)
    Xelem = np.recarray((n,), dtype=[(name, np.float32) for name in elem_branches])
    ytarget = np.recarray((n,), dtype=[(name, np.float32) for name in particle_feature_order])
    Xelem.fill(0.0); ytarget.fill(0.0)

    for ielem, elem in enumerate(all_elements):
        nd = attrs[elem]
        for branch in elem_branches:
            if branch in nd:
                Xelem[branch][ielem] = nd[branch]

    for ielem, elem in enumerate(all_elements):
        elem_idx = elem[1]
        splits = elem_to_splits.get(elem_idx, [])
        if splits:
            # By construction (scenario-2 resolution converges to at most one
            # truth-branch owner per element), `splits` here has exactly one
            # entry in the normal case -- the max()/weighted-sum machinery
            # below is v1's multi-owner logic, kept only as a defensive
            # fallback (harmless no-op when len(splits) == 1).
            total_weight = sum(s['weight'] for s in splits) or 1.0
            highest = max(splits, key=lambda s: s['energy'])
            pid = highest['pid']
            w_eta = sum(s['eta'] * s['weight'] for s in splits) / total_weight
            # phi from the TRUTH branch(es), not the reco element -- circular
            # (sin/cos) weighted mean so it stays correct even in the rare
            # multi-owner fallback case; previously this read the reco
            # element's own phi, which scattered a truth particle's energy
            # across several displaced jet-clustering objects whenever it
            # claimed more than one element (see diagnose_target_fragmentation.py).
            w_sin_phi = sum(math.sin(s['phi']) * s['weight'] for s in splits) / total_weight
            w_cos_phi = sum(math.cos(s['phi']) * s['weight'] for s in splits) / total_weight
            w_ispu = sum(s['ispu'] * s['weight'] for s in splits) / total_weight
            total_energy = sum(s['energy'] for s in splits)
            theta = 2.0 * math.atan(math.exp(-abs(float(w_eta))))
            ytarget["charge"][ielem] = highest['charge']
            ytarget["pid"][ielem] = abs(pid)
            ytarget["typ_idx"][ielem] = typ_idx_of(ytarget["pid"][ielem], ytarget["charge"][ielem])
            ytarget["eta"][ielem] = w_eta
            ytarget["sin_phi"][ielem] = w_sin_phi
            ytarget["cos_phi"][ielem] = w_cos_phi
            ytarget["energy"][ielem] = total_energy
            ytarget["pt"][ielem] = total_energy * math.sin(theta)
            ytarget["ispu"][ielem] = w_ispu
            ytarget["simulatorStatus"][ielem] = 1
            Xelem["truth_score_truth2reco"][ielem] = highest['truth2reco_score']
        else:
            nd = attrs[elem]
            ytarget["charge"][ielem] = nd.get("charge", 0.0)
            ytarget["eta"][ielem] = nd.get("eta", 0.0)
            ytarget["sin_phi"][ielem] = math.sin(nd.get("phi", 0.0))
            ytarget["cos_phi"][ielem] = math.cos(nd.get("phi", 0.0))
            ytarget["ispu"][ielem] = 1.0
        ytarget["jet_idx"][ielem] = -1

    return Xelem, ytarget


# =====================================================================================
# Driver -- mirrors v1's process_file_no_progress/process_files/main, plus the new
# unmatched-truth-branch diagnostic aggregation.
# =====================================================================================
def process_file_no_progress(input_file, num_events=-1, start_event=0, use_superclustering=False, pt_min=None):
    import uproot
    tf = uproot.open(input_file)
    if "Events" not in tf:
        return [], {}
    events_tree = tf["Events"]
    total_events = events_tree.num_entries
    if num_events == -1:
        num_events = total_events - start_event
    else:
        num_events = min(num_events, total_events - start_event)

    all_data = []
    agg_stats = {"n_zero_candidates": defaultdict(int), "n_lost_all": defaultdict(int)}
    pt_min = 3.0
    all_events, n_read = read_all_events(events_tree, start_event, num_events, use_superclustering)

    for iev, ev in enumerate(all_events):
        try:
            g = make_graph(ev, use_superclustering=use_superclustering, pt_min=pt_min)
            Xelem, ytarget = prepare_normalized_table(g)

            for skey, cnt in g.graph["resolve_stats"]["n_zero_candidates"].items():
                agg_stats["n_zero_candidates"][skey] += cnt
            for skey, cnt in g.graph["resolve_stats"]["n_lost_all"].items():
                agg_stats["n_lost_all"][skey] += cnt

            truth_jets = compute_truth_jets(g, pt_min=pt_min)
            genmet = compute_genmet(g)
            targetjets = compute_target_jets(ytarget, pt_min=pt_min)
            ytarget_ji = assign_jet_indices(ytarget, targetjets, pt_min=pt_min)

            stable_gen = []
            for node in g.nodes:
                if node[0] != "gen" or g.nodes[node].get("status", 0) != 1:
                    continue
                pid = g.nodes[node]["pid"]
                stable_gen.append([pid, g.nodes[node]["pt"], g.nodes[node]["eta"],
                                   g.nodes[node]["phi"], g.nodes[node]["energy"]])
            stable_gen_array = np.array(stable_gen, dtype=np.float32) if stable_gen else np.array([], dtype=np.float32)

            all_data.append({
                "Xelem": Xelem, "ytarget": ytarget_ji, "genjet": truth_jets,
                "targetjet": targetjets, "genmet": genmet, "pythia": stable_gen_array,
                "event_idx": start_event + iev, "file_name": os.path.basename(input_file),
                "global_event_idx": len(all_data),
            })
        except Exception as e:
            print(f"\nERROR event {start_event + iev} in {input_file}: {e}")
            traceback.print_exc()
    return all_data, {k: dict(v) for k, v in agg_stats.items()}


def _process_file_worker(args):
    input_file, num_events, start_event, use_superclustering, pt_min = args
    return process_file_no_progress(input_file, num_events, start_event, use_superclustering, pt_min)


def process_files(input_list, output_file, num_events=-1, events_per_file=-1,
                   num_workers=None, events_per_pkl=-1, use_superclustering=False, pt_min=None):
    input_list = [f.strip() for f in input_list if f.strip() and not f.startswith('#')]
    if num_workers is None:
        num_workers = min(len(input_list), max(1, multiprocessing.cpu_count() - 1))

    tasks = []
    remaining = num_events
    for f in input_list:
        if num_events > 0 and remaining <= 0:
            break
        n = events_per_file if events_per_file > 0 else (remaining if num_events > 0 else -1)
        tasks.append((f, n, 0, use_superclustering, pt_min))
        if num_events > 0:
            remaining -= (n if n > 0 else 9999999)

    all_data = []
    total_done = 0
    chunk_idx = 0
    agg_stats = {"n_zero_candidates": defaultdict(int), "n_lost_all": defaultdict(int)}
    print(f"Launching {num_workers} parallel workers for {len(tasks)} files ...")
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(_process_file_worker, t): t for t in tasks}
        with tqdm(total=len(tasks), desc="Files", unit="file") as pbar:
            for future in as_completed(futures):
                task = futures[future]
                try:
                    file_data, file_stats = future.result()
                    all_data.extend(file_data)
                    total_done += len(file_data)
                    for skey, cnt in file_stats.get("n_zero_candidates", {}).items():
                        agg_stats["n_zero_candidates"][skey] += cnt
                    for skey, cnt in file_stats.get("n_lost_all", {}).items():
                        agg_stats["n_lost_all"][skey] += cnt
                    pbar.set_postfix(events=total_done)
                    if events_per_pkl > 0:
                        while len(all_data) >= events_per_pkl:
                            chunk = all_data[:events_per_pkl]
                            all_data = all_data[events_per_pkl:]
                            base = output_file.replace('.pkl', '')
                            out_path = f"{base}_{chunk_idx:04d}.pkl"
                            with open(out_path, 'wb') as fh:
                                pickle.dump(chunk, fh, protocol=pickle.HIGHEST_PROTOCOL)
                            chunk_idx += 1
                except Exception as e:
                    print(f"\nERROR in worker for {task[0]}: {e}")
                pbar.update(1)
    return all_data, chunk_idx, {k: dict(v) for k, v in agg_stats.items()}


def main():
    parser = argparse.ArgumentParser(
        description='TICL postprocessing (NanoAOD) -- scenario-2 global fold-back truth splitting')
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, default='truthbranch_graph_data_scenario2.pkl')
    parser.add_argument('--num-events', type=int, default=-1)
    parser.add_argument('--events-per-file', type=int, default=-1)
    parser.add_argument('--max-files', type=int, default=-1)
    parser.add_argument('--num-workers', type=int, default=None)
    parser.add_argument('--events-per-pkl', type=int, default=-1)
    parser.add_argument('--use-superclustering', dest='use_superclustering', action='store_true', default=False)
    parser.add_argument('--pt-min', type=float, default=None,
                         help='Truth-branch pt floor -- a truth branch at or below this pt is excluded from '
                              'matching entirely (never becomes a connection, never counts toward the '
                              'unmatched-truth diagnostic), same convention used throughout the gun-sample '
                              '/ forward-region studies.')
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"ERROR: {args.input} not found!"); return

    if args.input.endswith('.root'):
        input_files = [args.input]
    elif args.input.endswith('.txt'):
        with open(args.input) as f:
            input_files = [l.strip() for l in f if l.strip() and not l.startswith('#') and l.strip().endswith('.root')]
        if args.max_files > 0:
            input_files = input_files[:args.max_files]
        print(f"Found {len(input_files)} ROOT files")
    else:
        print("ERROR: input must be .root or .txt"); return

    missing = [f for f in input_files if not os.path.exists(f)]
    if missing:
        print(f"ERROR: {len(missing)} files missing (first: {missing[0]})"); return

    all_data, chunk_idx, agg_stats = process_files(
        input_files, args.output, args.num_events, args.events_per_file,
        args.num_workers, args.events_per_pkl, args.use_superclustering, args.pt_min)

    if not all_data and chunk_idx == 0:
        print("ERROR: no events processed!"); return

    if args.events_per_pkl > 0:
        if all_data:
            base = args.output.replace('.pkl', '')
            out_path = f"{base}_{chunk_idx:04d}.pkl"
            with open(out_path, 'wb') as f:
                pickle.dump(all_data, f, protocol=pickle.HIGHEST_PROTOCOL)
            chunk_idx += 1
        print(f"\nDone! Total {chunk_idx} PKL files saved.")
    else:
        print(f"\nSaving {len(all_data)} events to {args.output} ...")
        with open(args.output, 'wb') as f:
            pickle.dump(all_data, f, protocol=pickle.HIGHEST_PROTOCOL)

    if all_data:
        n = len(all_data)
        total_elements = sum(len(e['Xelem']) for e in all_data)
        total_cp = sum(np.sum(e['ytarget']['pid'] > 0) for e in all_data)
        for t, name in ((ELEM_TRACK, 'track'), (ELEM_GSF, 'gsf'), (ELEM_TRACKSTER, 'trackster'),
                        (ELEM_PFCLUSTER_ECAL, 'pfcl_ecal'), (ELEM_PFCLUSTER_HCAL, 'pfcl_hcal'),
                        (ELEM_PFCLUSTER_HF, 'pfcl_hf')):
            tot = sum(np.sum(e['Xelem']['typ'] == t) for e in all_data)
            print(f"  avg {name}/event: {tot/n:.1f}")
        print(f"\nDone! Events: {n} | Files: {len(input_files)}")
        print(f"  avg elements/event: {total_elements/n:.1f}")
        print(f"  avg matched (target.pid>0) elements/event: {total_cp/n:.1f}")
        print(f"  superclustering: {args.use_superclustering}")

        print("\nUnmatched truth-branch diagnostic (scenario-2 only distinction):")
        all_species = sorted(set(agg_stats["n_zero_candidates"]) | set(agg_stats["n_lost_all"]))
        for skey in all_species:
            zero = agg_stats["n_zero_candidates"].get(skey, 0)
            lost = agg_stats["n_lost_all"].get(skey, 0)
            print(f"  {skey:16s}: zero_candidates_from_start={zero:7d}  lost_all_in_resolution={lost:7d}  "
                  f"total_unmatched={zero + lost:7d}")
        print("  (zero_candidates_from_start = no admission-passing connection at all, identical to v1's "
              "unmatched case; lost_all_in_resolution = had >=1 connection but lost every contested element "
              "it tried, a failure mode that does not exist in v1's independent-per-truth-branch design)")


if __name__ == "__main__":
    main()
