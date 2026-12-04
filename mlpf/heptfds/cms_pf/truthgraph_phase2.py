"""cms_pf_truthGraph_phase2 dataset (postprocessing_truthGraph_nano.py pipeline)."""
import os
import cms_utils_phase2_truthGraph as cms_utils_phase2
import numpy as np
import tensorflow_datasets as tfds
import pathlib

X_FEATURES = cms_utils_phase2.X_FEATURES
Y_FEATURES = cms_utils_phase2.Y_FEATURES

_DESCRIPTION = """
Dataset generated with CMSSW and full detector sim.
TICL-based PF reconstruction in HGCAL, built from the postprocessing_truthGraph_nano.py
pipeline (electron-ID features, PFCluster depth/H-over-E, vertex-phi-corrected
track kinematics; see cms_utils_phase2_truthGraph.py for the full X_FEATURES list).

ycand is a placeholder (= ytarget): this pipeline computes no existing
baseline-PF candidate (no NanoAOD PFCandidate collection exists at all; only
the HGCal-endcap-only TICLCandidate, a different scope). Any "model vs.
baseline PF" comparison plot for this dataset is meaningless.
"""
_CITATION = ""


class CmsPfTruthGraphPhase2(tfds.core.GeneratorBasedBuilder):
    """DatasetBuilder for the cms_pf_truthGraph_phase2 dataset."""

    # Required by TFDS even if not using manual_dir
    MANUAL_DOWNLOAD_INSTRUCTIONS = "Using environment variables for path control"

    VERSION = tfds.core.Version(os.environ.get("TFDS_VERSION", "1.0.0"))
    RELEASE_NOTES = {
        "1.0.0": "First truthGraph_phase2 version",
    }
    BUILDER_CONFIGS = [
        tfds.core.BuilderConfig(name=str(group))
        for group in range(1, cms_utils_phase2.NUM_SPLITS + 1)
    ]

    def __init__(self, *args, **kwargs):
        kwargs["file_format"] = tfds.core.FileFormat.ARRAY_RECORD
        # Allow TFDS data dir to be set via environment variable
        if "data_dir" not in kwargs and "TFDS_DATA_DIR" in os.environ:
            kwargs["data_dir"] = os.environ["TFDS_DATA_DIR"]
        super(CmsPfTruthGraphPhase2, self).__init__(*args, **kwargs)

    def _info(self) -> tfds.core.DatasetInfo:
        return tfds.core.DatasetInfo(
            builder=self,
            description=_DESCRIPTION,
            features=tfds.features.FeaturesDict({
                "X":          tfds.features.Tensor(shape=(None, len(X_FEATURES)), dtype=np.float32),
                "ytarget":    tfds.features.Tensor(shape=(None, len(Y_FEATURES)), dtype=np.float32),
                "ycand":      tfds.features.Tensor(shape=(None, len(Y_FEATURES)), dtype=np.float32),
                "genmet":     tfds.features.Scalar(dtype=np.float32),
                "genjets":    tfds.features.Tensor(shape=(None, 4), dtype=np.float32),
                "targetjets": tfds.features.Tensor(shape=(None, 4), dtype=np.float32),
                "pythia":     tfds.features.Tensor(shape=(None, 5), dtype=np.float32),
            }),
            homepage="https://github.com/jpata/particleflow",
            citation=_CITATION,
            metadata=tfds.core.MetadataDict(
                x_features=X_FEATURES,
                y_features=Y_FEATURES
            ),
        )

    def _split_generators(self, dl_manager: tfds.download.DownloadManager):
        # 1. Get input directory from environment
        input_dir = os.environ.get(
            "INPUT_DIR",
            "/eos/cms/store/group/dpg_hgcal/comm_hgcal/moanwar/mlpf/nano/pkl_output_truthGraph_v3/",
        )

        # 2. Get ALL files and SORT them to ensure consistency across parallel jobs
        all_files = sorted([str(f) for f in pathlib.Path(input_dir).glob("*.pkl")])

        # 3. Use the config name (1, 2, 3...) to pick a unique subset of files
        # idx 0 takes files 0, 10, 20...; idx 1 takes 1, 11, 21...
        idx = int(self.builder_config.name) - 1
        num_splits = cms_utils_phase2.NUM_SPLITS
        my_files = all_files[idx::num_splits]

        print(f"Config {self.builder_config.name}: Processing {len(my_files)} files out of {len(all_files)}")

        # 4. Return the generator pointing only to this job's files
        return {
            "train": self._generate_examples(my_files)
        }

    def _generate_examples(self, files):
        return cms_utils_phase2.generate_examples(files)
