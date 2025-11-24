# PlatonicRep
<p align="center"> <img src="images/Platonic_3modelAfterT.jpg" alt="Platonic Representation" width="80"/> </p>
Platonic Representation of Foundation Machine Learning Interatomic Potentials

:microscope: **Overview**

Foundation machine learning interatomic potentials (MLIPs) are trained on overlapping chemical spaces, yet their latent representations remain model-specific and incommensurable. This work introduces the Platonic representation—a unified framework that aligns embeddings from diverse MLIPs into a common geometric space.

**Key Contributions:**

:dart: Universal alignment framework: Projects 7+ MLIP models into shared latent space using anchor-based transformation
:bar_chart: Model interoperability: Enables direct cross-model comparison via optimal transport and similarity metrics
:wrench: Practical applications: Zero-shot model stitching, fine-tuning diagnostics, and symmetry-breaking detection
:test_tube: Physical validation: Correlates geometric distortions with prediction failures (phonon dispersions, rotational invariance)

<p align="center"> <img src="assets/graphical_abstract.png" alt="Graphical Abstract" width="800"/> </p>
:rocket: Quick Start
Installation
# Clone repository
git clone https://github.com/YourUsername/platonic-mlip.git
cd platonic-mlip

# Create conda environment
conda create -n platonic python=3.9
conda activate platonic

# Install dependencies
pip install -r requirements.txt

# Install package in editable mode
pip install -e .
Basic Usage
from platonic_mlip import PlatonicTransform
from platonic_mlip.models import load_model

# Load a foundation model
model = load_model("mace-mp-0-large")

# Extract embeddings from structures
embeddings = model.get_embeddings(structures)

# Initialize Platonic transform with K=100 anchors
transform = PlatonicTransform(n_anchors=100, sampling="DIRECT")
transform.fit(embeddings)

# Transform to unified space
unified_embeddings = transform.transform(embeddings)

# Compare models
model2 = load_model("orb-v3-con")
embeddings2 = model2.get_embeddings(structures)
unified_embeddings2 = transform.transform(embeddings2)

# Compute similarity
from platonic_mlip.metrics import compute_similarity
similarity = compute_similarity(unified_embeddings, unified_embeddings2)
print(f"Procrustes Score: {similarity['procrustes']:.3f}")
print(f"mKNN Score: {similarity['mknn']:.3f}")

:open_file_folder: Repository Structure
platonic-mlip/
├── platonic_mlip/              # Main package
│   ├── __init__.py
│   ├── transform.py            # Core Platonic transformation
│   ├── anchors.py              # Anchor selection (DIRECT sampling)
│   ├── metrics.py              # Similarity metrics (Procrustes, mKNN, OT)
│   ├── models/                 # Model wrappers
│   │   ├── __init__.py
│   │   ├── mace.py             # MACE model interface
│   │   ├── sevennet.py         # SevenNet interface
│   │   ├── orb.py              # Orb model interface
│   │   └── base.py             # Base model class
│   ├── embeddings/             # Embedding utilities
│   │   ├── material.py         # Material-level embeddings
│   │   ├── reaction.py         # Reaction embeddings
│   │   └── arithmetic.py       # Embedding arithmetic
│   └── utils/
│       ├── data.py             # Data loading
│       └── visualization.py    # Plotting utilities
├── scripts/                    # Reproduction scripts
│   ├── extract_embeddings.py  # Extract from all models
│   ├── select_anchors.py      # DIRECT anchor selection
│   ├── compute_similarities.py # Cross-model analysis
│   ├── model_stitching.py     # Zero-shot stitching experiments
│   ├── fine_tuning.py         # Fine-tuning diagnostics
│   └── phonon_analysis.py     # Symmetry breaking detection
├── notebooks/                  # Jupyter notebooks
│   ├── 01_basic_alignment.ipynb
│   ├── 02_model_comparison.ipynb
│   ├── 03_embedding_arithmetic.ipynb
│   ├── 04_fine_tuning_diagnostics.ipynb
│   └── 05_reproduce_figures.ipynb
├── data/                       # Data directory
│   ├── embeddings/             # Pre-extracted embeddings (download separately)
│   ├── anchors/                # Pre-computed anchor sets
│   └── structures/             # MP-20 subset (27K structures)
├── tests/                      # Unit tests
│   ├── test_transform.py
│   ├── test_metrics.py
│   └── test_models.py
├── assets/                     # Figures and graphics
├── docs/                       # Documentation
│   ├── installation.md
│   ├── usage.md
│   ├── api_reference.md
│   └── reproduction.md
├── requirements.txt
├── setup.py
├── LICENSE
└── README.md

:bar_chart: Reproducing Paper Results
1. Download Pre-extracted Embeddings
# Download from Zenodo (DOI: 10.XXXX/zenodo.XXXXXXX)
wget https://zenodo.org/record/XXXXXXX/files/embeddings.tar.gz
tar -xzf embeddings.tar.gz -C data/

# Or extract fresh embeddings (requires foundation models installed)
python scripts/extract_embeddings.py --models all --dataset mp20
2. Generate Figures
# Figure 1: Model-specific embeddings (pre-alignment)
python scripts/reproduce_figures.py --figure 1

# Figure 2: Anchor distribution and transformation
python scripts/reproduce_figures.py --figure 2

# Figure 3: Convergence with anchor set size
python scripts/reproduce_figures.py --figure 3

# Figure 4: Model similarity metrics
python scripts/reproduce_figures.py --figure 4

# Figure 5: Fine-tuning and symmetry diagnostics
python scripts/reproduce_figures.py --figure 5

# Table 1: Embedding arithmetic
python scripts/reproduce_figures.py --table 1

# All figures
python scripts/reproduce_figures.py --all
3. Run Full Analysis Pipeline
# Complete reproduction (takes ~2 hours on single GPU)
bash scripts/reproduce_all.sh

:dart: Key Features
1. Anchor-Based Transformation
Transform model-specific embeddings into unified space using cosine similarity to reference anchors:
from platonic_mlip import PlatonicTransform

# Initialize with DIRECT sampling for diverse anchors
transform = PlatonicTransform(
    n_anchors=100,
    sampling="DIRECT",
    reference_model="mace-small"
)

# Fit on reference embeddings
transform.fit(reference_embeddings)

# Transform any model's embeddings
unified_emb = transform.transform(model_embeddings)
2. Cross-Model Similarity Analysis
Compute multiple complementary metrics:
from platonic_mlip.metrics import compute_all_metrics

metrics = compute_all_metrics(
    embeddings_A=unified_emb_mace,
    embeddings_B=unified_emb_orb,
    k_neighbors=10  # for mKNN
)

print(f"Procrustes Score: {metrics['procrustes']:.3f}")
print(f"mKNN Score: {metrics['mknn']:.3f}")
print(f"OT Cost: {metrics['ot_cost']:.3f}")
print(f"SuperScore: {metrics['superscore']:.3f}")
3. Material & Reaction Embeddings
from platonic_mlip.embeddings import MaterialEmbedding, ReactionEmbedding

# Material-level embedding
mat_emb = MaterialEmbedding(atomic_embeddings)
vector = mat_emb.compute(structure)

# Reaction embedding
reaction = ReactionEmbedding(
    reactants=[BaO, TiO2],
    products=[BaTiO3]
)
reaction_vector = reaction.compute(model="mace-large")

# Zero-shot stitching (mix models!)
stitched = reaction.compute_stitched(
    reactant_model="mace-small",
    product_model="orb-v3-con"
)
4. Fine-Tuning Diagnostics
Track embedding evolution to detect catastrophic forgetting:
from platonic_mlip.diagnostics import FineTuningMonitor

monitor = FineTuningMonitor(
    base_model=pretrained_mace,
    transform=platonic_transform
)

# Monitor during training
for epoch in range(n_epochs):
    # ... training loop ...
    
    monitor.log_embeddings(
        epoch=epoch,
        elements=["Cu", "Au"],  # Track specific elements
        structures=test_structures
    )

# Visualize embedding trajectories
monitor.plot_trajectories(save_path="trajectories.png")
monitor.detect_forgetting(threshold=0.3)  # cosine similarity threshold
5. Symmetry Violation Detection
from platonic_mlip.diagnostics import symmetry_check

# Test rotational invariance
rotation_test = symmetry_check(
    model=orb_model,
    structure=BaCeO3,
    rotation_angle=25,
    rotation_axis=[-1, 1, 1]
)

print(f"Embedding similarity: {rotation_test['similarity']:.3f}")
print(f"Symmetry preserved: {rotation_test['is_invariant']}")

# Batch test on multiple structures
results = symmetry_check.batch_test(
    models=["mace-large", "orb-v3-con"],
    structures=test_set,
    generate_report=True
)

:abacus: Supported Models
   Model Architecture Training Data Status     MACE-MP-0-large E(3)-equiv. GNN MPtrj (1.6M) :white_check_mark: Supported   MACE-MP-0-medium E(3)-equiv. GNN MPtrj (1.6M) :white_check_mark: Supported   MACE-MP-0-small E(3)-equiv. GNN MPtrj (1.6M) :white_check_mark: Supported   MACE-OMat E(3)-equiv. GNN OMat24 (110M) :white_check_mark: Supported   SevenNet-OMat Graph NN OMat24 (110M) :white_check_mark: Supported   Orb-v3-conservative Transformer OMat24 (110M) :white_check_mark: Supported   Orb-v3-direct Transformer OMat24 (110M) :white_check_mark: Supported   NequIP-OAM-L E(3)-equiv. GNN OMat24 :white_check_mark: Supported   MACE-MPA-0 E(3)-equiv. GNN MPtrj :white_check_mark: Supported   Adding Custom Models
from platonic_mlip.models import BaseModel

class CustomModel(BaseModel):
    def __init__(self, checkpoint_path):
        # Load your model
        self.model = load_model(checkpoint_path)
    
    def get_embeddings(self, structures):
        # Extract embeddings from latent layer
        return self.model.encode(structures)
    
    @property
    def embedding_dim(self):
        return 256  # Your model's dimension

# Register and use
from platonic_mlip import PlatonicTransform
model = CustomModel("path/to/checkpoint")
embeddings = model.get_embeddings(structures)
unified = transform.transform(embeddings)

:chart_with_upwards_trend: Benchmarking & Performance
Computational Cost
   Operation Input Size Runtime Memory     Anchor selection 280K embeddings ~30 sec ~2 GB   Transformation 280K embeddings ~10 sec ~1 GB   Similarity metrics 280K × 2 models ~2 min ~4 GB   Full pipeline 7 models ~15 min ~8 GB   Alignment Quality
Results on MP-20 dataset (27K structures):
   Model Pair Procrustes mKNN OT Cost SuperScore     MACE-large ↔ MACE-medium 0.94 0.36 0.15 0.85   MACE-large ↔ SevenNet 0.88 0.28 0.42 0.67   MACE-large ↔ Orb-v3-con 0.82 0.08 0.78 0.34
:microscope: Example Applications
1. Model Selection for Transfer Learning
from platonic_mlip import compare_models_for_domain

# Compare which model best represents your target chemistry
target_structures = load_structures("my_catalysts/")
target_embeddings = extract_embeddings(target_structures)

scores = compare_models_for_domain(
    target_embeddings=target_embeddings,
    candidate_models=["mace-large", "mace-omat", "orb-v3-con"],
    metric="superscore"
)

print(f"Best model: {scores['best_model']}")
print(f"Score: {scores['best_score']:.3f}")
2. Uncertainty Quantification via Model Disagreement
from platonic_mlip.uncertainty import ensemble_uncertainty

# Use cross-model disagreement as uncertainty estimate
models = ["mace-large", "sevennet", "orb-v3-con"]
uncertainty = ensemble_uncertainty(
    structure=unknown_structure,
    models=models,
    transform=platonic_transform
)

print(f"Embedding variance: {uncertainty['std']:.3f}")
print(f"High uncertainty: {uncertainty['is_uncertain']}")
3. Building Hybrid Predictors
from platonic_mlip.ensemble import WeightedEnsemble

# Create ensemble with Platonic-space weights
ensemble = WeightedEnsemble(
    models=["mace-large", "mace-omat", "sevennet"],
    weighting="similarity",  # Weight by embedding similarity
    transform=platonic_transform
)

# Predict with uncertainty
energy, uncertainty = ensemble.predict(structure, return_std=True)

:books: Citation
If you use this code or findings in your research, please cite:
@article{li2025platonic,
  title={Platonic Representation of Foundation Machine Learning Interatomic Potentials},
  author={Li, Zhenzhu and Walsh, Aron},
  journal={arXiv preprint arXiv:2XXX.XXXXX},
  year={2025}
}

:handshake: Contributing
We welcome contributions! Please see CONTRIBUTING.md for guidelines.
Development Setup
# Install development dependencies
pip install -r requirements-dev.txt

# Install pre-commit hooks
pre-commit install

# Run tests
pytest tests/ -v

# Check code style
black platonic_mlip/
flake8 platonic_mlip/
Reporting Issues
Found a bug or have a feature request? Please open an issue with:
Clear description
Minimal reproducible example
Environment details (Python version, package versions)

:book: Documentation
Full documentation available at https://platonic-mlip.readthedocs.io
Installation Guide
User Guide
API Reference
Reproducing Paper Results
FAQ

:card_index_dividers: Data Availability
Pre-computed Embeddings
All pre-extracted embeddings from 7 foundation models are available on Zenodo:

Contents:
embeddings_mace_large.npy (282,847 × 128)
embeddings_mace_medium.npy (282,847 × 128)
embeddings_mace_small.npy (282,847 × 128)
embeddings_sevennet_omat.npy (282,847 × 128)
embeddings_mace_omat.npy (282,847 × 128)
embeddings_orb_v3_con.npy (282,847 × 256)
embeddings_orb_v3_dir.npy (282,847 × 256)
anchor_indices_K100.npy (100 atomic indices)
structure_metadata.json (MP-20 structure information)
Total size: ~4.2 GB compressed
MP-20 Structures
The 27,136 structures used for embedding extraction are a subset of the MP-20 dataset:
Original source: CDVAE Repository
Our subset: Available in data/structures/
Format: ASE-compatible .extxyz files

:scales: License
This project is licensed under the MIT License - see LICENSE file for details.
Foundation model checkpoints retain their original licenses:
MACE models: MIT License
SevenNet: LGPL-3.0
Orb models: Custom License

:pray: Acknowledgments
MACE development team for E(3)-equivariant architecture
Orbital Materials for Orb model checkpoints
Materials Project for MPtrj dataset
Open Materials Initiative for OMat24 dataset
DIRECT sampling strategy from Qi et al., npj Comp. Mat. 2024
Relative representation framework from Moschella et al., ICLR 2023
Funding:
EPSRC AI for Chemistry Hub (EP/Y028775/1, EP/Y028759/1)
UK Materials and Molecular Modelling Hub (EP/T022213/1)

:telephone_receiver: Contact
Zhenzhu Li: zhenzhu.li@imperial.ac.uk
Aron Walsh: a.walsh@imperial.ac.uk
Lab Website: Walsh Materials Design Group
Issues: GitHub Issues
Twitter: @MaterialsTheory

:link: Related Projects
MACE - E(3)-equivariant interatomic potentials
SevenNet - Scalable graph neural network potentials
Orb - Large-scale foundation models
Matbench Discovery - MLIP benchmarking
ALIGNN - Graph neural network framework
CHGNet - Charge-informed potential

:bar_chart: Project Stats


 <p align="center"> Made with :heart: by the <a href="https://wmd-group.github.io">Walsh Materials Design Group</a> </p>
:world_map: Roadmap
[ ] v1.0 (Current): Core framework + paper reproduction
[ ] v1.1: Support for molecular systems (QM9, OC20)
[ ] v1.2: Integration with ASE and Pymatgen
[ ] v1.3: Web interface for model comparison
[ ] v2.0: Real-time alignment during training
[ ] v2.1: Multi-modal alignment (structure + properties)
[ ] v3.0: Foundation model zoo with automatic alignment
Contributions toward these goals are welcome!

Last Updated: January 2025
