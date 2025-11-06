# Differential Lateral Inhibition in Dentate Gyrus Pattern Separation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

Computational analysis of differential lateral inhibition mechanisms in hippocampal dentate gyrus pattern separation using biophysically realistic neural network models.

## 🔬 Research Summary

This repository contains the complete code, data, and analyses for investigating how differential lateral inhibition enhances pattern separation in the dentate gyrus. Our key findings demonstrate:

- **Differential inhibition (40%/20% strong/weak) significantly improves pattern separation (+11.6%, p=0.0013, Cohen's d=0.867)**
- **Uniform inhibition (30%) shows no improvement (0.0%, p=1.0)**
- **Binary and weighted inhibition schemes are ineffective**
- **All-or-none temporal precision requirement: <0.03 ms (20-100× stricter than biological constraints)**

## 📊 Key Results

### Phase 2: Inhibition Mechanism Comparison

| Version | Inhibition Type | PSI Improvement | Cohen's d | p-value | Outcome |
|---------|----------------|-----------------|-----------|---------|---------|
| V1.3 | Uniform 30% | 0.0% | 0.000 | 1.0000 | ❌ No effect |
| **V2.0-C** | **Differential 40%/20%** | **+11.6%** | **0.867** | **0.0013*** | ✅ **Success** |
| V2.0-B | Binary | +0.4% | 0.047 | 0.841 | ❌ No effect |
| V3.0-W | Weighted | +1.4% | 0.128 | 0.588 | ❌ No effect |

### Temporal Structure Requirements

| Jitter (ms) | Cohen's d | p-value | Result |
|-------------|-----------|---------|--------|
| 0.000 (Regular) | +0.867*** | 0.0013 | ✅ Success |
| 0.001 | -0.05 | 0.871 | ❌ Fail |
| 0.010 | -0.05 | 0.871 | ❌ Fail |
| 0.100 | -0.05 | 0.863 | ❌ Fail |
| 3.000 | -0.340 | 0.145 | ❌ Fail |
| Poisson | 0.028 | 0.902 | ❌ Fail |

**Critical Finding**: Sub-millisecond temporal precision is absolutely required for differential inhibition to function.

## 🗂️ Repository Structure

```
dentate-gyrus-differential-inhibition/
├── code/                       # All Python code
│   ├── experiments/            # Main experimental scripts (6 files)
│   │   ├── differential_inhibition_v2_0c.py  # ⭐ Main successful model
│   │   ├── bayesian_pattern_separation.py
│   │   ├── differential_inhibition_v2_0b.py
│   │   ├── differential_inhibition_v3_0w.py
│   │   ├── differential_inhibition_v2.0c_jittered.py
│   │   └── differential_inhibition_v2.0c_poisson.py
│   │
│   ├── analysis/               # Statistical analysis (3 files)
│   │   ├── statistical_analysis_complete.py
│   │   └── create_jitter_dose_response.py
│   │
│   ├── visualization/          # Figure generation (3 files)
│   │   ├── create_figures_1to4.py
│   │   ├── create_figure5.py
│   │   └── create_figure6.py
│   │
│   ├── models/                 # Model definitions (1 file)
│   │   └── pd_decomposition_model.py
│   │
│   └── utils/                  # Utility functions (2 files)
│       ├── spatial_pattern_generator.py
│       └── diagnose_time_step_precision.py
│
├── data/                       # Experimental results
│   ├── phase1/                 # Parameter optimization results
│   │   └── best_parameters.json
│   │
│   ├── phase2/                 # Main comparison results
│   │   ├── v1.3_uniform/
│   │   │   └── bayesian_analysis_20251104_112433.json
│   │   ├── v2.0c_differential_continuous/  # ⭐ Main results
│   │   │   └── differential_inhibition_results_20251104_121624.json
│   │   ├── v2.0b_differential_binary/
│   │   │   └── differential_inhibition_results_20251104_142843.json
│   │   └── v3.0w_differential_weighted/
│   │       └── differential_inhibition_results_20251104_150947.json
│   │
│   └── temporal_structure/     # Timing analysis results
│       ├── differential_inhibition_jittered_results_20251105_065934.json
│       └── poisson_results.json
│
├── figures/                    # Generated figures
│   ├── main/                   # Main manuscript figures (PNG + TIFF)
│   │   ├── Figure1_Stage1_Fits_20251101_102736.png/.tiff
│   │   ├── Figure2_TM_Comparison_20251101_102736.png/.tiff
│   │   ├── Figure3_Weight_Transitions_20251101_102736.png/.tiff
│   │   ├── Figure4_Phase2_Integration_20251101_102736.png/.tiff
│   │   ├── Figure5_Burst_Inhibition.png/.tiff
│   │   ├── Figure6_Differential_Inhibition.png/.tiff ⭐
│   │   └── Supplementary_TM_Table_20251101_102736.png/.tiff
│   │
│   └── supplementary/          # Supplementary figures
│       ├── comparison_comprehensive.png
│       ├── jittered_results_summary_*.png
│       └── V2.0C_Poisson_Results.png
│
├── docs/                       # Documentation (optional)
├── README.md                   # This file
├── LICENSE                     # MIT License
├── requirements.txt            # Python dependencies
└── .gitignore                  # Git ignore rules
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/tckamijo/dentate-gyrus-differential-inhibition.git
cd dentate-gyrus-differential-inhibition

# Install dependencies
pip install -r requirements.txt

# Install NEURON simulator (required)
# See: https://www.neuron.yale.edu/neuron/download
```

### Running Experiments

```bash
# Run the main successful model (V2.0-C)
cd code/experiments
python differential_inhibition_v2_0c.py

# Run all Phase 2 experiments
python bayesian_pattern_separation.py          # V1.3 Uniform
python differential_inhibition_v2_0c.py        # V2.0-C Differential ⭐
python differential_inhibition_v2_0b.py        # V2.0-B Binary
python differential_inhibition_v3_0w.py        # V3.0-W Weighted

# Temporal structure analysis
python differential_inhibition_v2.0c_jittered.py
python differential_inhibition_v2.0c_poisson.py
```

### Generating Figures

```bash
cd code/visualization
python create_figures_1to4.py    # Figures 1-4
python create_figure5.py          # Figure 5 (Temporal structure)
python create_figure6.py          # Figure 6 (Differential inhibition)
```

### Statistical Analysis

```bash
cd code/analysis
python statistical_analysis_complete.py
```

## 📈 Main Figures

### Figure 6: Differential Inhibition Mechanism

![Figure 6](figures/main/Figure6_Differential_Inhibition.png)

**Key components:**
- **A**: Network architecture with 40%/20% inhibition
- **B**: Raster plots showing improved pattern separation
- **C**: Pattern Separation Index (PSI) comparison
- **D**: Statistical validation (Cohen's d=0.867, p=0.0013)

### Figure 5: Temporal Structure Requirements

![Figure 5](figures/main/Figure5_Burst_Inhibition.png)

Shows the strict temporal precision requirement for differential inhibition to function.

## 🔬 Methods

### Network Model

- **Granule cells (GCs)**: 2000 neurons
- **Mossy cells (MCs)**: 60 neurons (3% ratio)
- **Synaptic dynamics**: Tsodyks-Markram model with short-term plasticity
- **Input pathways**: 
  - Direct pathway (DD): EC → GC
  - Mossy pathway (MD): EC → MC → GC (excitatory)
  - Perforant pathway (PD): EC → MC → GC (inhibitory)

### Differential Inhibition Scheme

- **Strong inhibition**: 40% of MC population
- **Weak inhibition**: 20% of MC population
- **Timing**: Sub-millisecond precision required
- **Mechanism**: Activity-dependent differential recruitment

### Analysis Metrics

- **Pattern Separation Index (PSI)**: 
  ```
  PSI = (Input_Similarity - Output_Similarity) / Input_Similarity
  ```
- **Statistical tests**: Wilcoxon signed-rank test (paired data)
- **Effect size**: Cohen's d
- **Multiple comparisons**: Bonferroni correction

## 📊 Data Format

All experimental results are stored as JSON files in `data/`:

```json
{
  "parameters": {...},
  "results": {
    "input_similarity": 0.8,
    "output_similarity": 0.707,
    "psi": 0.116,
    "trials": [...]
  },
  "statistics": {...}
}
```

## 🛠️ Technical Details

### Simulation Parameters

- **Time step**: 0.025 ms (critical for temporal precision)
- **Simulation duration**: 1000 ms per trial
- **Trials per condition**: 100
- **Temperature**: 35°C (physiological)

### Software Dependencies

- Python 3.8+
- NEURON 8.0+ (simulator)
- NumPy, SciPy (numerical computing)
- Matplotlib, Seaborn (visualization)
- Pandas, Statsmodels (statistical analysis)

## 📝 Citation

If you use this code or data, please cite:

```bibtex
@article{kamijo2025differential,
  title={Computational Limits of Differential Lateral Inhibition for Pattern Separation},
  author={Tadanobu Chuyo Kamijo},
  journal={In preparation},
  year={2025},
  url={https://github.com/tckamijo/dentate-gyrus-differential-inhibition}
}
```

## 📧 Contact

- **Author**: 上條中庸 (Tadanobu Chuyo Kamijo)
- **Email**: tadanobu@cs.u-ryukyu.ac.jp
- **Institution**: University of the Ryukyus, Graduate School of Medicine

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- NEURON simulation environment (Hines & Carnevale, 1997)
- Python scientific computing stack (NumPy, SciPy, Matplotlib)
- Statistical analysis tools (statsmodels, pandas)

## 🔗 Related Work

For related research on hippocampal pattern separation and synaptic integration, see our other repositories and publications.

---

**Status**: ✅ Research complete, manuscript in preparation  
**Last Updated**: November 6, 2025  
**Version**: 2.0-C (Differential Continuous)
