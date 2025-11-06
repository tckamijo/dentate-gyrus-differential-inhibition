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
src/
├── experiments/          # Main experimental scripts
│   ├── differential_inhibition_v2_0c.py  # Main successful model
│   ├── bayesian_pattern_separation.py
│   ├── differential_inhibition_v2_0b.py
│   ├── differential_inhibition_v3_0w.py
│   ├── differential_inhibition_v2.0c_jittered.py
│   └── differential_inhibition_v2.0c_poisson.py
│
├── analysis/            # Statistical analysis
│   ├── statistical_analysis_complete.py
│   └── create_jitter_dose_response.py
│
├── visualization/       # Figure generation
│   ├── create_figures_1to4.py
│   ├── create_figure5.py
│   └── create_figure6.py
│
├── models/             # Model definitions
│   └── pd_decomposition_model.py
│
├── utils/              # Utility functions
│   ├── spatial_pattern_generator.py
│   └── diagnose_time_step_precision.py
│
├── results/            # Experimental results (JSON)
│   ├── phase1/
│   ├── phase2/
│   │   ├── v1.3_uniform/
│   │   ├── v2.0c_differential_continuous/  # Main results
│   │   ├── v2.0b_differential_binary/
│   │   └── v3.0w_differential_weighted/
│   └── temporal_structure/
│
└── figures/            # Generated figures (PNG + TIFF)
    ├── main/           # Main manuscript figures
    └── supplementary/  # Supplementary figures
```

## 🚀 Quick Start

### Requirements

```bash
pip install numpy scipy matplotlib pandas seaborn statsmodels
pip install neuron  # NEURON simulator
```

### Running the Main Analysis

```bash
# Run the successful differential inhibition model
cd src/experiments
python differential_inhibition_v2_0c.py

# Generate all figures
cd ../visualization
python create_figures_1to4.py
python create_figure5.py
python create_figure6.py

# Perform statistical analysis
cd ../analysis
python statistical_analysis_complete.py
```

### Reproduce Key Results

```bash
# Phase 2 comparison (all 4 versions)
cd src/experiments
python bayesian_pattern_separation.py          # V1.3 Uniform
python differential_inhibition_v2_0c.py        # V2.0-C Differential ⭐
python differential_inhibition_v2_0b.py        # V2.0-B Binary
python differential_inhibition_v3_0w.py        # V3.0-W Weighted

# Temporal structure analysis
python differential_inhibition_v2.0c_jittered.py
python differential_inhibition_v2.0c_poisson.py
```

## 📈 Main Figures

### Figure 6: Differential Inhibition Mechanism

![Figure 6](figures/main/Figure6_Differential_Inhibition.png)

Demonstrates the successful differential inhibition mechanism with:
- A: Network architecture with 40%/20% inhibition
- B: Raster plots showing improved pattern separation
- C: Pattern Separation Index (PSI) comparison
- D: Statistical validation (Cohen's d=0.867, p=0.0013)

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

### Pattern Separation Analysis

- **Similarity metric**: Normalized pattern overlap
- **Input similarity**: 80% (challenging separation task)
- **Pattern Separation Index (PSI)**: 
  ```
  PSI = (Input_Similarity - Output_Similarity) / Input_Similarity
  ```

## 📊 Data Availability

All experimental results are provided as JSON files in the `results/` directory:

- **Phase 1**: Parameter optimization results
- **Phase 2**: Main comparison between inhibition schemes
- **Temporal structure**: Jitter and Poisson spike train analyses

Figure files are available in both PNG (screen viewing) and TIFF (publication-ready, LZW compressed).

## 🛠️ Technical Details

### Simulation Parameters

- **Time step**: 0.025 ms (critical for temporal precision)
- **Simulation duration**: 1000 ms per trial
- **Trials per condition**: 100
- **Temperature**: 35°C (physiological)

### Statistical Analysis

- **Multiple comparisons**: Bonferroni correction
- **Effect size**: Cohen's d
- **Statistical tests**: Wilcoxon signed-rank test (paired data)
- **Significance threshold**: α = 0.05

## 📝 Citation

If you use this code or data, please cite:

```bibtex
@article{kamijo2025differential,
  title={Computational Limits of Differential Lateral Inhibition for Pattern Separation},
  author={Tadanobu Chuyo Kamijo},
  journal={In preparation},
  year={2025}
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

## 🔗 Related Publications

- Yoshimura & Jessell (1990). Primary afferent-evoked synaptic responses and slow potential generation in rat substantia gelatinosa neurons in vitro. *J Neurophysiol*, 62(1), 96-108.
- Tsodyks et al. (1998). The neural code between neocortical pyramidal neurons depends on neurotransmitter release probability. *PNAS*, 95(7), 3948-3993.

## 📚 Documentation

For detailed documentation, see:
- [Quick Start Guide](docs/QUICK_START_GUIDE.md)
- [Complete Results Summary](docs/COMPLETE_RESULTS_SUMMARY.md)
- [Differential Inhibition Analysis](docs/DIFFERENTIAL_INHIBITION_ANALYSIS.md)

---

**Status**: ✅ Research complete, manuscript in preparation  
**Last Updated**: November 6, 2025  
**Version**: 2.0-C (Differential Continuous)
