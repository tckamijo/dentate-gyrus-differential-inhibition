#!/usr/bin/env python3
"""
Differential Lateral Inhibition with Poisson-distributed inputs (V2.0-C-Poisson)

This script implements differential lateral inhibition where:
- Burst inputs: Poisson-distributed spikes with mean 50 Hz
- Irregular inputs: Poisson-distributed spikes with mean 10 Hz
- Differential inhibition: 40% for burst, 20% for irregular

Comparison with V2.0-C (regular inputs) to test robustness of the mechanism.
"""

import numpy as np
import json
from datetime import datetime
from scipy import stats
import matplotlib.pyplot as plt

# ============================================================================
# Model Parameters
# ============================================================================

# Tsodyks-Markram Synapse Parameters
class SynapseParams:
    """Parameters for Tsodyks-Markram dynamic synapse model"""
    def __init__(self, U=0.5, tau_rec=800, tau_facil=0):
        self.U = U              # Initial release probability
        self.tau_rec = tau_rec  # Recovery time constant (ms)
        self.tau_facil = tau_facil  # Facilitation time constant (ms)

# Three pathways with different dynamics
SYNAPSE_PARAMS = {
    'DD': SynapseParams(U=0.39, tau_rec=36.1, tau_facil=0),    # Direct Drive
    'MD': SynapseParams(U=0.46, tau_rec=403.6, tau_facil=0),   # Modulatory Drive  
    'PD': SynapseParams(U=0.24, tau_rec=4537.3, tau_facil=0)   # Pattern Drive
}

# Simulation parameters
DT = 0.1  # Time step (ms)
SIMULATION_TIME = 1000  # Total simulation time (ms)
N_PATTERNS = 20  # Number of pattern pairs to test

# Input parameters (Poisson distributed)
BURST_RATE = 50  # Mean firing rate for burst input (Hz)
IRREGULAR_RATE = 10  # Mean firing rate for irregular input (Hz)
INPUT_DURATION = 200  # Duration of input period (ms)
INPUT_START = 100  # Start time of input (ms)

# Pattern parameters
N_ACTIVE_CELLS_PATTERN1 = 15  # Active cells in pattern 1
N_ACTIVE_CELLS_PATTERN2 = 12  # Active cells in pattern 2
N_OVERLAP_CELLS = 3  # Overlapping cells

# Inhibition parameters
INHIBITION_BURST = 0.40  # 40% inhibition for burst inputs
INHIBITION_IRREGULAR = 0.20  # 20% inhibition for irregular inputs
IPSP_TAU = 10  # IPSP decay time constant (ms)

# ============================================================================
# Tsodyks-Markram Dynamic Synapse Model
# ============================================================================

class TMMSynapse:
    """Tsodyks-Markram-Markram dynamic synapse"""
    
    def __init__(self, params, dt=DT):
        self.U = params.U
        self.tau_rec = params.tau_rec
        self.tau_facil = params.tau_facil
        self.dt = dt
        self.reset()
    
    def reset(self):
        """Reset synaptic variables"""
        self.x = 1.0  # Available resources
        self.u = self.U  # Release probability
        self.R = 0.0  # Released resources
    
    def step(self, spike):
        """Update synapse for one time step"""
        if spike:
            # Spike arrived: update u, then release
            self.u = self.u + self.U * (1 - self.u)
            self.R = self.u * self.x
            self.x = self.x - self.R
        else:
            # No spike: recovery only
            self.R = 0.0
        
        # Recovery of available resources
        self.x = self.x + (1 - self.x) * self.dt / self.tau_rec
        
        # Decay of release probability
        if self.tau_facil > 0:
            self.u = self.u - self.u * self.dt / self.tau_facil
        else:
            self.u = self.U
        
        return self.R

# ============================================================================
# Poisson Spike Generator
# ============================================================================

def generate_poisson_spikes(rate_hz, duration_ms, dt_ms, start_time_ms=0):
    """
    Generate Poisson-distributed spike train
    
    Parameters:
    -----------
    rate_hz : float
        Mean firing rate in Hz
    duration_ms : float
        Duration of spike train in ms
    dt_ms : float
        Time step in ms
    start_time_ms : float
        Start time of spike train in ms
        
    Returns:
    --------
    spikes : ndarray
        Binary array indicating spikes (1) or no spikes (0)
    """
    n_steps = int(duration_ms / dt_ms)
    # Probability of spike in each time bin
    p_spike = rate_hz * dt_ms / 1000.0
    
    # Generate Poisson spikes
    spikes = np.random.rand(n_steps) < p_spike
    
    return spikes.astype(int)

def create_poisson_input_pattern(rate_hz, simulation_time_ms=SIMULATION_TIME, 
                                  input_start_ms=INPUT_START, 
                                  input_duration_ms=INPUT_DURATION,
                                  dt_ms=DT):
    """
    Create full spike train with Poisson-distributed input period
    
    Returns:
    --------
    spike_train : ndarray
        Binary spike train for entire simulation
    """
    n_total_steps = int(simulation_time_ms / dt_ms)
    spike_train = np.zeros(n_total_steps, dtype=int)
    
    # Generate Poisson spikes during input period
    input_start_idx = int(input_start_ms / dt_ms)
    n_input_steps = int(input_duration_ms / dt_ms)
    
    poisson_spikes = generate_poisson_spikes(rate_hz, input_duration_ms, dt_ms)
    spike_train[input_start_idx:input_start_idx + n_input_steps] = poisson_spikes
    
    return spike_train

# ============================================================================
# Pattern Generation
# ============================================================================

def generate_pattern_pair(n_pattern1=N_ACTIVE_CELLS_PATTERN1,
                          n_pattern2=N_ACTIVE_CELLS_PATTERN2,
                          n_overlap=N_OVERLAP_CELLS):
    """Generate a pair of overlapping patterns"""
    
    # Pattern 1
    pattern1_indices = set(range(n_pattern1))
    
    # Pattern 2: overlap + unique cells
    overlap_indices = set(np.random.choice(list(pattern1_indices), n_overlap, replace=False))
    unique_to_pattern2 = n_pattern2 - n_overlap
    
    # Find indices not in pattern1 for unique pattern2 cells
    max_idx = max(n_pattern1, n_pattern2) + 20
    available_indices = set(range(max_idx)) - pattern1_indices
    unique_pattern2_indices = set(np.random.choice(list(available_indices), 
                                                     unique_to_pattern2, replace=False))
    
    pattern2_indices = overlap_indices | unique_pattern2_indices
    
    return list(pattern1_indices), list(pattern2_indices)

# ============================================================================
# Inhibition Model
# ============================================================================

class TemporalSummationInhibition:
    """Models temporal summation of IPSPs with differential strengths"""
    
    def __init__(self, tau=IPSP_TAU, dt=DT):
        self.tau = tau
        self.dt = dt
        self.ipsp_amplitude = 0.0
    
    def reset(self):
        """Reset IPSP amplitude"""
        self.ipsp_amplitude = 0.0
    
    def step(self, spike, inhibition_strength):
        """Update IPSP for one time step"""
        if spike:
            # Add new IPSP
            self.ipsp_amplitude += inhibition_strength
        
        # Exponential decay
        self.ipsp_amplitude *= np.exp(-self.dt / self.tau)
        
        return self.ipsp_amplitude
    
    def get_inhibition_factor(self):
        """Get current inhibition factor (0 = no inhibition, 1 = complete block)"""
        # Convert IPSP amplitude to inhibition factor
        # Larger IPSP = stronger inhibition
        return np.clip(self.ipsp_amplitude, 0, 1)

# ============================================================================
# Simulation Functions
# ============================================================================

def simulate_pathway_response(spike_train, pathway_name, with_inhibition=False, 
                              inhibition_strength=0.0):
    """
    Simulate single pathway response to spike train
    
    Parameters:
    -----------
    spike_train : ndarray
        Binary spike train
    pathway_name : str
        'DD', 'MD', or 'PD'
    with_inhibition : bool
        Whether to apply lateral inhibition
    inhibition_strength : float
        Strength of inhibition per spike (0-1)
        
    Returns:
    --------
    response : ndarray
        Synaptic response over time
    avg_response : float
        Average response during input period
    """
    params = SYNAPSE_PARAMS[pathway_name]
    synapse = TMMSynapse(params)
    inhibition = TemporalSummationInhibition()
    
    n_steps = len(spike_train)
    response = np.zeros(n_steps)
    
    for i in range(n_steps):
        # Update inhibition
        if with_inhibition:
            ipsp = inhibition.step(spike_train[i], inhibition_strength)
            inhibition_factor = inhibition.get_inhibition_factor()
        else:
            inhibition_factor = 0.0
        
        # Synaptic response
        R = synapse.step(spike_train[i])
        
        # Apply inhibition
        response[i] = R * (1 - inhibition_factor)
    
    # Calculate average response during input period
    input_start_idx = int(INPUT_START / DT)
    input_end_idx = input_start_idx + int(INPUT_DURATION / DT)
    avg_response = np.mean(response[input_start_idx:input_end_idx])
    
    return response, avg_response

def simulate_pattern_separation(pattern1_indices, pattern2_indices, 
                                 burst_or_irregular='burst',
                                 with_inhibition=False):
    """
    Simulate pattern separation for a pair of patterns
    
    Parameters:
    -----------
    pattern1_indices : list
        Indices of active cells in pattern 1
    pattern2_indices : list
        Indices of active cells in pattern 2
    burst_or_irregular : str
        'burst' or 'irregular'
    with_inhibition : bool
        Whether to apply differential lateral inhibition
        
    Returns:
    --------
    dict with responses and PSI
    """
    
    # Determine input rate and inhibition strength
    if burst_or_irregular == 'burst':
        rate = BURST_RATE
        inhibition_strength = INHIBITION_BURST if with_inhibition else 0.0
    else:  # irregular
        rate = IRREGULAR_RATE
        inhibition_strength = INHIBITION_IRREGULAR if with_inhibition else 0.0
    
    # Create Poisson spike trains for all cells
    all_cell_indices = set(pattern1_indices) | set(pattern2_indices)
    spike_trains = {}
    for cell_idx in all_cell_indices:
        spike_trains[cell_idx] = create_poisson_input_pattern(rate)
    
    # Simulate responses for pattern 1
    pattern1_responses = {pathway: [] for pathway in ['DD', 'MD', 'PD']}
    for cell_idx in pattern1_indices:
        for pathway in ['DD', 'MD', 'PD']:
            _, avg_resp = simulate_pathway_response(
                spike_trains[cell_idx], pathway, 
                with_inhibition=with_inhibition,
                inhibition_strength=inhibition_strength
            )
            pattern1_responses[pathway].append(avg_resp)
    
    # Simulate responses for pattern 2
    pattern2_responses = {pathway: [] for pathway in ['DD', 'MD', 'PD']}
    for cell_idx in pattern2_indices:
        for pathway in ['DD', 'MD', 'PD']:
            _, avg_resp = simulate_pathway_response(
                spike_trains[cell_idx], pathway,
                with_inhibition=with_inhibition,
                inhibition_strength=inhibition_strength
            )
            pattern2_responses[pathway].append(avg_resp)
    
    # Calculate mean responses
    pattern1_mean = {
        pathway: np.mean(pattern1_responses[pathway]) 
        for pathway in ['DD', 'MD', 'PD']
    }
    pattern2_mean = {
        pathway: np.mean(pattern2_responses[pathway])
        for pathway in ['DD', 'MD', 'PD']
    }
    
    # Calculate Pattern Separation Index (PSI)
    # PSI = (P1 - P2) / (P1 + P2) for each pathway, then average
    psi_values = {}
    for pathway in ['DD', 'MD', 'PD']:
        p1 = pattern1_mean[pathway]
        p2 = pattern2_mean[pathway]
        if p1 + p2 > 0:
            psi_values[pathway] = (p1 - p2) / (p1 + p2)
        else:
            psi_values[pathway] = 0.0
    
    overall_psi = np.mean(list(psi_values.values()))
    
    return {
        'pattern1_mean': pattern1_mean,
        'pattern2_mean': pattern2_mean,
        'psi_by_pathway': psi_values,
        'overall_psi': overall_psi
    }

# ============================================================================
# Main Experiment
# ============================================================================

def run_differential_inhibition_experiment():
    """
    Run the complete differential inhibition experiment with Poisson inputs
    """
    
    print("=" * 80)
    print("Differential Lateral Inhibition Experiment - V2.0-C-Poisson")
    print("=" * 80)
    print(f"\nPoisson Input Parameters:")
    print(f"  Burst: mean {BURST_RATE} Hz")
    print(f"  Irregular: mean {IRREGULAR_RATE} Hz")
    print(f"  Input duration: {INPUT_DURATION} ms")
    print(f"\nDifferential Inhibition:")
    print(f"  Burst: {INHIBITION_BURST*100:.0f}%")
    print(f"  Irregular: {INHIBITION_IRREGULAR*100:.0f}%")
    print(f"\nNumber of pattern pairs: {N_PATTERNS}")
    print()
    
    results = {
        'burst': {'control': [], 'inhibition': []},
        'irregular': {'control': [], 'inhibition': []}
    }
    
    # Run simulations for all pattern pairs
    for i in range(N_PATTERNS):
        print(f"Processing pattern pair {i+1}/{N_PATTERNS}...", end='\r')
        
        # Generate pattern pair
        pattern1, pattern2 = generate_pattern_pair()
        
        # Burst input
        for condition in ['control', 'inhibition']:
            with_inh = (condition == 'inhibition')
            result = simulate_pattern_separation(
                pattern1, pattern2, 'burst', with_inhibition=with_inh
            )
            results['burst'][condition].append(result['overall_psi'])
        
        # Irregular input
        for condition in ['control', 'inhibition']:
            with_inh = (condition == 'inhibition')
            result = simulate_pattern_separation(
                pattern1, pattern2, 'irregular', with_inhibition=with_inh
            )
            results['irregular'][condition].append(result['overall_psi'])
    
    print()
    
    # Statistical analysis
    print("\n" + "=" * 80)
    print("Results Summary")
    print("=" * 80)
    
    analysis_results = {}
    
    for input_type in ['burst', 'irregular']:
        print(f"\n{input_type.upper()} INPUT (Poisson-distributed, mean {BURST_RATE if input_type=='burst' else IRREGULAR_RATE} Hz):")
        print("-" * 60)
        
        control_psi = np.array(results[input_type]['control'])
        inhibition_psi = np.array(results[input_type]['inhibition'])
        
        # Descriptive statistics
        control_mean = np.mean(control_psi)
        control_std = np.std(control_psi, ddof=1)
        inhibition_mean = np.mean(inhibition_psi)
        inhibition_std = np.std(inhibition_psi, ddof=1)
        
        print(f"Control PSI:    {control_mean:.3f} ± {control_std:.3f}")
        print(f"Inhibition PSI: {inhibition_mean:.3f} ± {inhibition_std:.3f}")
        
        # Change
        psi_change = inhibition_mean - control_mean
        psi_change_pct = (psi_change / control_mean * 100) if control_mean != 0 else 0
        
        print(f"Change:         {psi_change:+.3f} ({psi_change_pct:+.1f}%)")
        
        # Paired t-test
        t_stat, p_value = stats.ttest_rel(inhibition_psi, control_psi)
        
        # Effect size (Cohen's d for paired samples)
        diff = inhibition_psi - control_psi
        cohens_d = np.mean(diff) / np.std(diff, ddof=1)
        
        print(f"\nStatistics:")
        print(f"  Paired t-test: t({N_PATTERNS-1}) = {t_stat:.3f}, p = {p_value:.4f}")
        print(f"  Cohen's d: {cohens_d:.3f}")
        
        # Significance
        if p_value < 0.001:
            sig = "***"
        elif p_value < 0.01:
            sig = "**"
        elif p_value < 0.05:
            sig = "*"
        else:
            sig = "n.s."
        
        print(f"  Significance: {sig}")
        
        # Store results
        analysis_results[input_type] = {
            'control_mean': float(control_mean),
            'control_std': float(control_std),
            'inhibition_mean': float(inhibition_mean),
            'inhibition_std': float(inhibition_std),
            'psi_change': float(psi_change),
            'psi_change_percent': float(psi_change_pct),
            't_statistic': float(t_stat),
            'p_value': float(p_value),
            'cohens_d': float(cohens_d),
            'significance': sig,
            'control_psi_values': control_psi.tolist(),
            'inhibition_psi_values': inhibition_psi.tolist()
        }
    
    # Response suppression analysis
    print("\n" + "=" * 80)
    print("Response Suppression Validation")
    print("=" * 80)
    
    # Simulate single cell responses to measure suppression
    suppression_results = {}
    
    for input_type in ['burst', 'irregular']:
        rate = BURST_RATE if input_type == 'burst' else IRREGULAR_RATE
        inh_strength = INHIBITION_BURST if input_type == 'burst' else INHIBITION_IRREGULAR
        
        # Generate sample spike train
        spike_train = create_poisson_input_pattern(rate)
        
        # Simulate with and without inhibition
        _, control_resp = simulate_pathway_response(spike_train, 'DD', 
                                                     with_inhibition=False)
        _, inh_resp = simulate_pathway_response(spike_train, 'DD',
                                                 with_inhibition=True,
                                                 inhibition_strength=inh_strength)
        
        suppression_pct = (inh_resp - control_resp) / control_resp * 100
        
        target = -40 if input_type == 'burst' else -20
        
        print(f"\n{input_type.upper()}:")
        print(f"  Target suppression: {target:.0f}%")
        print(f"  Achieved suppression: {suppression_pct:.1f}%")
        
        suppression_results[input_type] = {
            'target_percent': float(target),
            'achieved_percent': float(suppression_pct),
            'control_response': float(control_resp),
            'inhibition_response': float(inh_resp)
        }
    
    # Save results
    output_data = {
        'metadata': {
            'version': 'V2.0-C-Poisson',
            'description': 'Differential lateral inhibition with Poisson-distributed inputs',
            'timestamp': datetime.now().isoformat(),
            'parameters': {
                'burst_rate_hz': BURST_RATE,
                'irregular_rate_hz': IRREGULAR_RATE,
                'inhibition_burst': INHIBITION_BURST,
                'inhibition_irregular': INHIBITION_IRREGULAR,
                'n_patterns': N_PATTERNS,
                'input_duration_ms': INPUT_DURATION,
                'ipsp_tau_ms': IPSP_TAU
            }
        },
        'summary': analysis_results,
        'suppression': suppression_results
    }
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"differential_inhibition_poisson_results_{timestamp}.json"
    
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\n\nResults saved to: {output_file}")
    
    return output_data, results

# ============================================================================
# Visualization
# ============================================================================

def create_comparison_plot(results_data, original_v2c_data=None):
    """Create comparison plot between Poisson and regular inputs"""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: PSI comparison for burst
    ax = axes[0, 0]
    burst_data = results_data['summary']['burst']
    
    x_pos = [0, 1]
    means = [burst_data['control_mean'], burst_data['inhibition_mean']]
    stds = [burst_data['control_std'], burst_data['inhibition_std']]
    
    ax.bar(x_pos, means, yerr=stds, capsize=5, alpha=0.7,
           color=['gray', 'green'])
    ax.set_xticks(x_pos)
    ax.set_xticklabels(['Control', 'Inhibition'])
    ax.set_ylabel('Pattern Separation Index')
    ax.set_title(f'Burst Input (Poisson, mean 50 Hz)\np = {burst_data["p_value"]:.4f}{burst_data["significance"]}')
    ax.grid(axis='y', alpha=0.3)
    
    # Plot 2: PSI comparison for irregular
    ax = axes[0, 1]
    irreg_data = results_data['summary']['irregular']
    
    means = [irreg_data['control_mean'], irreg_data['inhibition_mean']]
    stds = [irreg_data['control_std'], irreg_data['inhibition_std']]
    
    ax.bar(x_pos, means, yerr=stds, capsize=5, alpha=0.7,
           color=['gray', 'blue'])
    ax.set_xticks(x_pos)
    ax.set_xticklabels(['Control', 'Inhibition'])
    ax.set_ylabel('Pattern Separation Index')
    ax.set_title(f'Irregular Input (Poisson, mean 10 Hz)\np = {irreg_data["p_value"]:.4f}{irreg_data["significance"]}')
    ax.grid(axis='y', alpha=0.3)
    
    # Plot 3: Response suppression
    ax = axes[1, 0]
    suppression_data = results_data['suppression']
    
    x_pos = [0, 1]
    achieved = [suppression_data['burst']['achieved_percent'],
                suppression_data['irregular']['achieved_percent']]
    targets = [suppression_data['burst']['target_percent'],
               suppression_data['irregular']['target_percent']]
    
    ax.bar(x_pos, achieved, alpha=0.7, color=['red', 'blue'])
    ax.axhline(targets[0], x_pos[0]-0.4, x_pos[0]+0.4, 
               color='red', linestyle='--', linewidth=2, label='Target')
    ax.axhline(targets[1], x_pos[1]-0.4, x_pos[1]+0.4,
               color='blue', linestyle='--', linewidth=2)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(['Burst\n(50 Hz)', 'Irregular\n(10 Hz)'])
    ax.set_ylabel('Response Suppression (%)')
    ax.set_title('Response Suppression Validation')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # Plot 4: Effect size comparison
    ax = axes[1, 1]
    
    input_types = ['Burst', 'Irregular']
    effect_sizes = [burst_data['cohens_d'], irreg_data['cohens_d']]
    colors_es = ['green' if burst_data['p_value'] < 0.05 else 'gray',
                 'blue' if irreg_data['p_value'] < 0.05 else 'gray']
    
    ax.barh(input_types, effect_sizes, color=colors_es, alpha=0.7)
    ax.axvline(0, color='black', linestyle='-', linewidth=1)
    ax.axvline(0.2, color='gray', linestyle='--', alpha=0.5)
    ax.axvline(0.5, color='gray', linestyle='--', alpha=0.5)
    ax.axvline(0.8, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel("Cohen's d")
    ax.set_title('Effect Sizes (Poisson inputs)')
    ax.text(0.2, -0.3, 'small', ha='center', fontsize=8)
    ax.text(0.5, -0.3, 'medium', ha='center', fontsize=8)
    ax.text(0.8, -0.3, 'large', ha='center', fontsize=8)
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"poisson_results_summary_{timestamp}.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {output_file}")
    
    plt.show()
    
    return fig

# ============================================================================
# Main Execution
# ============================================================================

if __name__ == "__main__":
    print("Starting V2.0-C-Poisson experiment...")
    print("This will take a few minutes...\n")
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Run experiment
    results_data, raw_results = run_differential_inhibition_experiment()
    
    # Create visualization
    print("\nCreating visualization...")
    create_comparison_plot(results_data)
    
    print("\n" + "=" * 80)
    print("EXPERIMENT COMPLETE!")
    print("=" * 80)
    print("\nKey Findings:")
    print(f"  Burst (Poisson 50 Hz): PSI change = {results_data['summary']['burst']['psi_change']:+.3f} "
          f"({results_data['summary']['burst']['psi_change_percent']:+.1f}%), "
          f"p = {results_data['summary']['burst']['p_value']:.4f}, "
          f"d = {results_data['summary']['burst']['cohens_d']:.3f}")
    print(f"  Irregular (Poisson 10 Hz): PSI change = {results_data['summary']['irregular']['psi_change']:+.3f} "
          f"({results_data['summary']['irregular']['psi_change_percent']:+.1f}%), "
          f"p = {results_data['summary']['irregular']['p_value']:.4f}, "
          f"d = {results_data['summary']['irregular']['cohens_d']:.3f}")
