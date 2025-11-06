#!/usr/bin/env python3
"""
Differential Inhibition Model - Phase 2 Extension
==================================================

Implements pattern-selective lateral inhibition where burst and irregular
inputs receive DIFFERENT inhibition strengths.

Key Hypothesis:
- Burst inputs: 40% inhibition (stronger suppression)
- Irregular inputs: 20% inhibition (weaker suppression)
- This differential should enhance pattern separation

Version: 2.0
Date: 2025-11-04
Author: Based on Phase 2 v1.3 results
"""

import numpy as np
import json
from pathlib import Path
from datetime import datetime
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# Core Simulation Components (from v1.3)
# ============================================================================

class TMSynapse:
    """Tsodyks-Markram dynamic synapse model"""
    
    def __init__(self, tau_rec, tau_facil, U):
        self.tau_rec = tau_rec      # Recovery time constant (ms)
        self.tau_facil = tau_facil  # Facilitation time constant (ms)
        self.U = U                   # Utilization parameter
        self.R = 1.0                 # Available resources
        self.u = U                   # Release probability
        
    def update(self, dt, spike=False):
        """Update synapse state"""
        # Recovery of available resources
        self.R += dt * (1.0 - self.R) / self.tau_rec
        
        # Decay of release probability
        self.u += dt * (self.U - self.u) / self.tau_facil
        
        if spike:
            # Release resources
            release = self.u * self.R
            self.R -= self.u * self.R
            # Facilitation
            self.u += self.U * (1.0 - self.u)
            return release
        
        return 0.0


class ProportionalInhibition:
    """
    Simple proportional inhibition model (v1.3)
    
    Can be configured for different strengths:
    - Burst: 40% (0.4)
    - Irregular: 20% (0.2)
    - Uniform: 30% (0.3) - baseline
    """
    
    def __init__(self, strength=0.3):
        self.strength = strength
        
    def apply(self, excitation):
        """Apply proportional inhibition"""
        inhibition = self.strength * excitation
        return max(0, excitation - inhibition)


# ============================================================================
# Spatial Pattern Generation (Phase 1)
# ============================================================================

def generate_place_field(peak_location, field_width=0.2, n_positions=100):
    """
    Generate place field tuning curve
    
    Parameters:
    -----------
    peak_location : float
        Peak location (0-1 normalized position)
    field_width : float
        Width of place field (standard deviation)
    n_positions : int
        Number of spatial positions
    
    Returns:
    --------
    tuning_curve : np.array
        Firing rates across positions
    """
    positions = np.linspace(0, 1, n_positions)
    tuning_curve = np.exp(-0.5 * ((positions - peak_location) / field_width) ** 2)
    return tuning_curve


def binarize_pattern(pattern, sparsity=0.2, return_weights=False):
    """
    Convert continuous tuning curve to sparse binary pattern
    
    This addresses the ceiling effect problem by creating realistic
    sparse coding with controlled sparsity.
    
    Parameters:
    -----------
    pattern : np.array
        Continuous pattern (e.g., tuning curve values)
    sparsity : float
        Target fraction of active elements (default: 0.2 = 20%)
    return_weights : bool
        If True, return weighted pattern instead of binary
    
    Returns:
    --------
    binary_pattern : np.array
        Binary (or weighted) sparse pattern
    
    Example:
    --------
    # Tuning curve with 1000 positions
    tuning = [0.1, 0.5, 0.9, 0.8, 0.3, ...]  # continuous
    
    # Convert to sparse binary (20% active)
    binary = binarize_pattern(tuning, sparsity=0.2)
    # Result: [0, 0, 1, 1, 0, ...]  # only top 20% positions are 1
    """
    pattern = np.array(pattern)
    
    # Check if already binary
    if np.all((pattern == 0) | (pattern == 1)):
        return pattern
    
    # Normalize to [0, 1]
    if pattern.max() > 0:
        normalized = pattern / pattern.max()
    else:
        return np.zeros_like(pattern)
    
    # Determine threshold for top sparsity%
    n_active = max(1, int(len(pattern) * sparsity))
    sorted_values = np.sort(normalized)
    threshold = sorted_values[-n_active] if n_active < len(sorted_values) else 0
    
    if return_weights:
        # Return weighted pattern (keeps relative strengths)
        binary_pattern = np.where(normalized >= threshold, normalized, 0)
    else:
        # Return binary pattern
        binary_pattern = (normalized >= threshold).astype(float)
    
    return binary_pattern


def create_spatial_patterns(n_cells=100, overlap=0.5):
    """
    Create two spatial patterns with specified overlap
    
    Parameters:
    -----------
    n_cells : int
        Number of cells (spatial positions)
    overlap : float
        Fraction of overlapping active cells (0-1)
    
    Returns:
    --------
    pattern1, pattern2 : np.array
        Binary activity patterns
    """
    n_active = int(0.2 * n_cells)  # 20% active cells (sparse coding)
    n_overlap = int(overlap * n_active)
    n_unique = n_active - n_overlap
    
    # Pattern 1
    active_cells_1 = np.zeros(n_cells, dtype=int)
    shared_indices = np.random.choice(n_cells, n_overlap, replace=False)
    unique_indices_1 = np.random.choice(
        [i for i in range(n_cells) if i not in shared_indices],
        n_unique, replace=False
    )
    active_cells_1[shared_indices] = 1
    active_cells_1[unique_indices_1] = 1
    
    # Pattern 2
    active_cells_2 = np.zeros(n_cells, dtype=int)
    unique_indices_2 = np.random.choice(
        [i for i in range(n_cells) if i not in shared_indices and i not in unique_indices_1],
        n_unique, replace=False
    )
    active_cells_2[shared_indices] = 1
    active_cells_2[unique_indices_2] = 1
    
    return active_cells_1, active_cells_2


# ============================================================================
# Input Pattern Generation
# ============================================================================

def generate_burst_pattern(n_spikes=5, frequency=50.0, duration=5000.0, jitter_cv=0.15):
    """
    Generate burst spike pattern
    
    Parameters:
    -----------
    n_spikes : int
        Number of spikes in burst
    frequency : float
        Intra-burst frequency (Hz)
    duration : float
        Total simulation duration (ms)
    jitter_cv : float
        Coefficient of variation for temporal jitter
    
    Returns:
    --------
    spike_times : np.array
        Spike times (ms)
    """
    isi = 1000.0 / frequency  # Inter-spike interval (ms)
    base_times = np.arange(n_spikes) * isi + 100.0  # Start at 100ms
    
    # Add temporal jitter
    jitter = np.random.normal(0, isi * jitter_cv, n_spikes)
    spike_times = base_times + jitter
    spike_times = np.clip(spike_times, 0, duration - 1)
    
    return np.sort(spike_times)


def generate_irregular_pattern(mean_rate=10.0, duration=5000.0, jitter_cv=0.15):
    """
    Generate irregular spike pattern (Poisson-like)
    
    Parameters:
    -----------
    mean_rate : float
        Mean firing rate (Hz)
    duration : float
        Total simulation duration (ms)
    jitter_cv : float
        Coefficient of variation
    
    Returns:
    --------
    spike_times : np.array
        Spike times (ms)
    """
    mean_isi = 1000.0 / mean_rate  # ms
    n_spikes = int(duration / mean_isi)
    
    # Generate ISIs with jitter
    isis = np.random.exponential(mean_isi, n_spikes)
    spike_times = np.cumsum(isis) + 100.0  # Start at 100ms
    
    # Keep only spikes within duration
    spike_times = spike_times[spike_times < duration]
    
    return spike_times


# ============================================================================
# NEURON Simulation
# ============================================================================

def simulate_tm_response(spike_times, tm_params, duration=5000.0, dt=0.1):
    """
    Simulate TM synapse response to spike train
    
    Parameters:
    -----------
    spike_times : np.array
        Input spike times (ms)
    tm_params : dict
        TM parameters (tau_rec, tau_facil, U)
    duration : float
        Simulation duration (ms)
    dt : float
        Time step (ms)
    
    Returns:
    --------
    responses : np.array
        Synaptic responses at each spike
    """
    synapse = TMSynapse(
        tau_rec=tm_params['tau_rec'],
        tau_facil=tm_params['tau_facil'],
        U=tm_params['U']
    )
    
    responses = []
    current_time = 0.0
    spike_idx = 0
    
    n_steps = int(duration / dt)
    
    for step in range(n_steps):
        current_time = step * dt
        
        # Check if spike occurs
        spike = False
        if spike_idx < len(spike_times) and current_time >= spike_times[spike_idx]:
            spike = True
            response = synapse.update(dt, spike=True)
            responses.append(response)
            spike_idx += 1
        else:
            synapse.update(dt, spike=False)
    
    return np.array(responses)


def simulate_pattern_response(pattern, spike_times, tm_params, weights,
                              inhibition=None, response_cv=0.15):
    """
    Simulate response to spatial pattern with given spike times
    
    Parameters:
    -----------
    pattern : np.array
        Binary spatial pattern (n_cells,) - represents which spatial positions are active
    spike_times : np.array
        Input spike times (ms)
    tm_params : dict
        TM synapse parameters
    weights : dict
        Pathway weights (SuM, MC, Sep)
    inhibition : ProportionalInhibition or None
        Inhibition model (if None, no inhibition)
    response_cv : float
        Response amplitude variability
    
    Returns:
    --------
    net_response : float
        Total response amplitude
    individual_responses : np.array
        Response per cell
    """
    # Simulate TM dynamics for each spike
    tm_responses = simulate_tm_response(spike_times, tm_params)
    
    # Add response variability (biological noise)
    response_noise = np.random.normal(1.0, response_cv)
    
    # CORRECTED: Pattern represents which spatial positions are active
    # Each spike activates all active positions in the pattern
    # Total response = sum of TM responses × number of active positions × weight
    pattern_strength = np.sum(pattern)  # Number of active positions
    
    if pattern_strength == 0:
        # No active positions
        return 0.0, np.array([])
    
    # Total excitation from all spikes acting on all active positions
    total_excitation = np.sum(tm_responses) * pattern_strength * weights['SuM'] * response_noise
    
    # Apply inhibition if present
    if inhibition is not None:
        net_response = inhibition.apply(total_excitation)
    else:
        net_response = total_excitation
    
    return net_response, tm_responses


# ============================================================================
# Bayesian Decoding
# ============================================================================

class BayesianDecoder:
    """
    Bayesian decoder for pattern discrimination
    
    Uses Gaussian likelihood model with MAP decoding
    """
    
    def __init__(self):
        self.pattern1_responses = []
        self.pattern2_responses = []
        
    def train(self, pattern1_responses, pattern2_responses):
        """Train decoder with response distributions"""
        self.pattern1_responses = np.array(pattern1_responses)
        self.pattern2_responses = np.array(pattern2_responses)
        
        # Compute distribution parameters
        self.mu1 = np.mean(self.pattern1_responses)
        self.mu2 = np.mean(self.pattern2_responses)
        self.sigma1 = np.std(self.pattern1_responses)
        self.sigma2 = np.std(self.pattern2_responses)
        
        # Avoid division by zero
        if self.sigma1 < 1e-6:
            self.sigma1 = 1e-6
        if self.sigma2 < 1e-6:
            self.sigma2 = 1e-6
    
    def decode(self, response):
        """Decode which pattern produced the response (MAP)"""
        # Compute log likelihoods (assuming equal priors)
        ll1 = -0.5 * ((response - self.mu1) / self.sigma1) ** 2
        ll2 = -0.5 * ((response - self.mu2) / self.sigma2) ** 2
        
        # MAP decision
        return 1 if ll1 > ll2 else 2
    
    def compute_accuracy(self, test_pattern1, test_pattern2):
        """Compute decoding accuracy"""
        correct = 0
        total = 0
        
        for response in test_pattern1:
            if self.decode(response) == 1:
                correct += 1
            total += 1
        
        for response in test_pattern2:
            if self.decode(response) == 2:
                correct += 1
            total += 1
        
        return correct / total if total > 0 else 0.0


# ============================================================================
# Pattern Separation Metrics
# ============================================================================

def compute_pattern_separation_index(responses1, responses2):
    """
    Compute Pattern Separation Index (PSI)
    
    PSI = |μ1 - μ2| / σ_pooled
    
    Higher values indicate better separation
    """
    mu1 = np.mean(responses1)
    mu2 = np.mean(responses2)
    sigma1 = np.std(responses1)
    sigma2 = np.std(responses2)
    
    # Pooled standard deviation
    n1 = len(responses1)
    n2 = len(responses2)
    sigma_pooled = np.sqrt(((n1-1)*sigma1**2 + (n2-1)*sigma2**2) / (n1+n2-2))
    
    if sigma_pooled < 1e-6:
        return 0.0
    
    psi = np.abs(mu1 - mu2) / sigma_pooled
    return psi


def compute_dprime(responses1, responses2):
    """Compute d-prime (sensitivity index)"""
    mu1 = np.mean(responses1)
    mu2 = np.mean(responses2)
    sigma1 = np.std(responses1)
    sigma2 = np.std(responses2)
    
    sigma_pooled = np.sqrt((sigma1**2 + sigma2**2) / 2)
    
    if sigma_pooled < 1e-6:
        return 0.0
    
    return (mu1 - mu2) / sigma_pooled


def compute_roc_auc(responses1, responses2):
    """Compute ROC AUC"""
    # Create labels
    labels = np.concatenate([
        np.ones(len(responses1)),
        np.zeros(len(responses2))
    ])
    
    # Concatenate responses
    all_responses = np.concatenate([responses1, responses2])
    
    # Compute AUC
    try:
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(labels, all_responses)
    except:
        # Fallback: simple threshold sweep
        n_thresh = 100
        thresholds = np.linspace(
            min(all_responses.min(), 0),
            all_responses.max(),
            n_thresh
        )
        
        tpr_list = []
        fpr_list = []
        
        for thresh in thresholds:
            tp = np.sum(responses1 > thresh)
            fp = np.sum(responses2 > thresh)
            fn = np.sum(responses1 <= thresh)
            tn = np.sum(responses2 <= thresh)
            
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            
            tpr_list.append(tpr)
            fpr_list.append(fpr)
        
        # Compute AUC using trapezoidal rule
        auc = np.trapz(sorted(tpr_list), sorted(fpr_list))
    
    return auc


# ============================================================================
# Main Analysis Function
# ============================================================================

def run_differential_inhibition_analysis(
    spatial_patterns_file,
    tm_params_file,
    output_dir,
    n_trials=30,
    inhibition_burst=0.4,    # 40% for burst
    inhibition_irregular=0.2, # 20% for irregular
    response_cv=0.15
):
    """
    Run differential inhibition analysis
    
    Key difference from v1.3:
    - Burst inputs: 40% inhibition
    - Irregular inputs: 20% inhibition
    - This should enhance pattern separation
    
    Parameters:
    -----------
    spatial_patterns_file : str
        Path to spatial patterns JSON
    tm_params_file : str
        Path to TM parameters JSON
    output_dir : str
        Output directory
    n_trials : int
        Number of trials per condition
    inhibition_burst : float
        Inhibition strength for burst (0.4 = 40%)
    inhibition_irregular : float
        Inhibition strength for irregular (0.2 = 20%)
    response_cv : float
        Response amplitude variability
    
    Returns:
    --------
    results : dict
        Complete analysis results
    """
    
    print("="*70)
    print("DIFFERENTIAL INHIBITION MODEL - Phase 2 Extension")
    print("="*70)
    print(f"Burst inhibition: {inhibition_burst*100:.0f}%")
    print(f"Irregular inhibition: {inhibition_irregular*100:.0f}%")
    print(f"Expected: Enhanced pattern separation vs uniform inhibition")
    print("="*70)
    
    # Load data
    print("\n[1/5] Loading data...")
    with open(spatial_patterns_file, 'r') as f:
        spatial_data = json.load(f)
    
    with open(tm_params_file, 'r') as f:
        tm_data = json.load(f)
    
    # Extract TM parameters
    # Support both 'optimized_params' and 'tm_parameters' keys
    if 'optimized_params' in tm_data:
        tm_params = {
            'tau_rec': tm_data['optimized_params']['SuM']['tau_rec'],
            'tau_facil': tm_data['optimized_params']['SuM']['tau_facil'],
            'U': tm_data['optimized_params']['SuM']['U']
        }
    elif 'tm_parameters' in tm_data:
        tm_params = {
            'tau_rec': tm_data['tm_parameters']['SuM']['tau_rec'],
            'tau_facil': tm_data['tm_parameters']['SuM']['tau_facil'],
            'U': tm_data['tm_parameters']['SuM']['U']
        }
    else:
        raise KeyError(f"Could not find TM parameters in file. Available keys: {list(tm_data.keys())}")
    
    weights = {'SuM': 1.0, 'MC': 1.0, 'Sep': 1.0}
    
    # Create inhibition models
    inhibition_burst_model = ProportionalInhibition(strength=inhibition_burst)
    inhibition_irregular_model = ProportionalInhibition(strength=inhibition_irregular)
    
    print(f"TM parameters: tau_rec={tm_params['tau_rec']:.1f}ms, U={tm_params['U']:.3f}")
    print(f"N trials per condition: {n_trials}")
    print(f"N pattern pairs: {len(spatial_data['pattern_pairs'])}")
    
    # Results storage
    results = {
        'parameters': {
            'n_trials': n_trials,
            'inhibition_burst': inhibition_burst,
            'inhibition_irregular': inhibition_irregular,
            'response_cv': response_cv,
            'n_pattern_pairs': len(spatial_data['pattern_pairs']),
            'tm_params': tm_params,
            'model_version': '2.0_differential_weighted',
            'pattern_binarization': True,
            'pattern_weighting': True,
            'sparsity': 0.2
        },
        'pattern_pairs': []
    }
    
    # Main analysis loop
    print("\n[2/5] Running simulations...")
    
    for pair_idx, pair_data in enumerate(spatial_data['pattern_pairs']):
        print(f"\nPattern pair {pair_idx+1}/{len(spatial_data['pattern_pairs'])}: "
              f"overlap={pair_data['overlap']:.2f}")
        
        # Support both 'pattern1'/'pattern2' and 'field1'/'field2' keys
        if 'pattern1' in pair_data:
            pattern1 = np.array(pair_data['pattern1'])
            pattern2 = np.array(pair_data['pattern2'])
        elif 'field1' in pair_data:
            # field1/field2 are dicts with 'tuning_curve' key
            if isinstance(pair_data['field1'], dict):
                pattern1 = np.array(pair_data['field1']['tuning_curve'])
                pattern2 = np.array(pair_data['field2']['tuning_curve'])
            else:
                pattern1 = np.array(pair_data['field1'])
                pattern2 = np.array(pair_data['field2'])
        else:
            raise KeyError(f"Could not find pattern data. Keys: {list(pair_data.keys())}")
        
        # CRITICAL: Binarize patterns to avoid ceiling effects
        # Convert continuous tuning curves to sparse WEIGHTED patterns (20% active)
        # Using return_weights=True to preserve relative strengths
        pattern1 = binarize_pattern(pattern1, sparsity=0.2, return_weights=True)
        pattern2 = binarize_pattern(pattern2, sparsity=0.2, return_weights=True)
        
        # Verify sparsity
        sparsity1 = np.mean(pattern1 > 0)
        sparsity2 = np.mean(pattern2 > 0)
        actual_overlap = np.sum((pattern1 > 0) & (pattern2 > 0)) / np.sum((pattern1 > 0) | (pattern2 > 0))
        
        if pair_idx == 0:
            print(f"    Pattern sparsity: {sparsity1:.1%} / {sparsity2:.1%}, actual overlap: {actual_overlap:.2f}")
        
        pair_results = {
            'pair_id': pair_idx,
            'overlap': pair_data['overlap'],
            'correlation': pair_data['correlation'],
            'input_types': {}
        }
        
        # Analyze both input types
        for input_type in ['burst', 'irregular']:
            print(f"  {input_type}...", end='', flush=True)
            
            # Select appropriate inhibition model
            if input_type == 'burst':
                inhibition_model = inhibition_burst_model
            else:
                inhibition_model = inhibition_irregular_model
            
            input_results = {
                'control': {'pattern1': [], 'pattern2': []},
                'inhibition': {'pattern1': [], 'pattern2': []}
            }
            
            # Run trials
            for trial in range(n_trials):
                # Generate spike times
                if input_type == 'burst':
                    spike_times = generate_burst_pattern()
                else:
                    spike_times = generate_irregular_pattern()
                
                # Control condition (no inhibition)
                resp1_ctrl, _ = simulate_pattern_response(
                    pattern1, spike_times, tm_params, weights,
                    inhibition=None, response_cv=response_cv
                )
                resp2_ctrl, _ = simulate_pattern_response(
                    pattern2, spike_times, tm_params, weights,
                    inhibition=None, response_cv=response_cv
                )
                
                input_results['control']['pattern1'].append(resp1_ctrl)
                input_results['control']['pattern2'].append(resp2_ctrl)
                
                # Inhibition condition (differential)
                resp1_inh, _ = simulate_pattern_response(
                    pattern1, spike_times, tm_params, weights,
                    inhibition=inhibition_model, response_cv=response_cv
                )
                resp2_inh, _ = simulate_pattern_response(
                    pattern2, spike_times, tm_params, weights,
                    inhibition=inhibition_model, response_cv=response_cv
                )
                
                input_results['inhibition']['pattern1'].append(resp1_inh)
                input_results['inhibition']['pattern2'].append(resp2_inh)
            
            # Compute metrics
            for condition in ['control', 'inhibition']:
                resp1 = np.array(input_results[condition]['pattern1'])
                resp2 = np.array(input_results[condition]['pattern2'])
                
                # Bayesian decoding
                decoder = BayesianDecoder()
                n_train = n_trials // 2
                decoder.train(resp1[:n_train], resp2[:n_train])
                accuracy = decoder.compute_accuracy(resp1[n_train:], resp2[n_train:])
                
                # Pattern separation metrics
                psi = compute_pattern_separation_index(resp1, resp2)
                dprime = compute_dprime(resp1, resp2)
                roc_auc = compute_roc_auc(resp1, resp2)
                
                input_results[condition]['metrics'] = {
                    'decoding_accuracy': accuracy,
                    'pattern_separation_index': psi,
                    'd_prime': dprime,
                    'roc_auc': roc_auc,
                    'mean_response_pattern1': float(np.mean(resp1)),
                    'mean_response_pattern2': float(np.mean(resp2)),
                    'std_response_pattern1': float(np.std(resp1)),
                    'std_response_pattern2': float(np.std(resp2))
                }
            
            # Compute response changes
            ctrl_resp1 = np.mean(input_results['control']['pattern1'])
            inh_resp1 = np.mean(input_results['inhibition']['pattern1'])
            ctrl_resp2 = np.mean(input_results['control']['pattern2'])
            inh_resp2 = np.mean(input_results['inhibition']['pattern2'])
            
            change1 = (inh_resp1 - ctrl_resp1) / ctrl_resp1 * 100 if ctrl_resp1 > 0 else 0
            change2 = (inh_resp2 - ctrl_resp2) / ctrl_resp2 * 100 if ctrl_resp2 > 0 else 0
            
            input_results['response_changes'] = {
                'pattern1_percent': float(change1),
                'pattern2_percent': float(change2)
            }
            
            pair_results['input_types'][input_type] = input_results
            print(" done")
        
        results['pattern_pairs'].append(pair_results)
    
    # Compute summary statistics
    print("\n[3/5] Computing summary statistics...")
    
    summary = {'burst': {}, 'irregular': {}}
    
    for input_type in ['burst', 'irregular']:
        # Collect metrics across pattern pairs
        acc_ctrl = []
        acc_inh = []
        psi_ctrl = []
        psi_inh = []
        dprime_ctrl = []
        dprime_inh = []
        roc_ctrl = []
        roc_inh = []
        resp_change1 = []
        resp_change2 = []
        
        for pair in results['pattern_pairs']:
            data = pair['input_types'][input_type]
            
            acc_ctrl.append(data['control']['metrics']['decoding_accuracy'])
            acc_inh.append(data['inhibition']['metrics']['decoding_accuracy'])
            
            psi_ctrl.append(data['control']['metrics']['pattern_separation_index'])
            psi_inh.append(data['inhibition']['metrics']['pattern_separation_index'])
            
            dprime_ctrl.append(data['control']['metrics']['d_prime'])
            dprime_inh.append(data['inhibition']['metrics']['d_prime'])
            
            roc_ctrl.append(data['control']['metrics']['roc_auc'])
            roc_inh.append(data['inhibition']['metrics']['roc_auc'])
            
            resp_change1.append(data['response_changes']['pattern1_percent'])
            resp_change2.append(data['response_changes']['pattern2_percent'])
        
        summary[input_type] = {
            'response_changes': {
                'pattern1_mean': float(np.mean(resp_change1)),
                'pattern1_std': float(np.std(resp_change1)),
                'pattern2_mean': float(np.mean(resp_change2)),
                'pattern2_std': float(np.std(resp_change2))
            },
            'decoding_accuracy': {
                'control_mean': float(np.mean(acc_ctrl)),
                'control_std': float(np.std(acc_ctrl)),
                'inhibition_mean': float(np.mean(acc_inh)),
                'inhibition_std': float(np.std(acc_inh)),
                'improvement': float(np.mean(acc_inh) - np.mean(acc_ctrl)),
                'improvement_percent': float((np.mean(acc_inh) - np.mean(acc_ctrl)) / np.mean(acc_ctrl) * 100)
            },
            'pattern_separation_index': {
                'control_mean': float(np.mean(psi_ctrl)),
                'control_std': float(np.std(psi_ctrl)),
                'inhibition_mean': float(np.mean(psi_inh)),
                'inhibition_std': float(np.std(psi_inh)),
                'improvement': float(np.mean(psi_inh) - np.mean(psi_ctrl))
            },
            'd_prime': {
                'control_mean': float(np.mean(dprime_ctrl)),
                'control_std': float(np.std(dprime_ctrl)),
                'inhibition_mean': float(np.mean(dprime_inh)),
                'inhibition_std': float(np.std(dprime_inh)),
                'improvement': float(np.mean(dprime_inh) - np.mean(dprime_ctrl))
            },
            'roc_auc': {
                'control_mean': float(np.mean(roc_ctrl)),
                'control_std': float(np.std(roc_ctrl)),
                'inhibition_mean': float(np.mean(roc_inh)),
                'inhibition_std': float(np.std(roc_inh)),
                'improvement': float(np.mean(roc_inh) - np.mean(roc_ctrl))
            }
        }
    
    results['summary'] = summary
    
    # Statistical testing
    print("\n[4/5] Statistical testing...")
    
    stats_results = {}
    
    for input_type in ['burst', 'irregular']:
        acc_ctrl = []
        acc_inh = []
        psi_ctrl = []
        psi_inh = []
        
        for pair in results['pattern_pairs']:
            data = pair['input_types'][input_type]
            acc_ctrl.append(data['control']['metrics']['decoding_accuracy'])
            acc_inh.append(data['inhibition']['metrics']['decoding_accuracy'])
            psi_ctrl.append(data['control']['metrics']['pattern_separation_index'])
            psi_inh.append(data['inhibition']['metrics']['pattern_separation_index'])
        
        # Paired t-tests
        t_acc, p_acc = stats.ttest_rel(acc_inh, acc_ctrl)
        t_psi, p_psi = stats.ttest_rel(psi_inh, psi_ctrl)
        
        # Effect sizes (Cohen's d)
        d_acc = (np.mean(acc_inh) - np.mean(acc_ctrl)) / np.std(np.array(acc_inh) - np.array(acc_ctrl))
        d_psi = (np.mean(psi_inh) - np.mean(psi_ctrl)) / np.std(np.array(psi_inh) - np.array(psi_ctrl))
        
        stats_results[input_type] = {
            'accuracy': {
                't_statistic': float(t_acc),
                'p_value': float(p_acc),
                'cohens_d': float(d_acc),
                'significant': bool(p_acc < 0.05)
            },
            'psi': {
                't_statistic': float(t_psi),
                'p_value': float(p_psi),
                'cohens_d': float(d_psi),
                'significant': bool(p_psi < 0.05)
            }
        }
    
    results['statistical_tests'] = stats_results
    
    # Save results
    print("\n[5/5] Saving results...")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_path / f"differential_inhibition_results_{timestamp}.json"
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {output_file}")
    
    # Print summary
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    
    for input_type in ['burst', 'irregular']:
        print(f"\n{input_type.upper()} Input (Inhibition: {inhibition_burst*100 if input_type=='burst' else inhibition_irregular*100:.0f}%):")
        print("-" * 70)
        
        s = summary[input_type]
        
        print(f"\nResponse Changes:")
        print(f"  Pattern 1: {s['response_changes']['pattern1_mean']:+.1f}% ± {s['response_changes']['pattern1_std']:.1f}%")
        print(f"  Pattern 2: {s['response_changes']['pattern2_mean']:+.1f}% ± {s['response_changes']['pattern2_std']:.1f}%")
        
        print(f"\nDecoding Accuracy:")
        print(f"  Control:    {s['decoding_accuracy']['control_mean']:.3f} ± {s['decoding_accuracy']['control_std']:.3f}")
        print(f"  Inhibition: {s['decoding_accuracy']['inhibition_mean']:.3f} ± {s['decoding_accuracy']['inhibition_std']:.3f}")
        print(f"  Improvement: {s['decoding_accuracy']['improvement']:+.3f} ({s['decoding_accuracy']['improvement_percent']:+.1f}%)")
        
        st = stats_results[input_type]['accuracy']
        print(f"  Statistical test: t={st['t_statistic']:.3f}, p={st['p_value']:.4f}, d={st['cohens_d']:.3f}")
        print(f"  Significant: {'YES' if st['significant'] else 'NO'}")
        
        print(f"\nPattern Separation Index:")
        print(f"  Control:    {s['pattern_separation_index']['control_mean']:.3f} ± {s['pattern_separation_index']['control_std']:.3f}")
        print(f"  Inhibition: {s['pattern_separation_index']['inhibition_mean']:.3f} ± {s['pattern_separation_index']['inhibition_std']:.3f}")
        print(f"  Improvement: {s['pattern_separation_index']['improvement']:+.3f}")
        
        st = stats_results[input_type]['psi']
        print(f"  Statistical test: t={st['t_statistic']:.3f}, p={st['p_value']:.4f}, d={st['cohens_d']:.3f}")
        print(f"  Significant: {'YES' if st['significant'] else 'NO'}")
    
    print("\n" + "="*70)
    
    return results


# ============================================================================
# Command Line Interface
# ============================================================================

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 4:
        print("Usage: python3 differential_inhibition_model.py <spatial_patterns.json> <tm_params.json> <output_dir>")
        print("\nExample:")
        print("  python3 differential_inhibition_model.py \\")
        print("    spatial_patterns/spatial_patterns_dataset.json \\")
        print("    stage1a_results_20251031_131041.json \\")
        print("    differential_results")
        sys.exit(1)
    
    spatial_patterns_file = sys.argv[1]
    tm_params_file = sys.argv[2]
    output_dir = sys.argv[3]
    
    # Run analysis with default parameters
    results = run_differential_inhibition_analysis(
        spatial_patterns_file=spatial_patterns_file,
        tm_params_file=tm_params_file,
        output_dir=output_dir,
        n_trials=30,
        inhibition_burst=0.4,      # 40% for burst
        inhibition_irregular=0.2,   # 20% for irregular
        response_cv=0.15
    )
    
    print("\n✅ Analysis complete!")
    print(f"\nKey finding:")
    print(f"  Burst accuracy improvement: {results['summary']['burst']['decoding_accuracy']['improvement_percent']:+.1f}%")
    print(f"  Irregular accuracy improvement: {results['summary']['irregular']['decoding_accuracy']['improvement_percent']:+.1f}%")
    print(f"\nThis differential inhibition {'enhances' if results['summary']['burst']['decoding_accuracy']['improvement'] > 0 else 'does not enhance'} pattern separation!")
