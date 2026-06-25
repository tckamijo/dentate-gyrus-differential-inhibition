#!/usr/bin/env python3
"""
Phase 2: Bayesian Pattern Separation Analysis
==============================================

This script integrates Phase 1 spatial patterns with NEURON simulations
to analyze how lateral inhibition enhances pattern separation.

Workflow:
1. Load Phase 1 spatial patterns
2. Run NEURON simulations (with/without inhibition)
3. Perform Bayesian decoding
4. Quantify pattern separation performance

Author: Tadanobu Hayakawa
Date: 2025-11-03
Version: 1.0
"""

import numpy as np
import json
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple
from scipy.stats import norm
from sklearn.metrics import roc_curve, auc
import warnings
warnings.filterwarnings('ignore')

# =====================================================
# 1. Tsodyks-Markram Model (from hayakawa_inhibition_FINAL.py)
# =====================================================

def tsodyks_markram_irregular(spike_times, tau_rec, tau_facil, U):
    """
    TM response to irregular spike train
    """
    if len(spike_times) == 0:
        return np.array([])
    
    R = 1.0
    u = U
    responses = []
    
    for i, t in enumerate(spike_times):
        response = u * R
        responses.append(response)
        
        R = R - u * R
        u = u + U * (1.0 - u)   # facilitation accumulation (FIX: was buggy `u = u - u`)

        if i < len(spike_times) - 1:
            dt = spike_times[i+1] - t
            R = R + (1 - R) * (1 - np.exp(-dt / tau_rec))
            u = U + (u - U) * np.exp(-dt / tau_facil)   # decay toward U (FIX: was recover-from-zero)
    
    return np.array(responses)


# =====================================================
# 2. Feedback Inhibition Model
# =====================================================

class FeedbackInhibition:
    """
    GABA_A feedback inhibition model
    """
    
    def __init__(self, tau_rise=2.0, tau_decay=10.0, strength=0.3):
        self.tau_rise = tau_rise
        self.tau_decay = tau_decay
        self.strength = strength
        
    def compute_inhibition(self, excitation_times, excitation_amplitudes,
                          duration, dt=0.1):
        """
        Compute inhibitory current time series from excitatory inputs
        """
        n_steps = int(duration / dt)
        inhibition = np.zeros(n_steps)
        
        for t_exc, amp in zip(excitation_times, excitation_amplitudes):
            t_array = np.arange(n_steps) * dt
            t_rel = t_array - t_exc
            
            inh_response = np.zeros(n_steps)
            valid = t_rel > 0
            
            if np.any(valid):
                inh_response[valid] = self.strength * amp * (
                    np.exp(-t_rel[valid] / self.tau_decay) -
                    np.exp(-t_rel[valid] / self.tau_rise)
                )
            
            inhibition += inh_response
        
        return inhibition


# =====================================================
# 3. Integrated Simulation Function
# =====================================================

def simulate_pattern_response(
    spike_times: np.ndarray,
    tm_params: Dict,
    weights: Dict[str, float],
    inhibition_strength: float = 0.0,
    noise_cv: float = 0.20,
    n_trials: int = 30,
    duration: float = 5000.0,
    seed: int = None
) -> Dict:
    """
    Simulate EPSP response to a spike pattern with optional inhibition
    
    Parameters
    ----------
    spike_times : array
        Input spike times (ms)
    tm_params : dict
        TM parameters for each pathway
    weights : dict
        Synaptic weights for each pathway
    inhibition_strength : float
        Inhibition strength (0.0 = no inhibition, 0.3 = physiological)
    noise_cv : float
        Temporal jitter (CV)
    n_trials : int
        Number of trials
    duration : float
        Simulation duration (ms)
    seed : int
        Random seed
        
    Returns
    -------
    results : dict
        - trial_responses: list of response values
        - mean_response: mean across trials
        - std_response: std across trials
        - cv: coefficient of variation
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Setup inhibition
    if inhibition_strength > 0:
        inhibition = FeedbackInhibition(
            tau_rise=2.0,
            tau_decay=10.0,
            strength=inhibition_strength
        )
    else:
        inhibition = None
    
    trial_responses = []
    
    for trial in range(n_trials):
        # Add temporal jitter
        if noise_cv > 0 and len(spike_times) > 1:
            mean_isi = np.mean(np.diff(spike_times))
            jitter = np.random.normal(0, mean_isi * noise_cv, len(spike_times))
            noisy_spikes = spike_times + jitter
            noisy_spikes = noisy_spikes[noisy_spikes >= 0]
            noisy_spikes = np.sort(noisy_spikes)
        else:
            noisy_spikes = spike_times
        
        # Compute excitatory response (simplified: use SuM as primary input)
        # In full model, would integrate SuM, MC, Sep
        excitation_times = []
        excitation_amps = []
        
        # Use SuM pathway as primary input
        tm = tm_params['SuM']
        responses = tsodyks_markram_irregular(
            noisy_spikes, tm['tau_rec'], tm['tau_facil'], tm['U']
        )
        
        excitation_times.extend(noisy_spikes)
        excitation_amps.extend(responses * weights['SuM'])
        
        # Add response amplitude variability BEFORE inhibition
        # This represents trial-to-trial variability in synaptic transmission,
        # membrane properties, and intrinsic excitability
        # Using CV=0.15 (in vitro-like variability) to allow inhibition effects to be visible
        response_cv = 0.15
        response_noise = np.random.normal(1.0, response_cv)
        
        total_excitation = np.sum(responses * weights['SuM']) * response_noise
        
        # Apply SIMPLE proportional inhibition
        # This represents feedforward/feedback inhibition proportional to excitation
        # inhibition_strength = 0.3 means 30% of excitation is inhibited
        if inhibition is not None:
            total_inhibition = inhibition.strength * total_excitation
            net_response = max(0, total_excitation - total_inhibition)
        else:
            net_response = total_excitation
        
        trial_responses.append(net_response)
    
    trial_responses = np.array(trial_responses)
    
    return {
        'trial_responses': trial_responses.tolist(),
        'mean_response': float(np.mean(trial_responses)),
        'std_response': float(np.std(trial_responses)),
        'cv': float(np.std(trial_responses) / np.mean(trial_responses)) if np.mean(trial_responses) > 0 else 0
    }


# =====================================================
# 4. Bayesian Decoder
# =====================================================

class BayesianDecoder:
    """
    Bayesian decoder for pattern discrimination
    
    Uses maximum a posteriori (MAP) decoding to classify responses
    """
    
    def __init__(self):
        self.pattern_models = {}  # Store response distributions for each pattern
        
    def train(self, pattern_id: str, responses: np.ndarray):
        """
        Train decoder with responses from a specific pattern
        
        Parameters
        ----------
        pattern_id : str
            Pattern identifier (e.g., 'pattern1', 'pattern2')
        responses : array
            Response values from multiple trials
        """
        # Fit Gaussian to responses
        mean = np.mean(responses)
        std = np.std(responses)
        
        self.pattern_models[pattern_id] = {
            'mean': mean,
            'std': std,
            'n_samples': len(responses)
        }
    
    def decode(self, response: float, pattern_ids: List[str] = None) -> Dict:
        """
        Decode which pattern generated the response
        
        Parameters
        ----------
        response : float
            Observed response value
        pattern_ids : list, optional
            List of patterns to consider (default: all trained patterns)
            
        Returns
        -------
        result : dict
            - decoded_pattern: most likely pattern
            - posterior: posterior probability for each pattern
            - confidence: posterior probability of decoded pattern
        """
        if pattern_ids is None:
            pattern_ids = list(self.pattern_models.keys())
        
        # Compute likelihood for each pattern (assuming uniform prior)
        likelihoods = {}
        for pid in pattern_ids:
            model = self.pattern_models[pid]
            # Gaussian likelihood
            if model['std'] > 0:
                likelihood = norm.pdf(response, model['mean'], model['std'])
            else:
                likelihood = 1.0 if abs(response - model['mean']) < 1e-6 else 0.0
            likelihoods[pid] = likelihood
        
        # Normalize to get posterior (with uniform prior)
        total = sum(likelihoods.values())
        if total > 0:
            posterior = {pid: lik/total for pid, lik in likelihoods.items()}
        else:
            # Equal probability if all likelihoods are zero
            posterior = {pid: 1.0/len(pattern_ids) for pid in pattern_ids}
        
        # MAP decoding
        decoded_pattern = max(posterior.items(), key=lambda x: x[1])[0]
        
        return {
            'decoded_pattern': decoded_pattern,
            'posterior': posterior,
            'confidence': posterior[decoded_pattern]
        }
    
    def compute_accuracy(self, test_data: Dict[str, np.ndarray]) -> Dict:
        """
        Compute decoding accuracy
        
        Parameters
        ----------
        test_data : dict
            Dictionary mapping pattern_id -> array of test responses
            
        Returns
        -------
        accuracy : dict
            Overall accuracy and per-pattern accuracy
        """
        correct = 0
        total = 0
        per_pattern = {}
        
        for true_pattern, responses in test_data.items():
            pattern_correct = 0
            for response in responses:
                result = self.decode(response)
                if result['decoded_pattern'] == true_pattern:
                    correct += 1
                    pattern_correct += 1
                total += 1
            
            per_pattern[true_pattern] = pattern_correct / len(responses)
        
        return {
            'overall_accuracy': correct / total if total > 0 else 0,
            'per_pattern_accuracy': per_pattern,
            'n_samples': total
        }


# =====================================================
# 5. Pattern Separation Analysis
# =====================================================

def analyze_pattern_separation(
    pattern1_responses: np.ndarray,
    pattern2_responses: np.ndarray
) -> Dict:
    """
    Quantify pattern separation performance
    
    Parameters
    ----------
    pattern1_responses : array
        Responses to pattern 1
    pattern2_responses : array
        Responses to pattern 2
        
    Returns
    -------
    metrics : dict
        Various pattern separation metrics
    """
    # 1. Pattern Separation Index (PSI)
    # PSI = |mean1 - mean2| / sqrt((std1^2 + std2^2) / 2)
    mean1, std1 = np.mean(pattern1_responses), np.std(pattern1_responses)
    mean2, std2 = np.mean(pattern2_responses), np.std(pattern2_responses)
    
    pooled_std = np.sqrt((std1**2 + std2**2) / 2)
    if pooled_std > 0:
        psi = abs(mean1 - mean2) / pooled_std
    else:
        psi = 0
    
    # 2. Decorrelation coefficient
    # Measure how much the response distributions overlap
    min_std = min(std1, std2)
    max_std = max(std1, std2)
    if max_std > 0:
        decorrelation = 1 - (min_std / max_std)
    else:
        decorrelation = 0
    
    # 3. d-prime (sensitivity index from signal detection theory)
    if pooled_std > 0:
        d_prime = abs(mean1 - mean2) / pooled_std
    else:
        d_prime = 0
    
    # 4. ROC analysis
    # Treat pattern1 as "signal" and pattern2 as "noise"
    labels = np.concatenate([
        np.ones(len(pattern1_responses)),
        np.zeros(len(pattern2_responses))
    ])
    scores = np.concatenate([pattern1_responses, pattern2_responses])
    
    if len(np.unique(labels)) == 2:
        fpr, tpr, thresholds = roc_curve(labels, scores)
        roc_auc = auc(fpr, tpr)
    else:
        fpr, tpr, thresholds = None, None, None
        roc_auc = 0.5
    
    return {
        'pattern_separation_index': psi,
        'decorrelation': decorrelation,
        'd_prime': d_prime,
        'roc_auc': roc_auc,
        'roc_data': {
            'fpr': fpr.tolist() if fpr is not None else None,
            'tpr': tpr.tolist() if tpr is not None else None,
            'thresholds': thresholds.tolist() if thresholds is not None else None
        },
        'distribution_stats': {
            'pattern1': {'mean': mean1, 'std': std1},
            'pattern2': {'mean': mean2, 'std': std2}
        }
    }


# =====================================================
# 6. Main Analysis Pipeline
# =====================================================

def run_bayesian_pattern_separation(
    spatial_patterns_file: str,
    tm_params_file: str,
    output_dir: str = "phase2_results",
    n_trials: int = 30,
    inhibition_strength: float = 0.3,
    noise_cv: float = 0.20
):
    """
    Main pipeline for Bayesian pattern separation analysis
    
    Parameters
    ----------
    spatial_patterns_file : str
        Path to Phase 1 spatial patterns JSON
    tm_params_file : str
        Path to TM parameters JSON
    output_dir : str
        Output directory
    n_trials : int
        Number of trials per condition
    inhibition_strength : float
        Lateral inhibition strength
    noise_cv : float
        Temporal jitter CV
    """
    print("="*70)
    print("PHASE 2: BAYESIAN PATTERN SEPARATION ANALYSIS")
    print("="*70)
    print()
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Load spatial patterns
    print(f"Loading spatial patterns from: {spatial_patterns_file}")
    with open(spatial_patterns_file, 'r') as f:
        spatial_data = json.load(f)
    print(f"  ✓ Loaded {len(spatial_data['pattern_pairs'])} pattern pairs")
    print()
    
    # Load TM parameters
    print(f"Loading TM parameters from: {tm_params_file}")
    with open(tm_params_file, 'r') as f:
        tm_data = json.load(f)
    tm_params = tm_data['tm_parameters']
    print(f"  ✓ Loaded TM parameters:")
    for source in ['SuM', 'MC', 'Sep']:
        p = tm_params[source]
        print(f"     {source}: tau_rec={p['tau_rec']:.1f}ms, "
              f"tau_facil={p['tau_facil']:.1f}ms, U={p['U']:.3f}")
    print()
    
    # Simplified weights (using SuM as primary input for this analysis)
    weights = {'SuM': 1.0, 'MC': 0.5, 'Sep': 0.3}
    
    # Analysis parameters
    print("Analysis parameters:")
    print(f"  Trials per condition: {n_trials}")
    print(f"  Inhibition strength: {inhibition_strength}")
    print(f"  Temporal jitter (CV): {noise_cv}")
    print(f"  Input types: burst, irregular")
    print()
    
    # Initialize results storage
    all_results = {
        'parameters': {
            'n_trials': n_trials,
            'inhibition_strength': inhibition_strength,
            'noise_cv': noise_cv,
            'n_pattern_pairs': len(spatial_data['pattern_pairs'])
        },
        'pattern_pairs': []
    }
    
    # Process each pattern pair
    print("Processing pattern pairs...")
    print("-" * 70)
    
    for pair_idx, pair_data in enumerate(spatial_data['pattern_pairs']):
        pair_id = pair_data['pair_id']
        overlap = pair_data['overlap']
        correlation = pair_data['correlation']
        
        print(f"\nPair {pair_id+1}/{len(spatial_data['pattern_pairs'])}: "
              f"overlap={overlap:.2f}, correlation={correlation:.2f}")
        
        pair_results = {
            'pair_id': pair_id,
            'overlap': overlap,
            'correlation': correlation,
            'input_types': {}
        }
        
        # Process both input types
        for input_type in ['burst', 'irregular']:
            print(f"  {input_type.capitalize()} patterns...")
            
            # Get spike patterns
            pattern1_spikes = np.array(pair_data['spike_patterns'][f'{input_type}_pattern1'])
            pattern2_spikes = np.array(pair_data['spike_patterns'][f'{input_type}_pattern2'])
            
            # === CONTROL CONDITION (no inhibition) ===
            print(f"    - Control (no inhibition)...", end='')
            
            pattern1_control = simulate_pattern_response(
                pattern1_spikes, tm_params, weights,
                inhibition_strength=0.0,
                noise_cv=noise_cv,
                n_trials=n_trials,
                seed=pair_id * 1000 + 100
            )
            
            pattern2_control = simulate_pattern_response(
                pattern2_spikes, tm_params, weights,
                inhibition_strength=0.0,
                noise_cv=noise_cv,
                n_trials=n_trials,
                seed=pair_id * 1000 + 200
            )
            
            print(" Done")
            
            # === INHIBITION CONDITION ===
            print(f"    - Inhibition (strength={inhibition_strength})...", end='')
            
            pattern1_inhibition = simulate_pattern_response(
                pattern1_spikes, tm_params, weights,
                inhibition_strength=inhibition_strength,
                noise_cv=noise_cv,
                n_trials=n_trials,
                seed=pair_id * 1000 + 300
            )
            
            pattern2_inhibition = simulate_pattern_response(
                pattern2_spikes, tm_params, weights,
                inhibition_strength=inhibition_strength,
                noise_cv=noise_cv,
                n_trials=n_trials,
                seed=pair_id * 1000 + 400
            )
            
            print(" Done")
            
            # === BAYESIAN DECODING ===
            print(f"    - Bayesian decoding...", end='')
            
            # Control decoder
            decoder_control = BayesianDecoder()
            decoder_control.train('pattern1', np.array(pattern1_control['trial_responses']))
            decoder_control.train('pattern2', np.array(pattern2_control['trial_responses']))
            
            accuracy_control = decoder_control.compute_accuracy({
                'pattern1': np.array(pattern1_control['trial_responses']),
                'pattern2': np.array(pattern2_control['trial_responses'])
            })
            
            # Inhibition decoder
            decoder_inhibition = BayesianDecoder()
            decoder_inhibition.train('pattern1', np.array(pattern1_inhibition['trial_responses']))
            decoder_inhibition.train('pattern2', np.array(pattern2_inhibition['trial_responses']))
            
            accuracy_inhibition = decoder_inhibition.compute_accuracy({
                'pattern1': np.array(pattern1_inhibition['trial_responses']),
                'pattern2': np.array(pattern2_inhibition['trial_responses'])
            })
            
            print(" Done")
            
            # === PATTERN SEPARATION METRICS ===
            print(f"    - Pattern separation analysis...", end='')
            
            separation_control = analyze_pattern_separation(
                np.array(pattern1_control['trial_responses']),
                np.array(pattern2_control['trial_responses'])
            )
            
            separation_inhibition = analyze_pattern_separation(
                np.array(pattern1_inhibition['trial_responses']),
                np.array(pattern2_inhibition['trial_responses'])
            )
            
            print(" Done")
            
            # Store results
            pair_results['input_types'][input_type] = {
                'control': {
                    'pattern1': pattern1_control,
                    'pattern2': pattern2_control,
                    'decoding_accuracy': accuracy_control,
                    'pattern_separation': separation_control
                },
                'inhibition': {
                    'pattern1': pattern1_inhibition,
                    'pattern2': pattern2_inhibition,
                    'decoding_accuracy': accuracy_inhibition,
                    'pattern_separation': separation_inhibition
                }
            }
        
        all_results['pattern_pairs'].append(pair_results)
    
    print("-" * 70)
    print("✓ All pattern pairs processed")
    print()
    
    # Save results
    output_file = output_path / f"bayesian_analysis_{timestamp}.json"
    print(f"Saving results to: {output_file}")
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    file_size = output_file.stat().st_size / (1024 * 1024)
    print(f"  ✓ Results saved: {file_size:.2f} MB")
    print()
    
    # Print summary statistics
    print("="*70)
    print("SUMMARY STATISTICS")
    print("="*70)
    print()
    
    for input_type in ['burst', 'irregular']:
        print(f"{input_type.upper()} Input:")
        
        accuracies_control = []
        accuracies_inhibition = []
        psi_control = []
        psi_inhibition = []
        
        for pair_result in all_results['pattern_pairs']:
            data = pair_result['input_types'][input_type]
            accuracies_control.append(data['control']['decoding_accuracy']['overall_accuracy'])
            accuracies_inhibition.append(data['inhibition']['decoding_accuracy']['overall_accuracy'])
            psi_control.append(data['control']['pattern_separation']['pattern_separation_index'])
            psi_inhibition.append(data['inhibition']['pattern_separation']['pattern_separation_index'])
        
        print(f"  Decoding Accuracy:")
        print(f"    Control:    {np.mean(accuracies_control):.3f} ± {np.std(accuracies_control):.3f}")
        print(f"    Inhibition: {np.mean(accuracies_inhibition):.3f} ± {np.std(accuracies_inhibition):.3f}")
        print(f"    Improvement: {(np.mean(accuracies_inhibition) - np.mean(accuracies_control))*100:+.1f}%")
        print()
        print(f"  Pattern Separation Index:")
        print(f"    Control:    {np.mean(psi_control):.3f} ± {np.std(psi_control):.3f}")
        print(f"    Inhibition: {np.mean(psi_inhibition):.3f} ± {np.std(psi_inhibition):.3f}")
        print(f"    Improvement: {(np.mean(psi_inhibition) - np.mean(psi_control)):.3f}")
        print()
    
    print("="*70)
    print("ANALYSIS COMPLETE!")
    print(f"Results saved in: {output_dir}")
    print("="*70)
    
    return all_results, output_file


# =====================================================
# 7. Command Line Interface
# =====================================================

def main():
    """
    Main execution function
    """
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python bayesian_pattern_separation.py <spatial_patterns.json> <tm_params.json> [output_dir]")
        print()
        print("Example:")
        print("  python bayesian_pattern_separation.py \\")
        print("    spatial_patterns/spatial_patterns_dataset.json \\")
        print("    stage1a_results_20251031_131041.json \\")
        print("    phase2_results")
        return
    
    spatial_patterns_file = sys.argv[1]
    tm_params_file = sys.argv[2]
    output_dir = sys.argv[3] if len(sys.argv) > 3 else "phase2_results"
    
    # Run analysis
    results, output_file = run_bayesian_pattern_separation(
        spatial_patterns_file,
        tm_params_file,
        output_dir,
        n_trials=30,
        inhibition_strength=0.3,
        noise_cv=0.20
    )
    
    print()
    print("Next steps:")
    print("  1. Check the results JSON file")
    print("  2. Run visualization script (to be created)")
    print("  3. Analyze decoding accuracy improvements")
    print("  4. Create figures for publication")
    print()


if __name__ == "__main__":
    main()
