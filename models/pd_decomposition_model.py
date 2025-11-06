"""
PD Pathway Decomposition: Three-Input Source Model
===================================================
Decomposes PD pathway responses into contributions from:
- SuM (Supramammillary nucleus)
- MC (Mossy cells)
- Sep (Medial septum)

Uses exhaustive grid search with 30 trials per condition.

Author: Tadanobu C. Kamijo
Date: 2025-10-30
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats, optimize
from datetime import datetime
import logging
import json
from pathlib import Path
from itertools import product
import multiprocessing as mp
from functools import partial

def setup_logging():
    """Setup logging for optimization"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"pd_decomposition_{timestamp}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler()
        ]
    )
    
    logging.info("="*70)
    logging.info("PD PATHWAY DECOMPOSITION: THREE-INPUT SOURCE MODEL")
    logging.info("="*70)
    
    return log_filename

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "axes.labelsize": 14,
    "legend.fontsize": 11,
})

class TsodyksMarkramSynapse:
    """
    Tsodyks-Markram synapse with biological variability
    Based on existing implementation from figure3/figure5
    """
    
    def __init__(self, tau_rec, tau_facil, U, name="synapse"):
        self.base_tau_rec = float(tau_rec)
        self.base_tau_facil = float(tau_facil)
        self.base_U = float(U)
        self.name = name
        self.reset()
    
    def reset(self):
        """Reset synapse to initial state"""
        self.x = 1.0
        self.u = self.base_U
        self.last_time = 0.0
        self.tau_rec = self.base_tau_rec
        self.tau_facil = self.base_tau_facil
        self.U = self.base_U
    
    def set_trial_parameters(self, cv=0.20):
        """Set parameters with biological variability"""
        self.tau_rec = max(
            np.random.normal(self.base_tau_rec, self.base_tau_rec * cv),
            self.base_tau_rec * 0.5
        )
        self.tau_facil = max(
            np.random.normal(self.base_tau_facil, self.base_tau_facil * cv),
            self.base_tau_facil * 0.5
        )
        self.U = np.clip(
            np.random.normal(self.base_U, self.base_U * cv),
            0.05, 0.95
        )
    
    def stimulate(self, time):
        """Process stimulation at given time and return response"""
        dt = time - self.last_time
        
        if dt > 0:
            # Recovery and facilitation dynamics
            self.x = 1 - (1 - self.x) * np.exp(-dt / self.tau_rec)
            self.u = self.U + (self.u - self.U) * np.exp(-dt / self.tau_facil)
        
        # Synaptic response
        response = self.u * self.x
        
        # Update state
        self.x = self.x * (1 - self.u)
        self.u = self.u + self.U * (1 - self.u)
        self.last_time = time
        
        return response

class ThreeInputPDModel:
    """
    Three-input source model for PD pathway
    PD(f) = α₁·SuM(f) + α₂·MC(f) + α₃·Sep(f)
    where α₁ + α₂ + α₃ = 1
    """
    
    def __init__(self, sum_params, mc_params, sep_params, weights):
        """
        Parameters:
        -----------
        sum_params : tuple (tau_rec, tau_facil, U)
        mc_params : tuple (tau_rec, tau_facil, U)
        sep_params : tuple (tau_rec, tau_facil, U)
        weights : tuple (alpha1, alpha2, alpha3) with sum = 1
        """
        self.sum_syn = TsodyksMarkramSynapse(*sum_params, name="SuM")
        self.mc_syn = TsodyksMarkramSynapse(*mc_params, name="MC")
        self.sep_syn = TsodyksMarkramSynapse(*sep_params, name="Sep")
        
        # Ensure weights sum to 1
        weights = np.array(weights)
        self.weights = weights / weights.sum()
        
        self.params = {
            'sum': sum_params,
            'mc': mc_params,
            'sep': sep_params,
            'weights': tuple(self.weights)
        }
    
    def simulate_single_trial(self, frequency, n_pulses=10, cv=0.20):
        """
        Simulate single trial for given frequency
        
        Returns:
        --------
        normalized_response : np.array
            Response normalized to first pulse = 100%
        """
        # Reset all synapses
        self.sum_syn.reset()
        self.mc_syn.reset()
        self.sep_syn.reset()
        
        # Set trial parameters with variability
        self.sum_syn.set_trial_parameters(cv)
        self.mc_syn.set_trial_parameters(cv)
        self.sep_syn.set_trial_parameters(cv)
        
        # Calculate ISI
        isi = 1000.0 / frequency  # ms
        
        # Simulate pulse train
        responses = []
        for i in range(n_pulses):
            time = i * isi
            
            sum_resp = self.sum_syn.stimulate(time)
            mc_resp = self.mc_syn.stimulate(time)
            sep_resp = self.sep_syn.stimulate(time)
            
            # Weighted combination
            total_resp = (self.weights[0] * sum_resp +
                         self.weights[1] * mc_resp +
                         self.weights[2] * sep_resp)
            
            responses.append(total_resp)
        
        # Normalize to first pulse = 100%
        responses = np.array(responses)
        if responses[0] > 0:
            normalized = 100.0 * responses / responses[0]
        else:
            normalized = np.full(n_pulses, 100.0)
        
        return normalized
    
    def simulate_multiple_trials(self, frequency, n_pulses=10, 
                                 n_trials=30, cv=0.20):
        """
        Simulate multiple trials and return mean ± SEM
        
        Returns:
        --------
        mean_response, sem_response : np.array
        """
        all_trials = []
        
        for trial in range(n_trials):
            trial_response = self.simulate_single_trial(
                frequency, n_pulses, cv
            )
            all_trials.append(trial_response)
        
        all_trials = np.array(all_trials)
        mean_response = np.mean(all_trials, axis=0)
        sem_response = stats.sem(all_trials, axis=0)
        
        return mean_response, sem_response

def get_pd_experimental_data():
    """
    Get PD pathway experimental data from original study
    Returns mean responses for each frequency
    
    Based on figure5: frequencies = [1, 5, 10, 15, 20, 25, 30, 40] Hz
    """
    # This will be replaced with actual experimental data
    # For now, using the 20Hz threshold model as "experimental" target
    
    frequencies = [1, 5, 10, 15, 20, 25, 30, 40]
    
    def get_pd_params_20hz(freq):
        if freq < 20.0:
            return 460.0, 20.0, 0.32
        else:
            return 184.0, 52.5, 0.2135
    
    experimental_data = {}
    
    for freq in frequencies:
        tau_rec, tau_facil, U = get_pd_params_20hz(freq)
        syn = TsodyksMarkramSynapse(tau_rec, tau_facil, U)
        
        # Simulate to get "experimental" data
        all_trials = []
        for trial in range(30):
            syn.reset()
            syn.set_trial_parameters(cv=0.20)
            
            isi = 1000.0 / freq
            responses = []
            
            for i in range(10):
                time = i * isi
                responses.append(syn.stimulate(time))
            
            responses = np.array(responses)
            if responses[0] > 0:
                normalized = 100.0 * responses / responses[0]
            else:
                normalized = np.full(10, 100.0)
            
            all_trials.append(normalized)
        
        all_trials = np.array(all_trials)
        experimental_data[freq] = {
            'mean': np.mean(all_trials, axis=0),
            'sem': stats.sem(all_trials, axis=0)
        }
    
    return experimental_data

def calculate_model_error(model, experimental_data, n_trials=30, cv=0.20):
    """
    Calculate error between model predictions and experimental data
    
    Returns:
    --------
    total_error : float
        Normalized sum of squared errors across all frequencies
    freq_errors : dict
        Error for each frequency
    """
    freq_errors = {}
    total_error = 0.0
    
    for freq, exp_data in experimental_data.items():
        # Simulate model
        model_mean, model_sem = model.simulate_multiple_trials(
            freq, n_pulses=10, n_trials=n_trials, cv=cv
        )
        
        # Calculate normalized squared error
        exp_mean = exp_data['mean']
        error = np.sum((model_mean - exp_mean)**2) / np.sum(exp_mean**2)
        
        freq_errors[freq] = error
        total_error += error
    
    return total_error, freq_errors

def define_parameter_space():
    """
    Define parameter search space for three input sources
    
    Based on literature (to be refined):
    - SuM: Fast recovery, moderate facilitation
    - MC: Medium recovery, low facilitation
    - Sep: Slow recovery, modulatory
    """
    
    # Parameter ranges (coarse grid for initial search)
    param_space = {
        'sum': {
            'tau_rec': [150, 200, 250, 300],      # Fast recovery
            'tau_facil': [30, 40, 50, 60],        # Moderate facilitation
            'U': [0.15, 0.20, 0.25, 0.30]        # Low-medium utilization
        },
        'mc': {
            'tau_rec': [300, 400, 500, 600],      # Medium recovery
            'tau_facil': [15, 20, 25, 30],        # Low facilitation
            'U': [0.20, 0.25, 0.30, 0.35]        # Medium utilization
        },
        'sep': {
            'tau_rec': [800, 1000, 1500, 2000],   # Slow recovery
            'tau_facil': [10, 15, 20, 25],        # Low facilitation
            'U': [0.25, 0.30, 0.35, 0.40]        # Medium-high utilization
        },
        'weights': {
            # Generate weight combinations that sum to 1
            'alpha1': [0.2, 0.3, 0.4, 0.5],
            'alpha2': [0.2, 0.3, 0.4, 0.5]
            # alpha3 = 1 - alpha1 - alpha2
        }
    }
    
    return param_space

def generate_parameter_combinations(param_space):
    """
    Generate all valid parameter combinations
    
    Returns:
    --------
    combinations : list of dict
        Each dict contains a valid parameter set
    """
    combinations = []
    
    # Generate all combinations of synapse parameters
    sum_combos = list(product(
        param_space['sum']['tau_rec'],
        param_space['sum']['tau_facil'],
        param_space['sum']['U']
    ))
    
    mc_combos = list(product(
        param_space['mc']['tau_rec'],
        param_space['mc']['tau_facil'],
        param_space['mc']['U']
    ))
    
    sep_combos = list(product(
        param_space['sep']['tau_rec'],
        param_space['sep']['tau_facil'],
        param_space['sep']['U']
    ))
    
    # Generate weight combinations where alpha1 + alpha2 <= 1
    weight_combos = []
    for alpha1 in param_space['weights']['alpha1']:
        for alpha2 in param_space['weights']['alpha2']:
            if alpha1 + alpha2 <= 1.0:
                alpha3 = 1.0 - alpha1 - alpha2
                weight_combos.append((alpha1, alpha2, alpha3))
    
    # Combine all
    for sum_p in sum_combos:
        for mc_p in mc_combos:
            for sep_p in sep_combos:
                for weights in weight_combos:
                    combinations.append({
                        'sum_params': sum_p,
                        'mc_params': mc_p,
                        'sep_params': sep_p,
                        'weights': weights
                    })
    
    return combinations

def evaluate_single_parameter_set(params_dict, experimental_data, 
                                  n_trials=30, cv=0.20):
    """
    Evaluate a single parameter set (for parallel processing)
    
    Returns:
    --------
    result : dict
        Contains parameters and error
    """
    try:
        model = ThreeInputPDModel(
            params_dict['sum_params'],
            params_dict['mc_params'],
            params_dict['sep_params'],
            params_dict['weights']
        )
        
        total_error, freq_errors = calculate_model_error(
            model, experimental_data, n_trials, cv
        )
        
        return {
            'params': params_dict,
            'total_error': total_error,
            'freq_errors': freq_errors
        }
    
    except Exception as e:
        logging.error(f"Error evaluating parameters: {e}")
        return {
            'params': params_dict,
            'total_error': np.inf,
            'freq_errors': {}
        }

def grid_search_optimization(n_trials=30, cv=0.20, n_processes=None):
    """
    Exhaustive grid search optimization
    
    Parameters:
    -----------
    n_trials : int
        Number of trials per condition
    cv : float
        Coefficient of variation
    n_processes : int or None
        Number of parallel processes (None = use all available)
    
    Returns:
    --------
    results_df : pd.DataFrame
        All results sorted by error
    best_params : dict
        Best parameter set
    """
    logging.info("Starting grid search optimization...")
    
    # Get experimental data
    experimental_data = get_pd_experimental_data()
    logging.info(f"Loaded experimental data for {len(experimental_data)} frequencies")
    
    # Define parameter space
    param_space = define_parameter_space()
    
    # Generate all combinations
    combinations = generate_parameter_combinations(param_space)
    total_combinations = len(combinations)
    logging.info(f"Total parameter combinations: {total_combinations}")
    
    # Estimate computation time
    # Rough estimate: ~0.5s per combination per frequency
    estimated_time_hours = (total_combinations * len(experimental_data) * 0.5) / 3600
    logging.info(f"Estimated computation time: {estimated_time_hours:.1f} hours")
    
    # Parallel evaluation
    if n_processes is None:
        n_processes = mp.cpu_count()
    
    logging.info(f"Using {n_processes} parallel processes")
    
    # Create partial function with fixed arguments
    eval_func = partial(
        evaluate_single_parameter_set,
        experimental_data=experimental_data,
        n_trials=n_trials,
        cv=cv
    )
    
    # Run parallel evaluation
    with mp.Pool(n_processes) as pool:
        results = []
        for i, result in enumerate(pool.imap(eval_func, combinations)):
            results.append(result)
            
            if (i + 1) % 100 == 0:
                logging.info(f"Evaluated {i+1}/{total_combinations} combinations "
                           f"({100*(i+1)/total_combinations:.1f}%)")
    
    # Convert to DataFrame
    results_data = []
    for result in results:
        row = {
            'sum_tau_rec': result['params']['sum_params'][0],
            'sum_tau_facil': result['params']['sum_params'][1],
            'sum_U': result['params']['sum_params'][2],
            'mc_tau_rec': result['params']['mc_params'][0],
            'mc_tau_facil': result['params']['mc_params'][1],
            'mc_U': result['params']['mc_params'][2],
            'sep_tau_rec': result['params']['sep_params'][0],
            'sep_tau_facil': result['params']['sep_params'][1],
            'sep_U': result['params']['sep_params'][2],
            'alpha_sum': result['params']['weights'][0],
            'alpha_mc': result['params']['weights'][1],
            'alpha_sep': result['params']['weights'][2],
            'total_error': result['total_error']
        }
        
        # Add frequency-specific errors
        for freq, error in result['freq_errors'].items():
            row[f'error_{freq}Hz'] = error
        
        results_data.append(row)
    
    results_df = pd.DataFrame(results_data)
    results_df = results_df.sort_values('total_error')
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = f"pd_decomposition_results_{timestamp}.csv"
    results_df.to_csv(results_file, index=False)
    logging.info(f"Saved results to {results_file}")
    
    # Best parameters
    best_row = results_df.iloc[0]
    best_params = {
        'sum_params': (best_row['sum_tau_rec'], 
                      best_row['sum_tau_facil'], 
                      best_row['sum_U']),
        'mc_params': (best_row['mc_tau_rec'], 
                     best_row['mc_tau_facil'], 
                     best_row['mc_U']),
        'sep_params': (best_row['sep_tau_rec'], 
                      best_row['sep_tau_facil'], 
                      best_row['sep_U']),
        'weights': (best_row['alpha_sum'], 
                   best_row['alpha_mc'], 
                   best_row['alpha_sep'])
    }
    
    logging.info("\n" + "="*70)
    logging.info("BEST PARAMETERS FOUND:")
    logging.info("="*70)
    logging.info(f"Total Error: {best_row['total_error']:.6f}")
    logging.info(f"\nSuM: τ_rec={best_params['sum_params'][0]:.1f}ms, "
                f"τ_facil={best_params['sum_params'][1]:.1f}ms, "
                f"U={best_params['sum_params'][2]:.3f}")
    logging.info(f"MC:  τ_rec={best_params['mc_params'][0]:.1f}ms, "
                f"τ_facil={best_params['mc_params'][1]:.1f}ms, "
                f"U={best_params['mc_params'][2]:.3f}")
    logging.info(f"Sep: τ_rec={best_params['sep_params'][0]:.1f}ms, "
                f"τ_facil={best_params['sep_params'][1]:.1f}ms, "
                f"U={best_params['sep_params'][2]:.3f}")
    logging.info(f"\nWeights: SuM={best_params['weights'][0]:.3f}, "
                f"MC={best_params['weights'][1]:.3f}, "
                f"Sep={best_params['weights'][2]:.3f}")
    
    return results_df, best_params

def main():
    """Main execution"""
    print("="*70)
    print("PD PATHWAY DECOMPOSITION: THREE-INPUT SOURCE MODEL")
    print("Exhaustive grid search with 30 trials per condition")
    print("="*70)
    
    log_file = setup_logging()
    
    try:
        # Run grid search
        results_df, best_params = grid_search_optimization(
            n_trials=30,
            cv=0.20,
            n_processes=None  # Use all available cores
        )
        
        # Save best parameters
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        params_file = f"best_parameters_{timestamp}.json"
        with open(params_file, 'w') as f:
            json.dump(best_params, f, indent=2)
        
        logging.info(f"\nBest parameters saved to: {params_file}")
        logging.info(f"Log file: {log_file}")
        logging.info("\n" + "="*70)
        logging.info("GRID SEARCH COMPLETE")
        logging.info("="*70)
        
        print(f"\nOptimization complete!")
        print(f"Results saved. Check {log_file} for details.")
        
    except Exception as e:
        logging.error(f"Error in main: {e}", exc_info=True)
        raise

if __name__ == "__main__":
    main()
