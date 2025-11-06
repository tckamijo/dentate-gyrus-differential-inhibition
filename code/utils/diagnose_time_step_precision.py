#!/usr/bin/env python3
"""
Diagnostic: Time Step Precision Analysis

Checks if temporal jitter is properly implemented given the discrete time step.
"""

import numpy as np
import matplotlib.pyplot as plt

# Simulation parameters
DT = 0.1  # ms (time step)
SIMULATION_TIME = 1000  # ms
BASE_ISI = 20  # ms (50 Hz)
INPUT_START = 100  # ms
INPUT_DURATION = 200  # ms

def generate_jittered_spikes_diagnostic(jitter_sd_ms, n_trials=10):
    """Generate spikes and analyze actual jitter achieved"""
    
    results = {
        'requested_jitter': jitter_sd_ms,
        'achieved_jitters': [],
        'spike_counts': [],
        'isis': []
    }
    
    for trial in range(n_trials):
        spike_times = []
        current_time = 0
        
        while current_time < INPUT_DURATION:
            # Add jitter
            jitter = np.random.normal(0, jitter_sd_ms)
            isi = BASE_ISI + jitter
            isi = max(isi, 2.0)  # Minimum ISI
            
            current_time += isi
            if current_time < INPUT_DURATION:
                spike_times.append(current_time)
        
        # Convert to spike train with discrete time steps
        n_steps = int(SIMULATION_TIME / DT)
        spike_train = np.zeros(n_steps)
        
        actual_spike_times = []
        for spike_time in spike_times:
            absolute_time = INPUT_START + spike_time
            spike_idx = int(absolute_time / DT)
            
            if spike_idx < n_steps:
                spike_train[spike_idx] = 1
                # Actual spike time after discretization
                actual_spike_times.append(spike_idx * DT)
        
        # Calculate achieved ISIs
        if len(actual_spike_times) > 1:
            isis = np.diff(actual_spike_times)
            achieved_jitter = np.std(isis - BASE_ISI)
            
            results['achieved_jitters'].append(achieved_jitter)
            results['spike_counts'].append(len(actual_spike_times))
            results['isis'].extend(isis.tolist())
    
    return results

# Test different jitter levels
jitter_levels = [0.001, 0.01, 0.1, 0.5, 1.0, 2.0]

print("=" * 80)
print("TIME STEP PRECISION DIAGNOSTIC")
print("=" * 80)
print(f"\nTime step (DT): {DT} ms")
print(f"Base ISI: {BASE_ISI} ms (50 Hz)")
print(f"Input duration: {INPUT_DURATION} ms")
print(f"Expected spikes: ~{INPUT_DURATION / BASE_ISI:.0f}")
print()

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for idx, jitter_sd in enumerate(jitter_levels):
    print(f"\nJitter SD = {jitter_sd} ms ({jitter_sd/BASE_ISI*100:.3f}% of ISI)")
    print("-" * 60)
    
    results = generate_jittered_spikes_diagnostic(jitter_sd, n_trials=50)
    
    achieved_jitters = results['achieved_jitters']
    isis = results['isis']
    
    if achieved_jitters:
        mean_achieved = np.mean(achieved_jitters)
        ratio = mean_achieved / jitter_sd if jitter_sd > 0 else 0
        
        print(f"  Requested jitter SD: {jitter_sd:.4f} ms")
        print(f"  Achieved jitter SD:  {mean_achieved:.4f} ms")
        print(f"  Ratio (achieved/requested): {ratio:.3f}")
        print(f"  Mean spike count: {np.mean(results['spike_counts']):.1f}")
        
        # Diagnostic
        if ratio < 0.1 and jitter_sd < DT:
            print(f"  ⚠️  WARNING: Jitter < time step! Discretization error significant.")
        elif ratio < 0.5:
            print(f"  ⚠️  WARNING: Achieved jitter much less than requested.")
        else:
            print(f"  ✓  Jitter properly implemented.")
    
    # Plot ISI distribution
    ax = axes[idx]
    
    if isis:
        ax.hist(isis, bins=30, alpha=0.7, edgecolor='black')
        ax.axvline(BASE_ISI, color='red', linestyle='--', linewidth=2, label='Target ISI')
        ax.set_xlabel('Inter-Spike Interval (ms)')
        ax.set_ylabel('Frequency')
        ax.set_title(f'Jitter SD = {jitter_sd} ms\n(Achieved: {mean_achieved:.4f} ms)')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # Add statistics
        if len(isis) > 0:
            isi_mean = np.mean(isis)
            isi_std = np.std(isis)
            ax.text(0.95, 0.95, f'Mean: {isi_mean:.2f} ms\nSD: {isi_std:.2f} ms',
                   transform=ax.transAxes, ha='right', va='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/time_step_precision_diagnostic.png', dpi=300)
print("\n" + "=" * 80)
print("Diagnostic plot saved: time_step_precision_diagnostic.png")
print("=" * 80)

# Summary analysis
print("\n" + "=" * 80)
print("SUMMARY AND RECOMMENDATIONS")
print("=" * 80)

print(f"""
CRITICAL FINDING:
- Time step: {DT} ms
- Smallest jitter tested: {min(jitter_levels)} ms
- Ratio: {min(jitter_levels)/DT:.3f}

When jitter < time step:
1. Discretization error dominates
2. Actual jitter is suppressed
3. Spikes are quantized to DT grid
4. Pattern separation may fail artificially

RECOMMENDATIONS:
1. Use DT = 0.01 ms (10x smaller) for jitter < 0.1 ms
2. Or focus on jitter ≥ 0.1 ms (≥ DT)
3. Report this limitation in paper

ALTERNATIVE EXPLANATION:
If the mechanism requires PERFECT synchrony (exactly 0 ms):
- This is computationally interesting
- But biologically impossible
- Suggest reframing as theoretical bound
""")

plt.show()
