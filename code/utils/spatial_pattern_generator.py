#!/usr/bin/env python3
"""
Spatial Pattern Generator for Bayesian Decoding Analysis
=========================================================

This script generates place field-like spatial patterns for analyzing
pattern separation performance with and without lateral inhibition.

Author: Tadanobu Hayakawa
Date: 2025-11-03
Version: 1.0
"""

import numpy as np
import json
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import poisson

class PlaceFieldGenerator:
    """
    Generate place field-like input patterns for pattern separation analysis.
    
    This class creates realistic place cell firing patterns with controllable
    spatial overlap, then converts them to spike timing patterns (burst or irregular).
    """
    
    def __init__(self, track_length=100, field_width=15, peak_rate=20, 
                 dt=0.1, random_seed=42):
        """
        Parameters
        ----------
        track_length : float
            Length of virtual linear track (cm)
        field_width : float
            Spatial width (sigma) of Gaussian place fields (cm)
        peak_rate : float
            Peak firing rate at field center (Hz)
        dt : float
            Time step for simulation (ms)
        random_seed : int
            Random seed for reproducibility
        """
        self.track_length = track_length
        self.field_width = field_width
        self.peak_rate = peak_rate
        self.dt = dt
        np.random.seed(random_seed)
        
    def gaussian_place_field(self, position, field_center, width):
        """
        Generate Gaussian tuning curve for a place field.
        
        Parameters
        ----------
        position : array-like
            Spatial positions (cm)
        field_center : float
            Center of place field (cm)
        width : float
            Width (sigma) of place field (cm)
            
        Returns
        -------
        firing_rate : array
            Firing rate at each position (Hz)
        """
        return self.peak_rate * np.exp(-0.5 * ((position - field_center) / width) ** 2)
    
    def generate_pattern_pair(self, overlap=0.5):
        """
        Generate a pair of place fields with specified overlap.
        
        Parameters
        ----------
        overlap : float
            Overlap coefficient (0-1). Higher values = more similar patterns.
            
        Returns
        -------
        field1, field2 : dict
            Dictionary containing:
            - 'center': field center position
            - 'tuning_curve': spatial tuning curve
            - 'correlation': spatial correlation with other field
        """
        # Generate positions
        positions = np.linspace(0, self.track_length, 1000)
        
        # Random center for first field (avoid edges)
        center1 = np.random.uniform(20, self.track_length - 20)
        
        # Second field center based on desired overlap
        # overlap = 0 → distant fields
        # overlap = 1 → identical fields
        max_distance = 4 * self.field_width  # ~99% of Gaussian is within 3σ
        distance = max_distance * (1 - overlap)
        center2 = center1 + np.random.choice([-1, 1]) * distance
        
        # Ensure center2 is within track bounds
        center2 = np.clip(center2, 20, self.track_length - 20)
        
        # Generate tuning curves
        tuning1 = self.gaussian_place_field(positions, center1, self.field_width)
        tuning2 = self.gaussian_place_field(positions, center2, self.field_width)
        
        # Calculate spatial correlation
        correlation = np.corrcoef(tuning1, tuning2)[0, 1]
        
        field1 = {
            'center': center1,
            'tuning_curve': tuning1.tolist(),
            'positions': positions.tolist()
        }
        
        field2 = {
            'center': center2,
            'tuning_curve': tuning2.tolist(),
            'positions': positions.tolist(),
            'correlation': correlation,
            'overlap': overlap
        }
        
        return field1, field2
    
    def tuning_curve_to_spike_times(self, tuning_curve, duration=5000, 
                                      traverse_speed=20):
        """
        Convert spatial tuning curve to spike times assuming linear track traversal.
        
        Parameters
        ----------
        tuning_curve : array
            Firing rate as function of position
        duration : float
            Total duration (ms)
        traverse_speed : float
            Speed of traversal (cm/s)
            
        Returns
        -------
        spike_times : array
            Array of spike times (ms)
        """
        positions = np.linspace(0, self.track_length, len(tuning_curve))
        
        # Time to traverse track
        traverse_time = (self.track_length / traverse_speed) * 1000  # ms
        n_traversals = int(duration / traverse_time)
        
        all_spike_times = []
        
        for trav in range(n_traversals):
            t_start = trav * traverse_time
            
            # Current position vs time
            time_points = np.arange(0, traverse_time, self.dt)
            current_positions = (time_points / traverse_time) * self.track_length
            
            # Interpolate firing rate at current positions
            firing_rates = np.interp(current_positions, positions, tuning_curve)
            
            # Generate spikes using Poisson process
            for t, rate in zip(time_points, firing_rates):
                # Probability of spike in dt window
                spike_prob = (rate / 1000) * self.dt  # Convert Hz to prob/ms
                if np.random.random() < spike_prob:
                    all_spike_times.append(t_start + t)
        
        return np.array(sorted(all_spike_times))
    
    def create_burst_pattern(self, spike_times, burst_freq=50, n_pulses=5):
        """
        Convert irregular spike times to burst pattern.
        
        Parameters
        ----------
        spike_times : array
            Original spike times
        burst_freq : float
            Intra-burst frequency (Hz)
        n_pulses : int
            Number of spikes per burst
            
        Returns
        -------
        burst_times : array
            Burst spike times
        """
        isi = 1000 / burst_freq  # Inter-spike interval within burst (ms)
        
        burst_times = []
        for t in spike_times:
            # Create burst centered on original spike time
            burst = [t + i * isi for i in range(n_pulses)]
            burst_times.extend(burst)
        
        return np.array(sorted(burst_times))
    
    def create_irregular_pattern(self, spike_times, target_rate=10, cv=1.0):
        """
        Create irregular (Poisson-like) pattern with controlled rate and variability.
        
        Parameters
        ----------
        spike_times : array
            Original spike times (for duration reference)
        target_rate : float
            Mean firing rate (Hz)
        cv : float
            Coefficient of variation (1.0 = Poisson)
            
        Returns
        -------
        irregular_times : array
            Irregular spike times
        """
        if len(spike_times) == 0:
            return np.array([])
        
        duration = spike_times[-1] if len(spike_times) > 0 else 5000
        
        # Mean ISI
        mean_isi = 1000 / target_rate  # ms
        
        # Generate ISIs with desired CV
        if cv == 1.0:
            # Exponential distribution (Poisson process)
            n_spikes = int(duration / mean_isi)
            isis = np.random.exponential(mean_isi, n_spikes)
        else:
            # Gamma distribution for other CVs
            n_spikes = int(duration / mean_isi)
            shape = 1 / (cv ** 2)
            scale = mean_isi * (cv ** 2)
            isis = np.random.gamma(shape, scale, n_spikes)
        
        # Convert ISIs to spike times
        irregular_times = np.cumsum(isis)
        irregular_times = irregular_times[irregular_times < duration]
        
        return irregular_times
    
    def generate_dataset(self, n_pairs=20, overlap_range=(0.3, 0.9)):
        """
        Generate complete dataset of pattern pairs with varying overlap.
        
        Parameters
        ----------
        n_pairs : int
            Number of pattern pairs to generate
        overlap_range : tuple
            (min, max) overlap values
            
        Returns
        -------
        dataset : dict
            Complete dataset with all pattern pairs
        """
        dataset = {
            'parameters': {
                'track_length': self.track_length,
                'field_width': self.field_width,
                'peak_rate': self.peak_rate,
                'n_pairs': n_pairs,
                'overlap_range': overlap_range
            },
            'pattern_pairs': []
        }
        
        # Generate pairs with uniformly distributed overlaps
        overlaps = np.linspace(overlap_range[0], overlap_range[1], n_pairs)
        
        for i, overlap in enumerate(overlaps):
            print(f"Generating pattern pair {i+1}/{n_pairs} (overlap={overlap:.2f})...")
            
            # Generate place fields
            field1, field2 = self.generate_pattern_pair(overlap)
            
            # Convert to spike times
            spikes1 = self.tuning_curve_to_spike_times(
                np.array(field1['tuning_curve'])
            )
            spikes2 = self.tuning_curve_to_spike_times(
                np.array(field2['tuning_curve'])
            )
            
            # Create burst patterns
            burst1 = self.create_burst_pattern(spikes1)
            burst2 = self.create_burst_pattern(spikes2)
            
            # Create irregular patterns
            irregular1 = self.create_irregular_pattern(spikes1)
            irregular2 = self.create_irregular_pattern(spikes2)
            
            pair_data = {
                'pair_id': i,
                'overlap': overlap,
                'correlation': field2['correlation'],
                'field1': field1,
                'field2': field2,
                'spike_patterns': {
                    'original_spikes1': spikes1.tolist(),
                    'original_spikes2': spikes2.tolist(),
                    'burst_pattern1': burst1.tolist(),
                    'burst_pattern2': burst2.tolist(),
                    'irregular_pattern1': irregular1.tolist(),
                    'irregular_pattern2': irregular2.tolist()
                }
            }
            
            dataset['pattern_pairs'].append(pair_data)
        
        return dataset
    
    def visualize_pattern_pair(self, field1, field2, spike_patterns, 
                               save_path=None):
        """
        Create comprehensive visualization of a pattern pair.
        
        Parameters
        ----------
        field1, field2 : dict
            Place field data
        spike_patterns : dict
            Spike timing patterns
        save_path : str, optional
            Path to save figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Panel A: Tuning curves
        ax = axes[0, 0]
        positions = np.array(field1['positions'])
        tuning1 = np.array(field1['tuning_curve'])
        tuning2 = np.array(field2['tuning_curve'])
        
        ax.plot(positions, tuning1, 'b-', linewidth=2, label='Field 1')
        ax.plot(positions, tuning2, 'r-', linewidth=2, label='Field 2')
        ax.axvline(field1['center'], color='b', linestyle='--', alpha=0.5)
        ax.axvline(field2['center'], color='r', linestyle='--', alpha=0.5)
        ax.set_xlabel('Position (cm)', fontsize=12)
        ax.set_ylabel('Firing Rate (Hz)', fontsize=12)
        ax.set_title('A. Place Field Tuning Curves', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        # Add correlation text
        corr = field2.get('correlation', 0)
        overlap = field2.get('overlap', 0)
        ax.text(0.05, 0.95, f'Overlap: {overlap:.2f}\nCorrelation: {corr:.2f}',
                transform=ax.transAxes, fontsize=11, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Panel B: Raster plot (burst patterns)
        ax = axes[0, 1]
        burst1 = np.array(spike_patterns['burst_pattern1'])
        burst2 = np.array(spike_patterns['burst_pattern2'])
        
        if len(burst1) > 0:
            ax.scatter(burst1, np.ones_like(burst1), c='b', marker='|', 
                      s=100, label='Burst 1')
        if len(burst2) > 0:
            ax.scatter(burst2, np.ones_like(burst2) * 2, c='r', marker='|', 
                      s=100, label='Burst 2')
        
        ax.set_xlabel('Time (ms)', fontsize=12)
        ax.set_ylabel('Pattern', fontsize=12)
        ax.set_title('B. Burst Patterns (50 Hz)', fontsize=14, fontweight='bold')
        ax.set_yticks([1, 2])
        ax.set_yticklabels(['Pattern 1', 'Pattern 2'])
        ax.set_xlim([0, 500])  # First 500ms only
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, axis='x')
        
        # Panel C: Raster plot (irregular patterns)
        ax = axes[1, 0]
        irreg1 = np.array(spike_patterns['irregular_pattern1'])
        irreg2 = np.array(spike_patterns['irregular_pattern2'])
        
        if len(irreg1) > 0:
            ax.scatter(irreg1, np.ones_like(irreg1), c='b', marker='|', 
                      s=100, label='Irregular 1')
        if len(irreg2) > 0:
            ax.scatter(irreg2, np.ones_like(irreg2) * 2, c='r', marker='|', 
                      s=100, label='Irregular 2')
        
        ax.set_xlabel('Time (ms)', fontsize=12)
        ax.set_ylabel('Pattern', fontsize=12)
        ax.set_title('C. Irregular Patterns (10 Hz mean)', fontsize=14, fontweight='bold')
        ax.set_yticks([1, 2])
        ax.set_yticklabels(['Pattern 1', 'Pattern 2'])
        ax.set_xlim([0, 500])  # First 500ms only
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, axis='x')
        
        # Panel D: ISI histograms
        ax = axes[1, 1]
        
        # Calculate ISIs
        if len(burst1) > 1:
            isi_burst = np.diff(burst1)
            ax.hist(isi_burst[isi_burst < 100], bins=50, alpha=0.6, 
                   color='blue', label='Burst ISI', density=True)
        
        if len(irreg1) > 1:
            isi_irreg = np.diff(irreg1)
            ax.hist(isi_irreg[isi_irreg < 100], bins=50, alpha=0.6, 
                   color='red', label='Irregular ISI', density=True)
        
        ax.set_xlabel('Inter-Spike Interval (ms)', fontsize=12)
        ax.set_ylabel('Probability Density', fontsize=12)
        ax.set_title('D. ISI Distributions', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Figure saved: {save_path}")
        
        plt.close()

def main():
    """
    Main execution: Generate complete dataset and visualizations.
    """
    print("="*70)
    print("SPATIAL PATTERN GENERATION FOR BAYESIAN DECODING")
    print("="*70)
    print()
    
    # Create output directory
    output_dir = Path("spatial_patterns")
    output_dir.mkdir(exist_ok=True)
    print(f"Output directory: {output_dir}")
    print()
    
    # Initialize generator
    print("Initializing Place Field Generator...")
    generator = PlaceFieldGenerator(
        track_length=100,
        field_width=15,
        peak_rate=20,
        dt=0.1,
        random_seed=42
    )
    print("✓ Generator initialized")
    print()
    
    # Generate dataset
    print("Generating dataset...")
    print("-" * 70)
    dataset = generator.generate_dataset(
        n_pairs=20,
        overlap_range=(0.3, 0.9)
    )
    print("-" * 70)
    print(f"✓ Dataset generated: {len(dataset['pattern_pairs'])} pattern pairs")
    print()
    
    # Save dataset
    output_file = output_dir / "spatial_patterns_dataset.json"
    print(f"Saving dataset to {output_file}...")
    with open(output_file, 'w') as f:
        json.dump(dataset, f, indent=2)
    
    file_size = output_file.stat().st_size / (1024 * 1024)  # MB
    print(f"✓ Dataset saved: {file_size:.2f} MB")
    print()
    
    # Create visualizations for representative patterns
    print("Creating visualizations...")
    print("-" * 70)
    
    # Low overlap example
    low_overlap_pair = dataset['pattern_pairs'][2]  # ~0.36 overlap
    print(f"Visualizing low overlap pair (overlap={low_overlap_pair['overlap']:.2f})...")
    generator.visualize_pattern_pair(
        low_overlap_pair['field1'],
        low_overlap_pair['field2'],
        low_overlap_pair['spike_patterns'],
        save_path=output_dir / "pattern_pair_low_overlap.png"
    )
    
    # Medium overlap example
    med_overlap_pair = dataset['pattern_pairs'][10]  # ~0.60 overlap
    print(f"Visualizing medium overlap pair (overlap={med_overlap_pair['overlap']:.2f})...")
    generator.visualize_pattern_pair(
        med_overlap_pair['field1'],
        med_overlap_pair['field2'],
        med_overlap_pair['spike_patterns'],
        save_path=output_dir / "pattern_pair_medium_overlap.png"
    )
    
    # High overlap example
    high_overlap_pair = dataset['pattern_pairs'][18]  # ~0.87 overlap
    print(f"Visualizing high overlap pair (overlap={high_overlap_pair['overlap']:.2f})...")
    generator.visualize_pattern_pair(
        high_overlap_pair['field1'],
        high_overlap_pair['field2'],
        high_overlap_pair['spike_patterns'],
        save_path=output_dir / "pattern_pair_high_overlap.png"
    )
    
    print("-" * 70)
    print("✓ Visualizations complete")
    print()
    
    # Summary
    print("="*70)
    print("GENERATION COMPLETE!")
    print("="*70)
    print()
    print("Generated files:")
    print(f"  • {output_file}")
    print(f"  • {output_dir / 'pattern_pair_low_overlap.png'}")
    print(f"  • {output_dir / 'pattern_pair_medium_overlap.png'}")
    print(f"  • {output_dir / 'pattern_pair_high_overlap.png'}")
    print()
    print("Dataset summary:")
    print(f"  • Number of pattern pairs: {len(dataset['pattern_pairs'])}")
    print(f"  • Overlap range: {dataset['parameters']['overlap_range']}")
    print(f"  • Track length: {dataset['parameters']['track_length']} cm")
    print(f"  • Field width: {dataset['parameters']['field_width']} cm")
    print()
    print("Next steps:")
    print("  1. Check the generated figures")
    print("  2. Verify the JSON dataset")
    print("  3. Proceed to Phase 2: Bayesian Decoder")
    print()
    print("Ready for Bayesian decoding analysis! 🚀")
    print()

if __name__ == "__main__":
    main()
