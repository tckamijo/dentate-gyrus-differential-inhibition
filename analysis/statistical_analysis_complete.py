#!/usr/bin/env python3
"""
Complete Statistical Analysis for Lateral Inhibition Pattern Selectivity
=========================================================================

This script performs comprehensive statistical analysis for all 174 conditions:
- 25 burst conditions (5 frequencies × 5 ISIs) × 6 inhibition strengths = 150
- 4 irregular conditions (10, 20, 30, 40 Hz) × 6 inhibition strengths = 24

Analysis includes:
1. Paired t-tests for each condition
2. Effect size calculation (Cohen's d)
3. Multiple comparison correction (Bonferroni and FDR)
4. Summary statistics tables
5. Visualization of significant differences

Author: Tadanobu Kamijo
Date: 2025-11-02
"""

import json
import numpy as np
from scipy import stats
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# セットアップ
plt.rcParams['font.size'] = 10
plt.rcParams['figure.dpi'] = 150
sns.set_style("whitegrid")

class StatisticalAnalyzer:
    """Complete statistical analysis for lateral inhibition effects"""
    
    def __init__(self, burst_file: str, irregular_file: str):
        """
        Initialize with data files
        
        Parameters:
        -----------
        burst_file : str
            Path to burst simulation results JSON
        irregular_file : str
            Path to irregular simulation results JSON
        """
        self.burst_data = self._load_json(burst_file)
        self.irregular_data = self._load_json(irregular_file)
        self.results = {
            'burst': {},
            'irregular': {},
            'comparison': {}
        }
        
    def _load_json(self, filepath: str) -> dict:
        """Load JSON file safely"""
        try:
            with open(filepath, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Data file not found: {filepath}")
        except json.JSONDecodeError:
            raise ValueError(f"Invalid JSON file: {filepath}")
    
    def analyze_burst_conditions(self) -> pd.DataFrame:
        """
        Analyze all burst conditions (25 patterns × 6 strengths = 150 tests)
        
        Returns:
        --------
        DataFrame with statistical results for each condition
        """
        print("Analyzing burst conditions...")
        results_list = []
        
        for condition_key, condition_data in self.burst_data.items():
            if 'parameter_sweep' not in condition_data:
                continue
                
            # Extract frequency and ISI from condition key
            # Format: "f{freq}Hz_ISI{isi}ms"
            parts = condition_key.split('_')
            freq = float(parts[0].replace('f', '').replace('Hz', ''))
            isi = float(parts[1].replace('ISI', '').replace('ms', ''))
            
            for strength_data in condition_data['parameter_sweep']:
                strength = strength_data['strength']
                
                # Get control and inhibited responses for all three measurements
                measurements = ['full_duration', 'peak_response', 'first_burst']
                
                for measurement in measurements:
                    control = np.array(strength_data['control'][measurement])
                    inhibited = np.array(strength_data['inhibited'][measurement])
                    
                    # Paired t-test
                    t_stat, p_value = stats.ttest_rel(control, inhibited)
                    
                    # Effect size (Cohen's d for paired samples)
                    diff = control - inhibited
                    cohens_d = np.mean(diff) / np.std(diff, ddof=1)
                    
                    # Inhibition percentage
                    mean_control = np.mean(control)
                    mean_inhibited = np.mean(inhibited)
                    inhibition_pct = ((mean_inhibited - mean_control) / mean_control) * 100
                    
                    # Store results
                    results_list.append({
                        'input_type': 'burst',
                        'frequency_Hz': freq,
                        'ISI_ms': isi,
                        'strength': strength,
                        'measurement': measurement,
                        'mean_control': mean_control,
                        'std_control': np.std(control, ddof=1),
                        'mean_inhibited': mean_inhibited,
                        'std_inhibited': np.std(inhibited, ddof=1),
                        'inhibition_pct': inhibition_pct,
                        't_statistic': t_stat,
                        'p_value': p_value,
                        'cohens_d': cohens_d,
                        'n_trials': len(control)
                    })
        
        df = pd.DataFrame(results_list)
        self.results['burst'] = df
        return df
    
    def analyze_irregular_conditions(self) -> pd.DataFrame:
        """
        Analyze all irregular conditions (4 frequencies × 6 strengths = 24 tests × 3 measurements)
        
        Returns:
        --------
        DataFrame with statistical results for each condition
        """
        print("Analyzing irregular conditions...")
        results_list = []
        
        for freq_key, freq_data in self.irregular_data.items():
            if 'parameter_sweep' not in freq_data:
                continue
            
            # Extract frequency from key (format: "10Hz", "20Hz", etc.)
            freq = float(freq_key.replace('Hz', ''))
            
            for strength_data in freq_data['parameter_sweep']:
                strength = strength_data['strength']
                
                measurements = ['full_duration', 'peak_response', 'first_burst']
                
                for measurement in measurements:
                    control = np.array(strength_data['control'][measurement])
                    inhibited = np.array(strength_data['inhibited'][measurement])
                    
                    # Paired t-test
                    t_stat, p_value = stats.ttest_rel(control, inhibited)
                    
                    # Effect size (Cohen's d)
                    diff = control - inhibited
                    cohens_d = np.mean(diff) / np.std(diff, ddof=1)
                    
                    # Inhibition percentage
                    mean_control = np.mean(control)
                    mean_inhibited = np.mean(inhibited)
                    inhibition_pct = ((mean_inhibited - mean_control) / mean_control) * 100
                    
                    results_list.append({
                        'input_type': 'irregular',
                        'frequency_Hz': freq,
                        'ISI_ms': np.nan,  # Not applicable for irregular
                        'strength': strength,
                        'measurement': measurement,
                        'mean_control': mean_control,
                        'std_control': np.std(control, ddof=1),
                        'mean_inhibited': mean_inhibited,
                        'std_inhibited': np.std(inhibited, ddof=1),
                        'inhibition_pct': inhibition_pct,
                        't_statistic': t_stat,
                        'p_value': p_value,
                        'cohens_d': cohens_d,
                        'n_trials': len(control)
                    })
        
        df = pd.DataFrame(results_list)
        self.results['irregular'] = df
        return df
    
    def apply_multiple_comparison_correction(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply Bonferroni and FDR corrections for multiple comparisons
        
        Parameters:
        -----------
        df : DataFrame
            Statistical results to correct
            
        Returns:
        --------
        DataFrame with corrected p-values added
        """
        n_tests = len(df)
        
        # Bonferroni correction
        df['p_bonferroni'] = df['p_value'] * n_tests
        df['p_bonferroni'] = df['p_bonferroni'].clip(upper=1.0)
        df['sig_bonferroni'] = df['p_bonferroni'] < 0.05
        
        # FDR correction (Benjamini-Hochberg)
        p_values = df['p_value'].values
        sorted_indices = np.argsort(p_values)
        sorted_p = p_values[sorted_indices]
        
        ranks = np.arange(1, n_tests + 1)
        fdr_threshold = (ranks / n_tests) * 0.05
        
        # Find largest i where p(i) <= (i/m)*alpha
        significant = sorted_p <= fdr_threshold
        if significant.any():
            max_significant_idx = np.where(significant)[0][-1]
            p_fdr = np.zeros(n_tests)
            p_fdr[sorted_indices] = sorted_p <= sorted_p[max_significant_idx]
        else:
            p_fdr = np.zeros(n_tests)
        
        df['sig_fdr'] = p_fdr.astype(bool)
        
        return df
    
    def compare_burst_vs_irregular(self, strength: float = 0.3) -> pd.DataFrame:
        """
        Compare burst vs irregular at specific inhibition strength
        
        Parameters:
        -----------
        strength : float
            Inhibition strength to compare (default: 0.3)
            
        Returns:
        --------
        DataFrame with comparison results
        """
        print(f"\nComparing burst vs irregular at strength = {strength}...")
        
        # Filter data for the specified strength
        burst_df = self.results['burst']
        irregular_df = self.results['irregular']
        
        burst_filtered = burst_df[burst_df['strength'] == strength]
        irregular_10hz = irregular_df[
            (irregular_df['strength'] == strength) & 
            (irregular_df['frequency_Hz'] == 10)
        ]
        
        comparison_results = []
        measurements = ['full_duration', 'peak_response', 'first_burst']
        
        for measurement in measurements:
            # Get burst data (average across all burst conditions)
            burst_data = burst_filtered[burst_filtered['measurement'] == measurement]
            burst_inhibition = burst_data['inhibition_pct'].mean()
            burst_cohens_d = burst_data['cohens_d'].mean()
            
            # Get irregular 10Hz data
            irreg_data = irregular_10hz[irregular_10hz['measurement'] == measurement]
            irreg_inhibition = irreg_data['inhibition_pct'].values[0]
            irreg_cohens_d = irreg_data['cohens_d'].values[0]
            
            # Selectivity ratio
            selectivity_ratio = abs(burst_inhibition / irreg_inhibition)
            
            comparison_results.append({
                'measurement': measurement,
                'burst_inhibition_pct': burst_inhibition,
                'burst_cohens_d': burst_cohens_d,
                'irregular_inhibition_pct': irreg_inhibition,
                'irregular_cohens_d': irreg_cohens_d,
                'selectivity_ratio': selectivity_ratio,
                'difference_pct': burst_inhibition - irreg_inhibition
            })
        
        df = pd.DataFrame(comparison_results)
        self.results['comparison'] = df
        return df
    
    def create_summary_tables(self, output_dir: str = "."):
        """
        Create comprehensive summary tables
        
        Parameters:
        -----------
        output_dir : str
            Directory to save tables (default: current directory)
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        print("\n" + "="*80)
        print("STATISTICAL SUMMARY TABLES")
        print("="*80)
        
        # Table 1: Overview of all conditions
        print("\n### Table 1: Overview of All Conditions ###\n")
        
        burst_df = self.results['burst']
        irregular_df = self.results['irregular']
        
        overview = pd.DataFrame({
            'Input Type': ['Burst', 'Irregular'],
            'N Conditions': [
                burst_df['frequency_Hz'].nunique() * burst_df['ISI_ms'].nunique(),
                irregular_df['frequency_Hz'].nunique()
            ],
            'N Strengths': [
                burst_df['strength'].nunique(),
                irregular_df['strength'].nunique()
            ],
            'N Measurements': [3, 3],
            'Total Tests': [len(burst_df), len(irregular_df)]
        })
        print(overview.to_string(index=False))
        overview.to_csv(output_path / "table1_overview.csv", index=False)
        
        # Table 2: Significance summary
        print("\n### Table 2: Significance Summary (α = 0.05) ###\n")
        
        sig_summary = pd.DataFrame({
            'Input Type': ['Burst', 'Irregular'],
            'Total Tests': [len(burst_df), len(irregular_df)],
            'Significant (uncorrected)': [
                (burst_df['p_value'] < 0.05).sum(),
                (irregular_df['p_value'] < 0.05).sum()
            ],
            'Significant (Bonferroni)': [
                burst_df['sig_bonferroni'].sum(),
                irregular_df['sig_bonferroni'].sum()
            ],
            'Significant (FDR)': [
                burst_df['sig_fdr'].sum(),
                irregular_df['sig_fdr'].sum()
            ]
        })
        sig_summary['% Significant (FDR)'] = (
            sig_summary['Significant (FDR)'] / sig_summary['Total Tests'] * 100
        ).round(1)
        
        print(sig_summary.to_string(index=False))
        sig_summary.to_csv(output_path / "table2_significance_summary.csv", index=False)
        
        # Table 3: Effect sizes summary
        print("\n### Table 3: Effect Sizes (Cohen's d) ###\n")
        
        effect_summary = []
        for input_type, df in [('Burst', burst_df), ('Irregular', irregular_df)]:
            for measurement in ['full_duration', 'peak_response', 'first_burst']:
                subset = df[df['measurement'] == measurement]
                effect_summary.append({
                    'Input Type': input_type,
                    'Measurement': measurement,
                    'Mean Cohen\'s d': subset['cohens_d'].mean(),
                    'Median Cohen\'s d': subset['cohens_d'].median(),
                    'Min Cohen\'s d': subset['cohens_d'].min(),
                    'Max Cohen\'s d': subset['cohens_d'].max(),
                    'Small (0.2-0.5)': ((subset['cohens_d'].abs() >= 0.2) & 
                                       (subset['cohens_d'].abs() < 0.5)).sum(),
                    'Medium (0.5-0.8)': ((subset['cohens_d'].abs() >= 0.5) & 
                                        (subset['cohens_d'].abs() < 0.8)).sum(),
                    'Large (≥0.8)': (subset['cohens_d'].abs() >= 0.8).sum()
                })
        
        effect_df = pd.DataFrame(effect_summary)
        print(effect_df.to_string(index=False))
        effect_df.to_csv(output_path / "table3_effect_sizes.csv", index=False)
        
        # Table 4: Strength = 0.3 detailed comparison
        print("\n### Table 4: Burst vs Irregular at Strength = 0.3 ###\n")
        
        if 'comparison' in self.results and len(self.results['comparison']) > 0:
            comp_df = self.results['comparison'].copy()
            comp_df.columns = ['Measurement', 'Burst Inhibition (%)', 'Burst Cohen\'s d',
                              'Irregular Inhibition (%)', 'Irregular Cohen\'s d',
                              'Selectivity Ratio', 'Difference (%)']
            print(comp_df.to_string(index=False))
            comp_df.to_csv(output_path / "table4_comparison_strength03.csv", index=False)
        
        print("\n" + "="*80)
        print("All tables saved to:", output_path.absolute())
        print("="*80)
    
    def visualize_results(self, output_dir: str = "."):
        """
        Create comprehensive visualizations
        
        Parameters:
        -----------
        output_dir : str
            Directory to save figures
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Figure 1: P-value distributions
        self._plot_pvalue_distributions(output_path)
        
        # Figure 2: Effect sizes
        self._plot_effect_sizes(output_path)
        
        # Figure 3: Inhibition heatmaps
        self._plot_inhibition_heatmaps(output_path)
        
        # Figure 4: Comparison at strength = 0.3
        self._plot_comparison(output_path)
        
        print(f"\nAll figures saved to: {output_path.absolute()}")
    
    def _plot_pvalue_distributions(self, output_path: Path):
        """Plot p-value distributions"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        for ax, (label, df) in zip(axes, [
            ('Burst', self.results['burst']),
            ('Irregular', self.results['irregular'])
        ]):
            # Histogram
            ax.hist(df['p_value'], bins=50, alpha=0.7, color='steelblue', edgecolor='black')
            ax.axvline(0.05, color='red', linestyle='--', linewidth=2, label='α = 0.05')
            ax.axvline(0.001, color='darkred', linestyle='--', linewidth=2, label='α = 0.001')
            
            ax.set_xlabel('P-value', fontsize=12)
            ax.set_ylabel('Frequency', fontsize=12)
            ax.set_title(f'{label} Conditions (N = {len(df)})', fontsize=13, fontweight='bold')
            ax.legend()
            ax.grid(alpha=0.3)
            
            # Add significance counts
            sig_05 = (df['p_value'] < 0.05).sum()
            sig_001 = (df['p_value'] < 0.001).sum()
            ax.text(0.98, 0.97, f'p < 0.05: {sig_05}\np < 0.001: {sig_001}',
                   transform=ax.transAxes, ha='right', va='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        plt.savefig(output_path / "figure_pvalue_distributions.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ P-value distributions saved")
    
    def _plot_effect_sizes(self, output_path: Path):
        """Plot effect sizes comparison"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        measurements = ['full_duration', 'peak_response', 'first_burst']
        titles = ['Full Duration', 'Peak Response', 'First Burst']
        
        for ax, measurement, title in zip(axes, measurements, titles):
            burst_data = self.results['burst'][
                self.results['burst']['measurement'] == measurement
            ]['cohens_d'].abs()
            
            irregular_data = self.results['irregular'][
                self.results['irregular']['measurement'] == measurement
            ]['cohens_d'].abs()
            
            positions = [1, 2]
            box_data = [burst_data, irregular_data]
            
            bp = ax.boxplot(box_data, positions=positions, widths=0.6,
                          patch_artist=True, showfliers=False)
            
            # Color boxes
            colors = ['lightcoral', 'lightblue']
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
            
            # Add individual points
            for pos, data, color in zip(positions, box_data, colors):
                y = data
                x = np.random.normal(pos, 0.04, size=len(y))
                ax.scatter(x, y, alpha=0.3, s=10, color=color)
            
            # Effect size thresholds
            ax.axhline(0.2, color='gray', linestyle=':', alpha=0.5, label='Small (0.2)')
            ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5, label='Medium (0.5)')
            ax.axhline(0.8, color='gray', linestyle='-', alpha=0.5, label='Large (0.8)')
            
            ax.set_xticks(positions)
            ax.set_xticklabels(['Burst', 'Irregular'])
            ax.set_ylabel("Cohen's d (absolute)", fontsize=11)
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.grid(alpha=0.3, axis='y')
            
            if ax == axes[0]:
                ax.legend(fontsize=8)
        
        plt.tight_layout()
        plt.savefig(output_path / "figure_effect_sizes.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Effect sizes saved")
    
    def _plot_inhibition_heatmaps(self, output_path: Path):
        """Plot inhibition percentage heatmaps"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        measurements = ['full_duration', 'peak_response', 'first_burst']
        titles = ['Full Duration', 'Peak Response', 'First Burst']
        
        # Burst heatmaps
        burst_df = self.results['burst']
        for ax, measurement, title in zip(axes[0], measurements, titles):
            # Create pivot table
            pivot_data = []
            for strength in sorted(burst_df['strength'].unique()):
                subset = burst_df[
                    (burst_df['strength'] == strength) &
                    (burst_df['measurement'] == measurement)
                ]
                # Average across all burst patterns for each strength
                avg_inhibition = subset.groupby('frequency_Hz')['inhibition_pct'].mean()
                pivot_data.append(avg_inhibition.values)
            
            pivot_df = pd.DataFrame(
                pivot_data,
                index=sorted(burst_df['strength'].unique()),
                columns=sorted(burst_df['frequency_Hz'].unique())
            )
            
            sns.heatmap(pivot_df, annot=True, fmt='.1f', cmap='RdYlBu_r',
                       center=0, vmin=-30, vmax=0, ax=ax, cbar_kws={'label': 'Inhibition (%)'})
            ax.set_title(f'Burst - {title}', fontsize=12, fontweight='bold')
            ax.set_xlabel('Frequency (Hz)')
            ax.set_ylabel('Inhibition Strength')
        
        # Irregular heatmaps
        irregular_df = self.results['irregular']
        for ax, measurement, title in zip(axes[1], measurements, titles):
            pivot_df = irregular_df[irregular_df['measurement'] == measurement].pivot(
                index='strength', columns='frequency_Hz', values='inhibition_pct'
            )
            
            sns.heatmap(pivot_df, annot=True, fmt='.1f', cmap='RdYlBu_r',
                       center=0, vmin=-30, vmax=0, ax=ax, cbar_kws={'label': 'Inhibition (%)'})
            ax.set_title(f'Irregular - {title}', fontsize=12, fontweight='bold')
            ax.set_xlabel('Frequency (Hz)')
            ax.set_ylabel('Inhibition Strength')
        
        plt.tight_layout()
        plt.savefig(output_path / "figure_inhibition_heatmaps.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Inhibition heatmaps saved")
    
    def _plot_comparison(self, output_path: Path):
        """Plot burst vs irregular comparison"""
        if 'comparison' not in self.results or len(self.results['comparison']) == 0:
            return
        
        comp_df = self.results['comparison']
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Panel A: Inhibition percentages
        ax = axes[0]
        x = np.arange(len(comp_df))
        width = 0.35
        
        ax.bar(x - width/2, comp_df['burst_inhibition_pct'], width,
              label='Burst', color='lightcoral', edgecolor='black')
        ax.bar(x + width/2, comp_df['irregular_inhibition_pct'], width,
              label='Irregular (10Hz)', color='lightblue', edgecolor='black')
        
        ax.set_xlabel('Measurement Method', fontsize=12)
        ax.set_ylabel('Inhibition (%)', fontsize=12)
        ax.set_title('A. Inhibition Comparison (Strength = 0.3)', fontsize=13, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(['Full Duration', 'Peak Response', 'First Burst'], rotation=15)
        ax.legend()
        ax.grid(alpha=0.3, axis='y')
        ax.axhline(0, color='black', linewidth=0.8)
        
        # Panel B: Selectivity ratios
        ax = axes[1]
        bars = ax.bar(x, comp_df['selectivity_ratio'], color='mediumseagreen',
                     edgecolor='black', alpha=0.7)
        
        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, comp_df['selectivity_ratio'])):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.1f}x', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        ax.set_xlabel('Measurement Method', fontsize=12)
        ax.set_ylabel('Selectivity Ratio\n(Burst / Irregular)', fontsize=12)
        ax.set_title('B. Pattern Selectivity', fontsize=13, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(['Full Duration', 'Peak Response', 'First Burst'], rotation=15)
        ax.grid(alpha=0.3, axis='y')
        ax.axhline(1, color='red', linestyle='--', linewidth=2, label='No selectivity')
        ax.legend()
        
        plt.tight_layout()
        plt.savefig(output_path / "figure_comparison_strength03.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Comparison figure saved")
    
    def run_complete_analysis(self, output_dir: str = "."):
        """
        Run the complete analysis pipeline
        
        Parameters:
        -----------
        output_dir : str
            Directory to save all outputs
        """
        print("\n" + "="*80)
        print("COMPLETE STATISTICAL ANALYSIS")
        print("="*80 + "\n")
        
        # Step 1: Analyze burst conditions
        burst_df = self.analyze_burst_conditions()
        print(f"✓ Analyzed {len(burst_df)} burst condition tests")
        
        # Step 2: Analyze irregular conditions
        irregular_df = self.analyze_irregular_conditions()
        print(f"✓ Analyzed {len(irregular_df)} irregular condition tests")
        
        # Step 3: Apply multiple comparison corrections
        self.results['burst'] = self.apply_multiple_comparison_correction(burst_df)
        self.results['irregular'] = self.apply_multiple_comparison_correction(irregular_df)
        print("✓ Applied multiple comparison corrections")
        
        # Step 4: Compare burst vs irregular
        comp_df = self.compare_burst_vs_irregular(strength=0.3)
        print(f"✓ Completed burst vs irregular comparison")
        
        # Step 5: Create summary tables
        self.create_summary_tables(output_dir)
        
        # Step 6: Create visualizations
        print("\nCreating visualizations...")
        self.visualize_results(output_dir)
        
        # Step 7: Save detailed results
        output_path = Path(output_dir)
        self.results['burst'].to_csv(output_path / "detailed_results_burst.csv", index=False)
        self.results['irregular'].to_csv(output_path / "detailed_results_irregular.csv", index=False)
        
        print("\n" + "="*80)
        print("ANALYSIS COMPLETE!")
        print("="*80)
        print(f"\nAll outputs saved to: {output_path.absolute()}")
        print("\nGenerated files:")
        print("  - table1_overview.csv")
        print("  - table2_significance_summary.csv")
        print("  - table3_effect_sizes.csv")
        print("  - table4_comparison_strength03.csv")
        print("  - detailed_results_burst.csv")
        print("  - detailed_results_irregular.csv")
        print("  - figure_pvalue_distributions.png")
        print("  - figure_effect_sizes.png")
        print("  - figure_inhibition_heatmaps.png")
        print("  - figure_comparison_strength03.png")


def main():
    """Main execution function"""
    import sys
    
    # Check command line arguments
    if len(sys.argv) < 3:
        print("Usage: python statistical_analysis_complete.py <burst_file> <irregular_file> [output_dir]")
        print("\nExample:")
        print("  python statistical_analysis_complete.py \\")
        print("    burst_parameter_sweep_20251102_143008.json \\")
        print("    irregular_parameter_sweep_20251102_143008.json \\")
        print("    statistical_results")
        sys.exit(1)
    
    burst_file = sys.argv[1]
    irregular_file = sys.argv[2]
    output_dir = sys.argv[3] if len(sys.argv) > 3 else "statistical_results"
    
    # Create analyzer and run
    analyzer = StatisticalAnalyzer(burst_file, irregular_file)
    analyzer.run_complete_analysis(output_dir)


if __name__ == "__main__":
    main()
