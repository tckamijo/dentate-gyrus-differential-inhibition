#!/usr/bin/env python3
"""
Figure 6: Differential Lateral Inhibition Enhances Pattern Separation
======================================================================

Creates publication-quality 6-panel figure showing:
- Panel A: Inhibition schemes comparison
- Panel B: Response suppression validation
- Panel C: Pattern Separation Index results
- Panel D: Effect sizes and statistics
- Panel E: Mechanism schematic
- Panel F: Pattern strength dependency

Author: Chuyo
Date: 2025-11-04
Target: Cognitive Neurodynamics
Quality: 300 DPI, publication-ready
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
from matplotlib.gridspec import GridSpec
import seaborn as sns
from scipy import stats
from pathlib import Path

# Set publication style
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 8
plt.rcParams['axes.labelsize'] = 9
plt.rcParams['axes.titlesize'] = 10
plt.rcParams['xtick.labelsize'] = 8
plt.rcParams['ytick.labelsize'] = 8
plt.rcParams['legend.fontsize'] = 7
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

# Color scheme
COLORS = {
    'burst': '#E74C3C',      # Red for burst
    'irregular': '#3498DB',  # Blue for irregular
    'control': '#95A5A6',    # Gray for control
    'inhibition': '#2ECC71', # Green for inhibition
    'v13': '#BDC3C7',        # Light gray for V1.3
    'v20c': '#2ECC71',       # Green for V2.0-C
    'v20b': '#F39C12',       # Orange for V2.0-B
    'v30w': '#9B59B6',       # Purple for V3.0-W
    'significant': '#27AE60',
    'ns': '#95A5A6'
}


class Figure6Creator:
    """Create complete Figure 6 with all panels."""
    
    def __init__(self, data_dir='./'):
        """
        Initialize with data directory.
        
        Parameters
        ----------
        data_dir : str
            Directory containing result JSON files
        """
        self.data_dir = Path(data_dir)
        self.results = {}
        self.load_all_results()
        
    def load_all_results(self):
        """Load all version results."""
        file_mapping = {
            'v13': 'bayesian_analysis_20251104_112433.json',
            'v20c': 'differential_inhibition_results_20251104_121624.json',
            'v20b': 'differential_inhibition_results_20251104_142843.json',
            'v30w': 'differential_inhibition_results_20251104_150947.json'
        }
        
        for version, filename in file_mapping.items():
            filepath = self.data_dir / filename
            if filepath.exists():
                with open(filepath, 'r') as f:
                    self.results[version] = json.load(f)
                print(f"✓ Loaded {version}: {filename}")
            else:
                print(f"⚠ Not found: {filename}")
    
    def create_complete_figure(self):
        """Create complete 6-panel figure."""
        # Create figure with custom layout
        fig = plt.figure(figsize=(11, 8))
        gs = GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.4,
                     left=0.08, right=0.98, top=0.95, bottom=0.06)
        
        # Panel positions
        ax_a = fig.add_subplot(gs[0, 0])      # Inhibition schemes
        ax_b = fig.add_subplot(gs[0, 1])      # Response suppression
        ax_c = fig.add_subplot(gs[0, 2])      # PSI results
        ax_d = fig.add_subplot(gs[1, :2])     # Effect sizes (wide)
        ax_e = fig.add_subplot(gs[1, 2])      # Mechanism
        ax_f = fig.add_subplot(gs[2, :])      # Pattern strength (full width)
        
        # Create each panel
        self.plot_panel_a(ax_a)
        self.plot_panel_b(ax_b)
        self.plot_panel_c(ax_c)
        self.plot_panel_d(ax_d)
        self.plot_panel_e(ax_e)
        self.plot_panel_f(ax_f)
        
        # Add panel labels
        for ax, label in zip([ax_a, ax_b, ax_c, ax_d, ax_e, ax_f],
                            ['A', 'B', 'C', 'D', 'E', 'F']):
            ax.text(-0.15, 1.1, label, transform=ax.transAxes,
                   fontsize=14, fontweight='bold', va='top')
        
        return fig
    
    def plot_panel_a(self, ax):
        """Panel A: Inhibition Schemes Comparison."""
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis('off')
        ax.set_title('Inhibition Schemes', fontweight='bold', pad=10)
        
        # V1.3: Uniform 30%
        y_pos = 7
        ax.add_patch(FancyBboxPatch((0.5, y_pos), 4, 1.5,
                                   boxstyle="round,pad=0.1",
                                   facecolor=COLORS['v13'], 
                                   edgecolor='black', linewidth=1.5))
        ax.text(2.5, y_pos+0.75, 'V1.3 Uniform', ha='center', va='center',
               fontweight='bold', fontsize=9)
        ax.text(2.5, y_pos+0.25, 'Burst: 30%\nIrreg: 30%', ha='center', 
               va='center', fontsize=7)
        ax.text(7, y_pos+0.75, '→ No improvement', ha='left', va='center',
               fontsize=7, style='italic', color='gray')
        
        # V2.0-C: Differential 40%/20%
        y_pos = 4.5
        ax.add_patch(FancyBboxPatch((0.5, y_pos), 4, 1.5,
                                   boxstyle="round,pad=0.1",
                                   facecolor=COLORS['v20c'], 
                                   edgecolor='black', linewidth=2))
        ax.text(2.5, y_pos+0.75, 'V2.0 Differential', ha='center', va='center',
               fontweight='bold', fontsize=9)
        ax.text(2.5, y_pos+0.25, 'Burst: 40%\nIrreg: 20%', ha='center', 
               va='center', fontsize=7)
        ax.text(7, y_pos+0.75, '→ PSI +11.6%', ha='left', va='center',
               fontsize=7, fontweight='bold', color=COLORS['significant'])
        ax.text(7, y_pos+0.25, 'p = 0.0013 ***', ha='left', va='center',
               fontsize=7, fontweight='bold', color=COLORS['significant'])
        
        # Mechanism arrow
        ax.add_patch(FancyBboxPatch((0.5, 1.8), 4, 1.2,
                                   boxstyle="round,pad=0.1",
                                   facecolor='white', 
                                   edgecolor='black', linewidth=1,
                                   linestyle='--', alpha=0.5))
        ax.text(2.5, 2.4, 'Frequency-dependent', ha='center', va='center',
               fontsize=7, style='italic')
        ax.text(2.5, 1.95, 'temporal summation', ha='center', va='center',
               fontsize=7, style='italic')
    
    def plot_panel_b(self, ax):
        """Panel B: Response Suppression Validation."""
        ax.set_title('Response Suppression', fontweight='bold', pad=10)
        
        if 'v20c' not in self.results:
            ax.text(0.5, 0.5, 'Data not available', ha='center', va='center',
                   transform=ax.transAxes)
            return
        
        # Extract suppression data
        stats = self.results['v20c'].get('differential_stats', {})
        burst_supp = stats.get('burst_suppression', {}).get('mean', 0) * 100
        burst_std = stats.get('burst_suppression', {}).get('std', 0) * 100
        irreg_supp = stats.get('irregular_suppression', {}).get('mean', 0) * 100
        irreg_std = stats.get('irregular_suppression', {}).get('std', 0) * 100
        
        # Bar positions
        x = np.array([0, 1])
        values = np.array([burst_supp, irreg_supp])
        errors = np.array([burst_std, irreg_std])
        
        # Create bars
        bars = ax.bar(x, values, width=0.6, 
                     color=[COLORS['burst'], COLORS['irregular']],
                     edgecolor='black', linewidth=1.5, alpha=0.8)
        ax.errorbar(x, values, yerr=errors, fmt='none', 
                   ecolor='black', capsize=4, capthick=1.5)
        
        # Target lines
        ax.axhline(-40, color=COLORS['burst'], linestyle='--', 
                  linewidth=2, alpha=0.7, label='Target: -40%')
        ax.axhline(-20, color=COLORS['irregular'], linestyle='--', 
                  linewidth=2, alpha=0.7, label='Target: -20%')
        
        # Labels
        ax.set_xticks(x)
        ax.set_xticklabels(['Burst\n(50 Hz)', 'Irregular\n(10 Hz)'])
        ax.set_ylabel('Response Suppression (%)')
        ax.set_ylim(-50, 0)
        ax.axhline(0, color='black', linewidth=0.5)
        ax.legend(loc='lower right', fontsize=6)
        ax.grid(axis='y', alpha=0.3, linestyle=':')
        
        # Add achieved values
        for i, (val, err) in enumerate(zip(values, errors)):
            ax.text(i, val-5, f'{val:.1f}±{err:.1f}%', 
                   ha='center', va='top', fontsize=7, fontweight='bold')
    
    def plot_panel_c(self, ax):
        """Panel C: Pattern Separation Index Results."""
        ax.set_title('Pattern Separation Enhancement', fontweight='bold', pad=10)
        
        if 'v20c' not in self.results:
            ax.text(0.5, 0.5, 'Data not available', ha='center', va='center',
                   transform=ax.transAxes)
            return
        
        # Extract PSI data (Burst input)
        burst_stats = self.results['v20c'].get('burst_input', {})
        ctrl_psi = burst_stats.get('control_psi', {})
        inhib_psi = burst_stats.get('inhibition_psi', {})
        
        ctrl_mean = ctrl_psi.get('mean', 0)
        ctrl_std = ctrl_psi.get('std', 0)
        inhib_mean = inhib_psi.get('mean', 0)
        inhib_std = inhib_psi.get('std', 0)
        
        # Bar positions
        x = np.array([0, 1])
        values = np.array([ctrl_mean, inhib_mean])
        errors = np.array([ctrl_std, inhib_std])
        
        # Create bars
        bars = ax.bar(x, values, width=0.6,
                     color=[COLORS['control'], COLORS['inhibition']],
                     edgecolor='black', linewidth=1.5, alpha=0.8)
        ax.errorbar(x, values, yerr=errors, fmt='none',
                   ecolor='black', capsize=4, capthick=1.5)
        
        # Statistical annotation
        pval = burst_stats.get('psi_comparison', {}).get('p_value', 1.0)
        y_max = max(values + errors) * 1.1
        ax.plot([0, 1], [y_max, y_max], 'k-', linewidth=1.5)
        significance = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else 'n.s.'
        ax.text(0.5, y_max, f'{significance}\np = {pval:.4f}',
               ha='center', va='bottom', fontsize=8, fontweight='bold',
               color=COLORS['significant'] if pval < 0.05 else COLORS['ns'])
        
        # Labels
        ax.set_xticks(x)
        ax.set_xticklabels(['Control', 'Differential\nInhibition'])
        ax.set_ylabel('Pattern Separation Index')
        
        # Set y-axis limits with minimum range to avoid singular transformation
        y_max_safe = max(y_max * 1.15, 0.1)  # Ensure minimum range
        ax.set_ylim(0, y_max_safe)
        ax.grid(axis='y', alpha=0.3, linestyle=':')
        
        # Add improvement percentage (if control mean is not zero)
        if ctrl_mean > 0:
            improvement = ((inhib_mean - ctrl_mean) / ctrl_mean) * 100
            ax.text(0.5, values[1] + errors[1] + 0.3, f'+{improvement:.1f}%',
                   ha='center', va='bottom', fontsize=9, fontweight='bold',
                   color=COLORS['significant'],
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                            edgecolor=COLORS['significant'], linewidth=1.5))
        else:
            # If control mean is zero, show absolute difference
            diff = inhib_mean - ctrl_mean
            ax.text(0.5, values[1] + errors[1] + 0.3, f'Δ={diff:.2f}',
                   ha='center', va='bottom', fontsize=9, fontweight='bold',
                   color=COLORS['significant'],
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                            edgecolor=COLORS['significant'], linewidth=1.5))
    
    def plot_panel_d(self, ax):
        """Panel D: Effect Sizes and Statistics (Forest Plot)."""
        ax.set_title('Effect Sizes Across Versions', fontweight='bold', pad=10)
        
        # Compile effect sizes
        versions_data = []
        
        # V1.3
        if 'v13' in self.results:
            burst = self.results['v13'].get('burst_input', {})
            psi_comp = burst.get('psi_comparison', {})
            versions_data.append({
                'version': 'V1.3\nUniform 30%',
                'cohens_d': psi_comp.get('cohens_d', 0),
                'ci_lower': psi_comp.get('ci_lower', 0),
                'ci_upper': psi_comp.get('ci_upper', 0),
                'p_value': psi_comp.get('p_value', 1.0),
                'color': COLORS['v13']
            })
        
        # V2.0-C
        if 'v20c' in self.results:
            burst = self.results['v20c'].get('burst_input', {})
            psi_comp = burst.get('psi_comparison', {})
            versions_data.append({
                'version': 'V2.0-C\nDifferential\nContinuous',
                'cohens_d': psi_comp.get('cohens_d', 0),
                'ci_lower': psi_comp.get('ci_lower', 0),
                'ci_upper': psi_comp.get('ci_upper', 0),
                'p_value': psi_comp.get('p_value', 1.0),
                'color': COLORS['v20c']
            })
        
        # V2.0-B
        if 'v20b' in self.results:
            burst = self.results['v20b'].get('burst_input', {})
            psi_comp = burst.get('psi_comparison', {})
            versions_data.append({
                'version': 'V2.0-B\nDifferential\nBinary',
                'cohens_d': psi_comp.get('cohens_d', 0),
                'ci_lower': psi_comp.get('ci_lower', 0),
                'ci_upper': psi_comp.get('ci_upper', 0),
                'p_value': psi_comp.get('p_value', 1.0),
                'color': COLORS['v20b']
            })
        
        # V3.0-W
        if 'v30w' in self.results:
            burst = self.results['v30w'].get('burst_input', {})
            psi_comp = burst.get('psi_comparison', {})
            versions_data.append({
                'version': 'V3.0-W\nDifferential\nWeighted',
                'cohens_d': psi_comp.get('cohens_d', 0),
                'ci_lower': psi_comp.get('ci_lower', 0),
                'ci_upper': psi_comp.get('ci_upper', 0),
                'p_value': psi_comp.get('p_value', 1.0),
                'color': COLORS['v30w']
            })
        
        if not versions_data:
            ax.text(0.5, 0.5, 'Data not available', ha='center', va='center',
                   transform=ax.transAxes)
            return
        
        # Create forest plot
        y_positions = np.arange(len(versions_data))
        
        for i, data in enumerate(versions_data[::-1]):  # Reverse to show V1.3 at top
            d = data['cohens_d']
            ci_low = d - data['ci_lower']
            ci_high = data['ci_upper'] - d
            
            # Determine significance
            is_sig = data['p_value'] < 0.05
            marker_color = COLORS['significant'] if is_sig else COLORS['ns']
            marker_size = 100 if is_sig else 60
            
            # Plot point and CI
            ax.errorbar(d, i, xerr=[[ci_low], [ci_high]], 
                       fmt='o', markersize=marker_size**0.5,
                       color=marker_color, ecolor=marker_color,
                       capsize=5, capthick=2, linewidth=2)
            
            # Add effect size text
            ax.text(d + 0.15, i, f'd = {d:.3f}', va='center',
                   fontsize=7, fontweight='bold' if is_sig else 'normal')
            
            # Add p-value
            p_text = f'p = {data["p_value"]:.4f}' if data["p_value"] >= 0.001 else 'p < 0.001'
            ax.text(-0.5, i, p_text, va='center', ha='right', fontsize=6,
                   color=COLORS['significant'] if is_sig else COLORS['ns'])
        
        # Reference line at 0
        ax.axvline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        
        # Effect size thresholds
        ax.axvline(0.2, color='gray', linestyle=':', linewidth=1, alpha=0.3)
        ax.axvline(0.5, color='gray', linestyle=':', linewidth=1, alpha=0.3)
        ax.axvline(0.8, color='gray', linestyle=':', linewidth=1, alpha=0.3)
        ax.text(0.2, -0.6, 'Small', ha='center', fontsize=6, color='gray')
        ax.text(0.5, -0.6, 'Medium', ha='center', fontsize=6, color='gray')
        ax.text(0.8, -0.6, 'Large', ha='center', fontsize=6, color='gray')
        
        # Labels
        ax.set_yticks(y_positions)
        ax.set_yticklabels([d['version'] for d in versions_data[::-1]])
        ax.set_xlabel("Cohen's d (Effect Size)")
        ax.set_xlim(-0.6, 1.2)
        ax.grid(axis='x', alpha=0.3, linestyle=':')
    
    def plot_panel_e(self, ax):
        """Panel E: Mechanism Schematic."""
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis('off')
        ax.set_title('Temporal Summation Mechanism', fontweight='bold', pad=10)
        
        # Burst pathway (top)
        y_top = 7
        
        # Input spikes
        for i, x_pos in enumerate([0.5, 1.0, 1.5, 2.0, 2.5]):
            ax.plot([x_pos, x_pos], [y_top-0.1, y_top+0.3], 
                   color=COLORS['burst'], linewidth=2)
        ax.text(1.5, y_top+0.6, 'Burst (50 Hz)', ha='center', fontsize=8,
               fontweight='bold', color=COLORS['burst'])
        
        # Arrow
        ax.annotate('', xy=(5, y_top), xytext=(3.5, y_top),
                   arrowprops=dict(arrowstyle='->', lw=2, color='black'))
        
        # IPSP summation (strong)
        x_ipsp = np.linspace(5.5, 8.5, 100)
        y_ipsp = -1.5 * np.exp(-(x_ipsp-5.5)/0.8) + y_top
        ax.plot(x_ipsp, y_ipsp, color=COLORS['burst'], linewidth=3)
        ax.fill_between(x_ipsp, y_ipsp, y_top, alpha=0.3, color=COLORS['burst'])
        ax.text(7, y_top-0.8, 'Strong\nSummation', ha='center', fontsize=7,
               fontweight='bold', color=COLORS['burst'])
        ax.text(9, y_top, '→ 40%\nInhibition', ha='left', va='center',
               fontsize=7, fontweight='bold', color=COLORS['burst'])
        
        # Irregular pathway (bottom)
        y_bot = 3
        
        # Input spikes (sparse)
        for i, x_pos in enumerate([0.5, 1.5, 2.8, 4.2]):
            ax.plot([x_pos, x_pos], [y_bot-0.1, y_bot+0.3],
                   color=COLORS['irregular'], linewidth=2)
        ax.text(2, y_bot+0.6, 'Irregular (10 Hz)', ha='center', fontsize=8,
               fontweight='bold', color=COLORS['irregular'])
        
        # Arrow
        ax.annotate('', xy=(5, y_bot), xytext=(4.8, y_bot),
                   arrowprops=dict(arrowstyle='->', lw=2, color='black'))
        
        # IPSP summation (weak)
        y_ipsp2 = -0.6 * np.exp(-(x_ipsp-5.5)/0.8) + y_bot
        ax.plot(x_ipsp, y_ipsp2, color=COLORS['irregular'], linewidth=3)
        ax.fill_between(x_ipsp, y_ipsp2, y_bot, alpha=0.3, color=COLORS['irregular'])
        ax.text(7, y_bot-0.4, 'Weak\nSummation', ha='center', fontsize=7,
               fontweight='bold', color=COLORS['irregular'])
        ax.text(9, y_bot, '→ 20%\nInhibition', ha='left', va='center',
               fontsize=7, fontweight='bold', color=COLORS['irregular'])
        
        # Result box
        ax.add_patch(FancyBboxPatch((2, 0.3), 6, 1.2,
                                   boxstyle="round,pad=0.15",
                                   facecolor='lightyellow',
                                   edgecolor='black', linewidth=2))
        ax.text(5, 0.9, 'Differential inhibition amplifies', ha='center',
               fontsize=8, fontweight='bold')
        ax.text(5, 0.5, 'relative pattern differences', ha='center',
               fontsize=8, fontweight='bold')
    
    def plot_panel_f(self, ax):
        """Panel F: Pattern Strength Dependency."""
        ax.set_title('Pattern Strength and PSI Improvement', fontweight='bold', pad=10)
        
        # Compile data from all versions
        data_points = []
        
        for version_key, version_name, color in [
            ('v13', 'V1.3', COLORS['v13']),
            ('v20c', 'V2.0-C', COLORS['v20c']),
            ('v20b', 'V2.0-B', COLORS['v20b']),
            ('v30w', 'V3.0-W', COLORS['v30w'])
        ]:
            if version_key not in self.results:
                continue
                
            burst = self.results[version_key].get('burst_input', {})
            ctrl_psi = burst.get('control_psi', {}).get('mean', 0)
            inhib_psi = burst.get('inhibition_psi', {}).get('mean', 0)
            psi_improvement = inhib_psi - ctrl_psi
            
            # Estimate pattern strength from control PSI
            pattern_strength = ctrl_psi
            
            # Get p-value for marker style
            p_value = burst.get('psi_comparison', {}).get('p_value', 1.0)
            is_sig = p_value < 0.05
            
            data_points.append({
                'version': version_name,
                'pattern_strength': pattern_strength,
                'psi_improvement': psi_improvement,
                'color': color,
                'significant': is_sig,
                'p_value': p_value
            })
        
        if not data_points:
            ax.text(0.5, 0.5, 'Data not available', ha='center', va='center',
                   transform=ax.transAxes)
            return
        
        # Plot points
        for data in data_points:
            marker = 'o' if data['significant'] else '^'
            markersize = 12 if data['significant'] else 8
            alpha = 1.0 if data['significant'] else 0.6
            
            ax.scatter(data['pattern_strength'], data['psi_improvement'],
                      s=markersize**2, marker=marker, color=data['color'],
                      edgecolor='black', linewidth=1.5, alpha=alpha, zorder=3)
            
            # Add version label
            offset_y = 0.15 if data['psi_improvement'] > 0 else -0.15
            ax.text(data['pattern_strength'], data['psi_improvement'] + offset_y,
                   data['version'], ha='center', fontsize=7, fontweight='bold')
        
        # Reference line at 0
        ax.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        
        # Optimal range indication (rough estimate)
        if any(d['pattern_strength'] > 1 for d in data_points):
            ax.axvspan(1, 10, alpha=0.1, color='green', label='Optimal range?')
        
        # Labels
        ax.set_xlabel('Pattern Strength (Control PSI)')
        ax.set_ylabel('PSI Improvement')
        ax.grid(True, alpha=0.3, linestyle=':')
        
        # Legend
        legend_elements = [
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
                      markersize=8, label='Significant (p < 0.05)',
                      markeredgecolor='black', markeredgewidth=1.5),
            plt.Line2D([0], [0], marker='^', color='w', markerfacecolor='gray',
                      markersize=8, label='Not significant',
                      markeredgecolor='black', markeredgewidth=1.5, alpha=0.6)
        ]
        ax.legend(handles=legend_elements, loc='best', fontsize=6)
        
        # Add interpretation text
        ax.text(0.02, 0.98, 
               'Strong baseline patterns\nshow PSI improvement',
               transform=ax.transAxes, va='top', ha='left',
               fontsize=7, style='italic',
               bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                        edgecolor='gray', alpha=0.8))
    
    def save_figure(self, filename='Figure6_Differential_Inhibition.tiff'):
        """Save figure in TIFF and PNG formats."""
        fig = self.create_complete_figure()
        
        # Save as high-res TIFF (journal submission)
        tiff_path = Path(filename)
        fig.savefig(tiff_path, dpi=600, bbox_inches='tight',
                   format='tiff', transparent=False)
        print(f"✓ Saved: {tiff_path}")
        
        # Save as PNG (for preview)
        png_path = tiff_path.with_suffix('.png')
        fig.savefig(png_path, dpi=300, bbox_inches='tight',
                   format='png', transparent=False)
        print(f"✓ Saved: {png_path}")
        
        plt.close(fig)
        
        return tiff_path, png_path
    
    def create_supplementary_stats_table(self):
        """Create supplementary statistics table."""
        print("\n" + "="*80)
        print("SUPPLEMENTARY TABLE: Statistical Summary")
        print("="*80)
        
        table_data = []
        
        for version_key, version_name in [
            ('v13', 'V1.3 Uniform'),
            ('v20c', 'V2.0-C Differential Continuous'),
            ('v20b', 'V2.0-B Differential Binary'),
            ('v30w', 'V3.0-W Differential Weighted')
        ]:
            if version_key not in self.results:
                continue
            
            burst = self.results[version_key].get('burst_input', {})
            
            ctrl_psi = burst.get('control_psi', {})
            inhib_psi = burst.get('inhibition_psi', {})
            comparison = burst.get('psi_comparison', {})
            
            row = {
                'Version': version_name,
                'Control PSI': f"{ctrl_psi.get('mean', 0):.3f} ± {ctrl_psi.get('std', 0):.3f}",
                'Inhibition PSI': f"{inhib_psi.get('mean', 0):.3f} ± {inhib_psi.get('std', 0):.3f}",
                'Difference': f"{comparison.get('mean_diff', 0):.3f}",
                '95% CI': f"[{comparison.get('ci_lower', 0):.3f}, {comparison.get('ci_upper', 0):.3f}]",
                't-statistic': f"{comparison.get('t_statistic', 0):.3f}",
                'p-value': f"{comparison.get('p_value', 1.0):.6f}",
                "Cohen's d": f"{comparison.get('cohens_d', 0):.3f}",
                'Significance': '***' if comparison.get('p_value', 1) < 0.001 else 
                               '**' if comparison.get('p_value', 1) < 0.01 else
                               '*' if comparison.get('p_value', 1) < 0.05 else 'n.s.'
            }
            table_data.append(row)
        
        # Print table
        if table_data:
            headers = list(table_data[0].keys())
            
            # Print header
            print("\n" + "-"*80)
            for header in headers:
                print(f"{header:20s}", end=" | ")
            print("\n" + "-"*80)
            
            # Print rows
            for row in table_data:
                for header in headers:
                    print(f"{row[header]:20s}", end=" | ")
                print()
            
            print("-"*80)
            print("\n*** p < 0.001; ** p < 0.01; * p < 0.05; n.s. not significant")
        
        return table_data


def main():
    """Main execution function."""
    print("="*80)
    print("Figure 6 Creator: Differential Lateral Inhibition")
    print("="*80)
    print()
    
    # Create figure creator
    creator = Figure6Creator(data_dir='./')
    
    # Create and save figure
    print("\nCreating Figure 6...")
    tiff_path, png_path = creator.save_figure(
        filename='Figure6_Differential_Inhibition.tiff'
    )
    
    # Create supplementary statistics table
    print("\nGenerating supplementary statistics...")
    stats_table = creator.create_supplementary_stats_table()
    
    print("\n" + "="*80)
    print("✓ Figure 6 creation complete!")
    print("="*80)
    print(f"\nGenerated files:")
    print(f"  - {tiff_path} (high-resolution, 600 DPI)")
    print(f"  - {png_path} (preview, 300 DPI)")
    print()
    print("Next steps:")
    print("  1. Review the generated figure")
    print("  2. Check all panels for accuracy")
    print("  3. Integrate into manuscript")
    print("  4. Write figure legend")
    print()


if __name__ == '__main__':
    main()
