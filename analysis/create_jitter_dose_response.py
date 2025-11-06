#!/usr/bin/env python3
"""
Create Jitter Dose-Response Figure

Shows how temporal jitter affects:
1. Pattern separation (PSI)
2. Differential inhibition effectiveness (Cohen's d)
3. Critical threshold identification
"""

import numpy as np
import matplotlib.pyplot as plt
import json

# Data from experiments
jitter_values = [0, 0.1, 0.5, 1.0, 2.0, 3.0]  # ms

# Regular (0 ms jitter) - from handover document
regular_data = {
    'control_psi': 8.756,
    'inhibition_psi': 9.768,
    'psi_change': 1.012,
    'cohens_d': 0.867,
    'p_value': 0.0013
}

# Jittered versions (from uploaded images)
jittered_data = {
    0.1: {'control_psi': 0.000, 'cohens_d': -0.05, 'p_value': 0.863},
    0.5: {'control_psi': 0.000, 'cohens_d': -0.05, 'p_value': 0.818},
    1.0: {'control_psi': 0.000, 'cohens_d': -0.05, 'p_value': 0.769},
    2.0: {'control_psi': -0.001, 'cohens_d': -0.05, 'p_value': 0.666},
    3.0: {'control_psi': 0.001, 'cohens_d': -0.340, 'p_value': 0.145}
}

# Compile data
control_psi_values = [regular_data['control_psi']] + \
                     [jittered_data[j]['control_psi'] for j in [0.1, 0.5, 1.0, 2.0, 3.0]]
cohens_d_values = [regular_data['cohens_d']] + \
                  [jittered_data[j]['cohens_d'] for j in [0.1, 0.5, 1.0, 2.0, 3.0]]
p_values = [regular_data['p_value']] + \
           [jittered_data[j]['p_value'] for j in [0.1, 0.5, 1.0, 2.0, 3.0]]

# Significance colors
sig_colors = ['green' if p < 0.05 else 'gray' for p in p_values]

# Create figure
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# ============================================================================
# Panel A: Control PSI vs Jitter (Pattern Strength)
# ============================================================================
ax = axes[0, 0]

ax.plot(jitter_values, control_psi_values, 'o-', linewidth=2, markersize=10,
        color='#2c3e50', markerfacecolor='white', markeredgewidth=2)

# Shade the critical region
ax.axvspan(-0.05, 0.1, alpha=0.2, color='red', label='Critical threshold')
ax.axhline(0, color='gray', linestyle='--', linewidth=1)

ax.set_xlabel('Temporal Jitter (ms, SD)', fontsize=12, fontweight='bold')
ax.set_ylabel('Control PSI\n(Baseline Pattern Strength)', fontsize=12, fontweight='bold')
ax.set_title('A. Pattern Strength Collapse with Jitter', fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(alpha=0.3)
ax.set_xlim(-0.2, 3.2)

# Add annotations
ax.annotate('Strong pattern\n(PSI ~9)', xy=(0, regular_data['control_psi']),
           xytext=(0.5, 6), fontsize=10,
           arrowprops=dict(arrowstyle='->', color='green', lw=2))
ax.annotate('Pattern collapse\n(PSI ~0)', xy=(0.1, 0),
           xytext=(1.0, 2), fontsize=10,
           arrowprops=dict(arrowstyle='->', color='red', lw=2))

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# ============================================================================
# Panel B: Cohen's d vs Jitter (Effect Size)
# ============================================================================
ax = axes[0, 1]

# Plot with significance colors
for i, (jit, d, col) in enumerate(zip(jitter_values, cohens_d_values, sig_colors)):
    ax.plot(jit, d, 'o', markersize=12, color=col, markeredgecolor='black',
           markeredgewidth=2, zorder=3)

ax.plot(jitter_values, cohens_d_values, '-', linewidth=2, color='gray',
       alpha=0.5, zorder=1)

# Reference lines
ax.axhline(0, color='black', linestyle='-', linewidth=1)
ax.axhline(0.2, color='gray', linestyle='--', alpha=0.5)
ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5)
ax.axhline(0.8, color='green', linestyle='--', alpha=0.5)

# Shade critical region
ax.axvspan(-0.1, 0.5, alpha=0.2, color='red')

ax.set_xlabel('Temporal Jitter (ms, SD)', fontsize=12, fontweight='bold')
ax.set_ylabel("Cohen's d\n(Effect Size)", fontsize=12, fontweight='bold')
ax.set_title('B. Effect Size Elimination by Jitter', fontsize=13, fontweight='bold')
ax.grid(alpha=0.3)
ax.set_xlim(-0.2, 3.2)

# Effect size labels
ax.text(3.3, 0.2, 'small', ha='left', va='center', fontsize=9, color='gray')
ax.text(3.3, 0.5, 'medium', ha='left', va='center', fontsize=9, color='gray')
ax.text(3.3, 0.8, 'large', ha='left', va='center', fontsize=9, color='green')

# Annotations
ax.annotate('Large effect\np = 0.0013***', xy=(0, regular_data['cohens_d']),
           xytext=(0.7, 0.6), fontsize=10,
           arrowprops=dict(arrowstyle='->', color='green', lw=2))
ax.annotate('No effect\np > 0.05', xy=(1.0, cohens_d_values[2]),
           xytext=(1.8, -0.3), fontsize=10,
           arrowprops=dict(arrowstyle='->', color='gray', lw=2))

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# ============================================================================
# Panel C: P-values vs Jitter
# ============================================================================
ax = axes[1, 0]

log_p_values = [-np.log10(p) for p in p_values]

bars = ax.bar(jitter_values, log_p_values, width=0.3, color=sig_colors,
             alpha=0.7, edgecolor='black', linewidth=2)

# Significance thresholds
ax.axhline(-np.log10(0.05), color='orange', linestyle='--', linewidth=2,
          label='p = 0.05', zorder=0)
ax.axhline(-np.log10(0.01), color='red', linestyle='--', linewidth=2,
          label='p = 0.01', zorder=0)

ax.set_xlabel('Temporal Jitter (ms, SD)', fontsize=12, fontweight='bold')
ax.set_ylabel('-log₁₀(p-value)', fontsize=12, fontweight='bold')
ax.set_title('C. Statistical Significance vs Jitter', fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(alpha=0.3, axis='y')

# Shade critical region
ax.axvspan(-0.1, 0.5, alpha=0.2, color='red')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# ============================================================================
# Panel D: Summary Schematic
# ============================================================================
ax = axes[1, 1]
ax.axis('off')

# Create text summary
summary_text = """
KEY FINDINGS:

1. CRITICAL THRESHOLD
   • Threshold: < 0.5 ms jitter
   • All-or-none phenomenon
   • No gradual decline

2. DUAL FAILURE MODE
   • Pattern formation collapses
   • Enhancement disappears
   • Response suppression intact

3. TEMPORAL PRECISION
   • 0.5 ms = 2.5% of 20 ms ISI
   • Extremely stringent requirement
   • Requires near-perfect synchrony

4. MECHANISM IMPLICATIONS
   • Relies on precise temporal summation
   • Tsodyks-Markram dynamics critical
   • Resource utilization timing-sensitive

5. PHYSIOLOGICAL RELEVANCE
   • May function during SPW-Rs
   • Theta-nested gamma oscillations
   • Replay events with tight timing

6. BIOLOGICAL CONSTRAINT
   • In vivo jitter typically 1-3 ms
   • Mechanism may be state-dependent
   • Limited to highly synchronized states
"""

ax.text(0.05, 0.95, summary_text, transform=ax.transAxes,
       fontsize=10, verticalalignment='top', family='monospace',
       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

# Overall title
fig.suptitle('Temporal Jitter Dose-Response Analysis:\nCritical Threshold for Differential Inhibition',
            fontsize=16, fontweight='bold', y=0.98)

plt.tight_layout(rect=[0, 0, 1, 0.96])

# Save
output_file = 'jitter_dose_response_analysis.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"Saved: {output_file}")

plt.show()

# ============================================================================
# Print Statistical Summary
# ============================================================================

print("\n" + "=" * 80)
print("JITTER DOSE-RESPONSE SUMMARY")
print("=" * 80)

for i, jit in enumerate(jitter_values):
    print(f"\nJitter = {jit} ms:")
    print(f"  Control PSI: {control_psi_values[i]:.3f}")
    print(f"  Cohen's d: {cohens_d_values[i]:+.3f}")
    print(f"  p-value: {p_values[i]:.4f}")
    print(f"  Significant: {'Yes ***' if p_values[i] < 0.001 else 'Yes **' if p_values[i] < 0.01 else 'Yes *' if p_values[i] < 0.05 else 'No'}")

print("\n" + "=" * 80)
print("CRITICAL INSIGHTS")
print("=" * 80)
print("\n1. Threshold: < 0.5 ms (2.5% of ISI)")
print("2. All-or-none: No gradual decline observed")
print("3. Pattern collapse: Baseline PSI drops to ~0")
print("4. Mechanism intact: Response suppression still works")
print("5. Biological relevance: Limited to SPW-Rs and similar states")
