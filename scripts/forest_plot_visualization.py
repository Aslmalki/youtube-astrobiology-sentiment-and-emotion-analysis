#!/usr/bin/env python3
"""
RQ3: Enhanced Publication-Ready Forest Plot
Science Communication Audience

Creates an enhanced forest plot with:
- Color coding by significance (gray for non-significant, colored for significant)
- User-friendly axes with directional annotations
- Clean, minimal annotations
- Publication-ready styling
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

warnings.filterwarnings('ignore')

print("="*70)
print("CREATING ENHANCED PUBLICATION-READY FOREST PLOT")
print("="*70)

# ============================================================================
# STEP 1: LOAD REGRESSION DATA
# ============================================================================
print("\n=== STEP 1: LOADING DATA ===\n")

data_path = 'outputs/tables/rq3_sentiment_engagement_regression.csv'

if not os.path.exists(data_path):
    # Try relative path from notebooks directory
    data_path = '../outputs/tables/rq3_sentiment_engagement_regression.csv'

if not os.path.exists(data_path):
    raise FileNotFoundError(f"Could not find regression data file. Checked: {data_path}")

df = pd.read_csv(data_path)
print(f"OK Loaded regression data: {len(df)} model-metric combinations")

# ============================================================================
# STEP 2: PREPARE DATA FOR PLOTTING
# ============================================================================
print("\n=== STEP 2: PREPARING DATA ===\n")

# Create significance mask
df['is_significant'] = df['p_value'] < 0.05

# Create label for Y-axis
df['label'] = df.apply(lambda row: f"{row['model']} × {row['engagement_metric']}", axis=1)

# Sort by model and metric for consistent ordering
model_order = ['TextBlob', 'VADER', 'Transformer']
metric_order = ['Likes', 'Replies']
df['model_order'] = df['model'].apply(lambda x: model_order.index(x))
df['metric_order'] = df['engagement_metric'].apply(lambda x: metric_order.index(x))
df = df.sort_values(['model_order', 'metric_order']).reset_index(drop=True)

# Create y positions (reverse order for top-to-bottom display)
df['y_pos'] = range(len(df))

# Colorblind-friendly colors for significant results
colors = {
    'Likes': '#0072B2',      # Blue
    'Replies': '#D55E00'     # Orange/Red
}

# Gray color for non-significant results
gray_color = '#808080'  # Medium gray

print(f"OK Prepared data for plotting")
print(f"  Significant results: {df['is_significant'].sum()}/{len(df)}")
print(f"  Non-significant results: {(~df['is_significant']).sum()}/{len(df)}")

# ============================================================================
# STEP 3: CREATE ENHANCED FOREST PLOT
# ============================================================================
print("\n=== STEP 3: CREATING ENHANCED FOREST PLOT ===\n")

# Set style
sns.set_theme(style="whitegrid")

# Taller aspect ratio so larger fonts stay readable when the figure is scaled
fig, ax = plt.subplots(figsize=(13, 9.5))

# Plot non-significant results first (gray, faded)
non_sig_mask = ~df['is_significant']
if non_sig_mask.any():
    non_sig_data = df[non_sig_mask]
    for idx, row in non_sig_data.iterrows():
        y_pos = row['y_pos']
        # Use errorbar for CI lines and coefficient dot
        ax.errorbar(row['slope'], y_pos,
                   xerr=[[row['slope'] - row['slope_ci_lower']], 
                         [row['slope_ci_upper'] - row['slope']]],
                   fmt='o',  # Circle marker
                   color=gray_color,
                   alpha=0.5,  # Reduced opacity
                   markersize=9,
                   capsize=4,
                   capthick=1.5,
                   elinewidth=1.5,
                   zorder=1,
                   label='_nolegend_')  # Don't add to legend

# Plot significant results (colored, fully opaque, larger)
sig_mask = df['is_significant']
if sig_mask.any():
    sig_data = df[sig_mask]
    for idx, row in sig_data.iterrows():
        y_pos = row['y_pos']
        color = colors[row['engagement_metric']]
        # Use errorbar for CI lines and coefficient dot
        ax.errorbar(row['slope'], y_pos,
                   xerr=[[row['slope'] - row['slope_ci_lower']], 
                         [row['slope_ci_upper'] - row['slope']]],
                   fmt='o',  # Circle marker
                   color=color,
                   alpha=1.0,  # Fully opaque
                   markersize=13,  # Larger for significant
                   capsize=5,
                   capthick=2,
                   elinewidth=2,
                   zorder=2,
                   label=f"Significant ({row['engagement_metric']})" if idx == sig_data.index[0] or row['engagement_metric'] not in [df.loc[i, 'engagement_metric'] for i in sig_data.index[:sig_data.index.get_loc(idx)]] else '_nolegend_')
        
# Add vertical dashed line at x=0 (no effect line)
ax.axvline(x=0, color='black', linestyle='--', linewidth=2, alpha=0.7, zorder=0)

# Set y-axis labels
ax.set_yticks(df['y_pos'])
ax.set_yticklabels(df['label'], fontsize=15, fontweight='bold')
ax.tick_params(axis='x', labelsize=13)
ax.set_ylim(-0.55, len(df) - 0.25)

# Customize X-axis
ax.set_xlabel('Association with Engagement (Standardized Beta)',
             fontsize=15, fontweight='bold', labelpad=28)

# Keep x-range tight around the data + short annotation labels
ci_lo = df['slope_ci_lower'].min()
ci_hi = df['slope_ci_upper'].max()
pad = (ci_hi - ci_lo) * 0.12
ax.set_xlim(ci_lo - pad, ci_hi + pad * 2.2)
x_min_annot, x_max_annot = ax.get_xlim()
x_range_annot = x_max_annot - x_min_annot

if sig_mask.any():
    sig_data = df[sig_mask]
    for idx, row in sig_data.iterrows():
        y_pos = row['y_pos']
        color = colors[row['engagement_metric']]
        # Short labels keep larger fonts readable without crowding the legend
        x_annotation = max(row['slope_ci_upper'], row['slope']) + x_range_annot * 0.025
        # Color + legend already mark significance; R² context is in Ch.4 text/table
        annotation_text = f"β = {row['slope']:.3f}"
        ax.text(x_annotation, y_pos,
               annotation_text,
               va='center',
               ha='left',
               fontsize=14,
               fontweight='bold',
               color=color,
               clip_on=False)

# Label the zero line at the top (with more vertical spacing)
ax.text(0, len(df) - 0.38, 'No Effect Line',
       ha='center',
       va='bottom',
       fontsize=12,
       fontweight='bold',
       bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor='black', alpha=0.95, linewidth=1.5),
       zorder=3)

# Directional cues go BELOW the x-axis title to avoid overlap
fig.text(0.28, 0.055, '← Negatively Associated',
         ha='left', va='center', fontsize=12, fontstyle='italic', color='#666666')
fig.text(0.92, 0.055, 'Positively Associated →',
         ha='right', va='center', fontsize=12, fontstyle='italic', color='#666666')

title = "Model Sensitivity Comparison: Transformer Detects Signals Traditional Lexicons Miss"
subtitle = "Transformer shows a significant positive association with Likes, and TextBlob a significant negative association with Replies"

# Use figure-level title + axes subtitle so they never collide
fig.suptitle(title, fontsize=16, fontweight='bold', y=0.98)
ax.set_title(subtitle, fontsize=12, style='italic', color='#555555', pad=14)

ax.grid(True, alpha=0.2, linestyle='--', axis='x', linewidth=0.8)
ax.grid(False, axis='y')

from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#0072B2', edgecolor='#0072B2', label='Likes (significant)'),
    Patch(facecolor='#D55E00', edgecolor='#D55E00', label='Replies (significant)'),
    Patch(facecolor='#808080', edgecolor='#808080', alpha=0.5, label='Non-significant')
]
ax.legend(handles=legend_elements, loc='upper right', fontsize=13,
          framealpha=0.97, edgecolor='black', frameon=True,
          borderpad=0.65, labelspacing=0.5)

fig.subplots_adjust(left=0.22, right=0.97, top=0.84, bottom=0.16)

os.makedirs('outputs/figures', exist_ok=True)

enhanced_forest_path = 'outputs/figures/rq3_sentiment_engagement_regression_forest_enhanced.png'
fig7_path = 'outputs/figures/Fig7_updated.png'
plt.savefig(enhanced_forest_path, dpi=300, bbox_inches='tight', pad_inches=0.3, facecolor='white')
plt.savefig(fig7_path, dpi=300, bbox_inches='tight', pad_inches=0.3, facecolor='white')
plt.close()

print(f"OK Saved enhanced forest plot: {enhanced_forest_path}")
print(f"OK Saved Fig7 copy: {fig7_path}")

# ============================================================================
# STEP 4: PRINT SUMMARY
# ============================================================================
print("\n" + "="*70)
print("ENHANCED FOREST PLOT CREATED SUCCESSFULLY")
print("="*70)

print("\n--- PLOT FEATURES ---")
print("OK Color coding by significance:")
print(f"  - Significant (p < 0.05): {sig_mask.sum()} results (colored, fully opaque)")
print(f"  - Non-significant (p ≥ 0.05): {non_sig_mask.sum()} results (gray, 50% opacity)")
print("OK User-friendly axes:")
print("  - X-axis: 'Association with Engagement (Standardized Beta)'")
print("  - Directional annotations: '← Negatively Associated' and 'Positively Associated →'")
print("  - Zero line labeled: 'No Effect Line'")
print("OK Narrative alignment:")
print("  - Title focuses on model sensitivity comparison")
print("  - Subtitle highlights Transformer's detection capability")
print("  - Language emphasizes association rather than impact")
print("  - R² context left to chapter text/table (not on figure)")
print("OK Clean annotations:")
print("  - Coefficient values shown only for significant results")
print("  - No R² footnote on the figure")
print("OK De-cluttered:")
print("  - Color + legend for significance")
print("  - Clear, descriptive title")

print("\n" + "="*70)
print("ANALYSIS COMPLETE!")
print("="*70)

