#!/usr/bin/env python3
"""
Create Emotion Valence Diverging Chart
======================================

Creates a horizontal diverging bar chart showing emotions grouped by valence
(positive, ambiguous, negative).

Valence lists follow the official GoEmotions sentiment grouping
(Demszky et al., 2020): goemotions/data/sentiment_dict.json

Outputs:
  - outputs/figures/emotion_diverging_chart.png     (legacy; not overwritten by default)
  - outputs/figures/Fig11_final.png                 (prior publication export)
  - outputs/figures/Fig11_goemotions_official.png   (corrected official grouping)
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Official GoEmotions sentiment grouping (google-research/goemotions sentiment_dict.json)
POSITIVE_EMOTIONS = [
    'admiration', 'amusement', 'approval', 'caring', 'desire',
    'excitement', 'gratitude', 'joy', 'love', 'optimism', 'pride', 'relief',
]
AMBIGUOUS_EMOTIONS = ['confusion', 'curiosity', 'realization', 'surprise']
NEGATIVE_EMOTIONS = [
    'anger', 'annoyance', 'disappointment', 'disapproval', 'disgust',
    'embarrassment', 'fear', 'grief', 'nervousness', 'remorse', 'sadness',
]

POSITIVE_COLOR = '#4A90E2'
AMBIGUOUS_COLOR = '#FF8C42'
NEGATIVE_COLOR = '#E74C3C'
FONT_FINAL = 14


def _project_root():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Script lives in notebooks/ or scripts/ → project root is the parent folder
    if os.path.basename(script_dir) in ('notebooks', 'scripts'):
        return os.path.dirname(script_dir)
    return script_dir


def _load_prepared_emotion_data(project_root):
    stats_path = os.path.join(
        project_root, 'outputs', 'emotion_analysis', 'tables',
        'all_27_emotions_complete_statistics.csv',
    )
    if not os.path.exists(stats_path):
        stats_path = os.path.join(
            project_root, 'outputs', 'tables', 'all_27_emotions_complete_statistics.csv',
        )

    emotion_df = pd.read_csv(stats_path)

    def get_valence(emotion):
        if emotion in POSITIVE_EMOTIONS:
            return 'positive'
        if emotion in AMBIGUOUS_EMOTIONS:
            return 'ambiguous'
        if emotion in NEGATIVE_EMOTIONS:
            return 'negative'
        return 'unknown'

    emotion_df['valence'] = emotion_df['emotion'].apply(get_valence)
    emotion_df = emotion_df[emotion_df['count'] > 0].copy()
    emotion_df = emotion_df[emotion_df['valence'] != 'unknown'].copy()

    valence_order = {'positive': 0, 'ambiguous': 1, 'negative': 2}
    emotion_df['valence_order'] = emotion_df['valence'].map(valence_order)
    emotion_df = emotion_df.sort_values(['valence_order', 'percentage'], ascending=[True, False])

    emotion_df['percentage_display'] = emotion_df['percentage'].copy()
    neg_mask = emotion_df['valence'] == 'negative'
    emotion_df.loc[neg_mask, 'percentage_display'] = -emotion_df.loc[neg_mask, 'percentage']

    positive_total = emotion_df.loc[emotion_df['valence'] == 'positive', 'percentage'].sum()
    ambiguous_total = emotion_df.loc[emotion_df['valence'] == 'ambiguous', 'percentage'].sum()
    negative_total = emotion_df.loc[emotion_df['valence'] == 'negative', 'percentage'].sum()

    data_path = os.path.join(project_root, 'data', 'processed', '03_sentiment_results.csv')
    if os.path.exists(data_path):
        total_comments = len(pd.read_csv(data_path, usecols=[0]))
    else:
        total_comments = 152501

    return emotion_df, positive_total, ambiguous_total, negative_total, total_comments


def create_emotion_diverging_chart(project_root=None):
    """Legacy chart — behavior and styling unchanged."""
    if project_root is None:
        project_root = _project_root()

    print("\n=== Creating emotion_diverging_chart.png (legacy) ===")
    emotion_df, positive_total, ambiguous_total, negative_total, total_comments = (
        _load_prepared_emotion_data(project_root)
    )

    sns.set_theme(style="whitegrid")
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
    plt.rcParams['font.size'] = 11

    fig, ax = plt.subplots(figsize=(14, 12))
    y_positions = np.arange(len(emotion_df))

    colors = [
        POSITIVE_COLOR if v == 'positive'
        else AMBIGUOUS_COLOR if v == 'ambiguous'
        else NEGATIVE_COLOR
        for v in emotion_df['valence']
    ]

    ax.barh(y_positions, emotion_df['percentage_display'], color=colors,
            edgecolor='white', linewidth=0.5)
    ax.axvline(x=0, color='black', linestyle='-', linewidth=1.5, zorder=0)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(emotion_df['emotion'], fontsize=10)
    ax.invert_yaxis()

    ax.set_xlabel('Relative Frequency (%)', fontsize=13, fontweight='bold', labelpad=10)
    ax.set_xlim(-8, 8)
    ax.set_xticks([-7.5, -5, -2.5, 0, 2.5, 5, 7.5])
    ax.set_xticklabels(['7.5', '5.0', '2.5', '0.0', '2.5', '5.0', '7.5'])

    ax.set_title(
        'Emotion Valence Distribution\n'
        '(GoEmotions sentiment grouping)',
        fontsize=15, fontweight='bold', pad=20,
    )

    for i, (_, row) in enumerate(emotion_df.iterrows()):
        percentage = row['percentage']
        display_value = row['percentage_display']
        if abs(display_value) > 0.1:
            if display_value > 0:
                ax.text(display_value + 0.15, i, f'{percentage:.2f}%',
                        va='center', fontsize=9, fontweight='bold')
            else:
                ax.text(display_value - 0.15, i, f'{percentage:.2f}%',
                        va='center', ha='right', fontsize=9, fontweight='bold')

    positive_df = emotion_df[emotion_df['valence'] == 'positive']
    ambiguous_df = emotion_df[emotion_df['valence'] == 'ambiguous']
    negative_df = emotion_df[emotion_df['valence'] == 'negative']

    if len(positive_df) > 0 and len(ambiguous_df) > 0:
        ax.axhline(y=len(positive_df) - 0.5, color='gray', linestyle='--', linewidth=0.8, alpha=0.4)
    if len(ambiguous_df) > 0 and len(negative_df) > 0:
        ax.axhline(y=len(positive_df) + len(ambiguous_df) - 0.5,
                   color='gray', linestyle='--', linewidth=0.8, alpha=0.4)

    if len(positive_df) > 0:
        mid_positive = len(positive_df) / 2 - 0.5
        ax.text(7.0, mid_positive, 'POSITIVE EMOTIONS',
                fontsize=12, fontweight='bold', color=POSITIVE_COLOR,
                ha='right', va='center')

    if len(ambiguous_df) > 0:
        mid_ambiguous = len(positive_df) + len(ambiguous_df) / 2 - 0.5
        ax.text(-2.0, mid_ambiguous, 'AMBIGUOUS',
                fontsize=12, fontweight='bold', color=AMBIGUOUS_COLOR,
                ha='left', va='center')

    if len(negative_df) > 0:
        mid_negative = len(positive_df) + len(ambiguous_df) + len(negative_df) / 2 - 0.5
        ax.text(-7.0, mid_negative, 'NEGATIVE EMOTIONS',
                fontsize=12, fontweight='bold', color=NEGATIVE_COLOR,
                ha='left', va='center')

    legend_elements = [
        plt.Rectangle((0, 0), 1, 1, facecolor=POSITIVE_COLOR, edgecolor='white',
                      label=f'Positive ({positive_total:.1f}%)'),
        plt.Rectangle((0, 0), 1, 1, facecolor=AMBIGUOUS_COLOR, edgecolor='white',
                      label=f'Ambiguous ({ambiguous_total:.1f}%)'),
        plt.Rectangle((0, 0), 1, 1, facecolor=NEGATIVE_COLOR, edgecolor='white',
                      label=f'Negative ({negative_total:.1f}%)'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=11, framealpha=0.9)

    summary_text = (
        f"Positive: {positive_total:.1f}%\n"
        f"Ambiguous: {ambiguous_total:.1f}%\n"
        f"Negative: {negative_total:.1f}%\n"
        f"n = {total_comments:,} comments"
    )
    ax.text(0.98, 0.02, summary_text, transform=ax.transAxes,
            fontsize=10, ha='right', va='bottom',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    output_path = os.path.join(project_root, 'outputs', 'figures', 'emotion_diverging_chart.png')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def create_fig11_final(project_root=None, output_name='Fig11_goemotions_official.png'):
    """Publication-ready Fig 11 with clean background and ±10 x-axis."""
    if project_root is None:
        project_root = _project_root()

    print(f"\n=== Creating {output_name} ===")
    emotion_df, positive_total, ambiguous_total, negative_total, total_comments = (
        _load_prepared_emotion_data(project_root)
    )

    print(
        f"  Valence totals — Positive: {positive_total:.1f}%, "
        f"Ambiguous: {ambiguous_total:.1f}%, Negative: {negative_total:.1f}%"
    )

    sns.set_theme(style="white")
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': FONT_FINAL,
        'axes.labelsize': FONT_FINAL,
        'axes.titlesize': FONT_FINAL,
        'xtick.labelsize': FONT_FINAL,
        'ytick.labelsize': FONT_FINAL,
        'legend.fontsize': FONT_FINAL,
    })

    fig, ax = plt.subplots(figsize=(14, 12), facecolor='white')
    ax.set_facecolor('white')
    y_positions = np.arange(len(emotion_df))

    colors = [
        POSITIVE_COLOR if v == 'positive'
        else AMBIGUOUS_COLOR if v == 'ambiguous'
        else NEGATIVE_COLOR
        for v in emotion_df['valence']
    ]

    ax.barh(y_positions, emotion_df['percentage_display'], color=colors,
            edgecolor='white', linewidth=0.5)
    ax.axvline(x=0, color='black', linestyle='-', linewidth=1.5, zorder=0)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(emotion_df['emotion'], fontsize=FONT_FINAL)
    ax.invert_yaxis()
    ax.set_ylabel('Emotion', fontsize=FONT_FINAL, fontweight='bold')

    ax.set_xlabel('Relative Frequency (%)', fontsize=FONT_FINAL, fontweight='bold', labelpad=10)
    ax.set_xlim(-10, 10)
    ax.set_xticks([-10, -5, 0, 5, 10])
    ax.set_xticklabels(['10', '5', '0', '5', '10'])

    ax.set_title(
        'Emotion Valence Distribution (GoEmotions sentiment grouping)',
        fontsize=FONT_FINAL, fontweight='bold', pad=16,
    )

    for i, (_, row) in enumerate(emotion_df.iterrows()):
        percentage = row['percentage']
        display_value = row['percentage_display']
        if abs(display_value) > 0.1:
            if display_value > 0:
                ax.text(display_value + 0.15, i, f'{percentage:.2f}%',
                        va='center', fontsize=FONT_FINAL, fontweight='bold')
            else:
                ax.text(display_value - 0.15, i, f'{percentage:.2f}%',
                        va='center', ha='right', fontsize=FONT_FINAL, fontweight='bold')

    positive_df = emotion_df[emotion_df['valence'] == 'positive']
    ambiguous_df = emotion_df[emotion_df['valence'] == 'ambiguous']
    negative_df = emotion_df[emotion_df['valence'] == 'negative']

    if len(positive_df) > 0 and len(ambiguous_df) > 0:
        ax.axhline(y=len(positive_df) - 0.5, color='gray', linestyle='--', linewidth=0.8, alpha=0.4)
    if len(ambiguous_df) > 0 and len(negative_df) > 0:
        ax.axhline(y=len(positive_df) + len(ambiguous_df) - 0.5,
                   color='gray', linestyle='--', linewidth=0.8, alpha=0.4)

    if len(positive_df) > 0:
        mid_positive = len(positive_df) / 2 - 0.5
        ax.text(9.0, mid_positive, 'POSITIVE EMOTIONS',
                fontsize=FONT_FINAL, fontweight='bold', color=POSITIVE_COLOR,
                ha='right', va='center')

    if len(ambiguous_df) > 0:
        mid_ambiguous = len(positive_df) + len(ambiguous_df) / 2 - 0.5
        ax.text(-2.5, mid_ambiguous, 'AMBIGUOUS',
                fontsize=FONT_FINAL, fontweight='bold', color=AMBIGUOUS_COLOR,
                ha='left', va='center',
                bbox=dict(boxstyle='round,pad=0.35', facecolor='white',
                          edgecolor=AMBIGUOUS_COLOR, linewidth=1.5))

    if len(negative_df) > 0:
        mid_negative = len(positive_df) + len(ambiguous_df) + len(negative_df) / 2 - 0.5
        ax.text(-9.0, mid_negative, 'NEGATIVE EMOTIONS',
                fontsize=FONT_FINAL, fontweight='bold', color=NEGATIVE_COLOR,
                ha='left', va='center')

    legend_elements = [
        plt.Rectangle((0, 0), 1, 1, facecolor=POSITIVE_COLOR, edgecolor='white',
                      label=f'Positive ({positive_total:.1f}%)'),
        plt.Rectangle((0, 0), 1, 1, facecolor=AMBIGUOUS_COLOR, edgecolor='white',
                      label=f'Ambiguous ({ambiguous_total:.1f}%)'),
        plt.Rectangle((0, 0), 1, 1, facecolor=NEGATIVE_COLOR, edgecolor='white',
                      label=f'Negative ({negative_total:.1f}%)'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', framealpha=0.95,
              edgecolor='#cccccc', facecolor='white')

    summary_text = (
        f"Total Positive: {positive_total:.1f}%\n"
        f"Total Negative: {negative_total:.1f}%\n"
        f"Total Ambiguous: {ambiguous_total:.1f}%\n"
        f"n = {total_comments:,} comments"
    )
    ax.text(0.98, 0.02, summary_text, transform=ax.transAxes,
            fontsize=FONT_FINAL, ha='right', va='bottom',
            bbox=dict(boxstyle='round', facecolor='#f5f5f5',
                      edgecolor='#666666', linewidth=1.0))

    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('#cccccc')

    plt.tight_layout()
    output_path = os.path.join(project_root, 'outputs', 'figures', output_name)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


if __name__ == '__main__':
    print("=" * 70)
    print("CREATING EMOTION VALENCE DIVERGING CHART (GoEmotions official)")
    print("=" * 70)
    root = _project_root()
    # Do not overwrite legacy Fig11_final.png / emotion_diverging_chart.png
    create_fig11_final(root, output_name='Fig11_goemotions_official.png')
    print("\n" + "=" * 70)
    print("COMPLETE!")
    print("=" * 70)
