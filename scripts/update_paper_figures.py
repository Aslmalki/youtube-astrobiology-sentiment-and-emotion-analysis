#!/usr/bin/env python3
"""
Regenerate updated paper figures: Fig3, Fig8, Fig9, Fig13
Saves outputs with _updated suffix.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs', 'figures')
os.makedirs(OUTPUT_DIR, exist_ok=True)

FONT_MIN = 14
plt.rcParams.update({
    'font.size': FONT_MIN,
    'axes.labelsize': FONT_MIN,
    'axes.titlesize': FONT_MIN,
    'xtick.labelsize': FONT_MIN,
    'ytick.labelsize': FONT_MIN,
    'legend.fontsize': FONT_MIN,
    'figure.dpi': 300,
    'savefig.dpi': 300,
})

DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'processed', '03_sentiment_results.csv')
if not os.path.exists(DATA_PATH):
    DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'processed', '02_preprocessed_data.csv')

print(f"Loading data from: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df):,} rows")

for col in ['like_count', 'reply_count', 'text_length', 'word_count']:
    if col not in df.columns:
        if col in ('text_length', 'word_count') and 'comment_text_original' in df.columns:
            if col == 'text_length':
                df[col] = df['comment_text_original'].str.len().fillna(0)
            else:
                df[col] = df['comment_text_original'].str.split().str.len().fillna(0)
        else:
            df[col] = pd.to_numeric(df.get(col, 0), errors='coerce').fillna(0)
    else:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)


# ---------------------------------------------------------------------------
# FIG 3: 4-panel histogram (supervisor version — Fig3.png layout)
# ---------------------------------------------------------------------------
# Engagement panels (a,b): shared 0–10 integer zoom for visual parity
ENGAGEMENT_XLIM = 10

FIG3_PANELS = [
    ('like_count', '(a)', 'Like Count', ENGAGEMENT_XLIM, False),
    ('reply_count', '(b)', 'Reply Count', ENGAGEMENT_XLIM, False),
    ('text_length', '(c)', 'Text Length (characters)', 500, False),
    ('word_count', '(d)', 'Word Count', 100, False),
]
# Pastel tones matching supervisor Fig3.png
FIG3_COLORS = ['steelblue', 'salmon', 'mediumseagreen', 'mediumpurple']

FIG3_ORIGINAL_FONTS = {
    'font.size': 10,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'label': 12,
    'title': 13,
    'suptitle': 16,
    'annotation': 10,
}


def _fig3_histogram_bins(col, xlim):
    return 50


def _plot_engagement_integer_bars(ax, data, xlim, color, hist_kw):
    """One bar per count value [0,1), [1,2), … — same layout for likes and replies."""
    values = pd.to_numeric(data, errors='coerce').fillna(0).astype(int)
    counts = np.array([(values == i).sum() for i in range(xlim + 1)])
    ax.bar(np.arange(xlim + 1), counts, width=1.0, align='edge', **hist_kw)
    ax.set_xlim(0, xlim + 1)
    ax.set_xticks(np.arange(0, xlim + 1))
    return int(counts.max())


def _create_fig3_histogram(output_path, fonts):
    """Supervisor Fig3: 4 histograms with panel-specific binning."""
    plt.style.use('default')
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.size': fonts['font.size'],
        'axes.labelsize': fonts['axes.labelsize'],
        'axes.titlesize': fonts['axes.titlesize'],
        'xtick.labelsize': fonts['xtick.labelsize'],
        'ytick.labelsize': fonts['ytick.labelsize'],
        'axes.grid': False,
        'figure.dpi': 300,
        'savefig.dpi': 300,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor='white')
    fig.suptitle(
        'Distribution of Engagement Metrics and Text Features',
        fontsize=fonts['suptitle'], fontweight='bold', y=1.01,
    )

    fs_label = fonts['label']
    fs_title = fonts['title']
    fs_ann = fonts['annotation']
    ann_bbox = dict(boxstyle='round', facecolor='wheat', alpha=0.8, edgecolor='black')
    engagement_axes = []
    engagement_ymax = 0

    for ax, (col, panel_label, xlabel, xlim, filter_to_xlim), color in zip(
            axes.flat, FIG3_PANELS, FIG3_COLORS):
        data = pd.to_numeric(df[col], errors='coerce').fillna(0)
        plot_data = data[data <= xlim] if filter_to_xlim else data
        bins = _fig3_histogram_bins(col, xlim)

        hist_kw = dict(color=color, edgecolor='black', linewidth=0.5, alpha=0.85)
        if col in ('like_count', 'reply_count'):
            peak = _plot_engagement_integer_bars(ax, data, xlim, color, hist_kw)
            engagement_ymax = max(engagement_ymax, peak)
            engagement_axes.append(ax)
        else:
            ax.hist(plot_data, bins=bins, range=(0, xlim), **hist_kw)
            ax.set_xlim(0, xlim)

        ax.set_xlabel(xlabel, fontsize=fs_label, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=fs_label, fontweight='bold')
        ax.set_title(f'{panel_label} {xlabel} Distribution',
                     fontsize=fs_title, fontweight='bold', pad=10)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_facecolor('white')

        median_val = data.median()
        mean_val = data.mean()
        if col in ('like_count', 'reply_count'):
            zero_pct = (data == 0).mean() * 100
            stats_text = (
                f'Median: {median_val:.0f}\n'
                f'Mean: {mean_val:.2f}\n'
                f'Zero: {zero_pct:.1f}%'
            )
        else:
            stats_text = f'Median: {median_val:.0f}\nMean: {mean_val:.2f}'
        ax.text(0.97, 0.97, stats_text, transform=ax.transAxes, ha='right', va='top',
                fontsize=fs_ann, bbox=ann_bbox)

    if len(engagement_axes) == 2:
        ytop = int(np.ceil(engagement_ymax / 20000) * 20000)
        yticks = np.arange(0, ytop + 1, 20000)
        engagement_axes[1].sharey(engagement_axes[0])
        engagement_axes[1].sharex(engagement_axes[0])
        engagement_axes[0].set_ylim(0, ytop)
        engagement_axes[0].set_yticks(yticks)
        engagement_axes[0].set_xlim(0, ENGAGEMENT_XLIM + 1)
        engagement_axes[0].set_xticks(np.arange(0, ENGAGEMENT_XLIM + 1))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def create_fig3_reverse():
    print("\n=== Creating Fig3_reverse.png (supervisor original) ===")
    out = os.path.join(OUTPUT_DIR, 'Fig3_reverse.png')
    _create_fig3_histogram(out, FIG3_ORIGINAL_FONTS)


def create_fig3_final():
    print("\n=== Creating Fig3_final.png (supervisor original, 14pt fonts) ===")
    fonts_14 = {k: FONT_MIN for k in FIG3_ORIGINAL_FONTS}
    out = os.path.join(OUTPUT_DIR, 'Fig3_final.png')
    _create_fig3_histogram(out, fonts_14)


def create_fig3_final_reverse():
    """Same as Fig3_final — saved as Fig3_finalReverse.png for paper consistency."""
    print("\n=== Creating Fig3_finalReverse.png ===")
    fonts_14 = {k: FONT_MIN for k in FIG3_ORIGINAL_FONTS}
    out = os.path.join(OUTPUT_DIR, 'Fig3_finalReverse.png')
    _create_fig3_histogram(out, fonts_14)


# ---------------------------------------------------------------------------
# FIG 3 (updated variant): kept for reference — not the supervisor Fig3 layout
# ---------------------------------------------------------------------------
def create_fig3():
    print("\n=== Creating Fig3_updated ===")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    panels = [
        ('like_count', 'Like Count', '(a)', True),
        ('reply_count', 'Reply Count', '(b)', True),
        ('text_length', 'Text Length (characters)', '(c)', False),
        ('word_count', 'Word Count', '(d)', False),
    ]

    for ax, (col, title, label, truncate) in zip(axes.flat, panels):
        data = df[col]
        plot_data = data[data <= 100] if truncate else data

        ax.hist(plot_data, bins=50, color='steelblue', edgecolor='white', alpha=0.85)
        ax.set_xlabel(title, fontweight='bold')
        ax.set_ylabel('Number of Comments', fontweight='bold')
        ax.set_title(f'{label} {title}', fontweight='bold', pad=10)
        ax.grid(alpha=0.3, linestyle='--')

        median_val = data.median()
        mean_val = data.mean()
        zero_pct = (data == 0).mean() * 100
        stats_text = f'Median: {median_val:.0f}\nMean: {mean_val:.2f}\nZero: {zero_pct:.1f}%'
        ax.text(0.97, 0.97, stats_text, transform=ax.transAxes, ha='right', va='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.85, edgecolor='gray'))

        if truncate:
            ax.set_xlim(0, 100)
            ax.text(0.03, 0.03, 'x-axis truncated at 100 for clarity',
                    transform=ax.transAxes, ha='left', va='bottom', fontsize=FONT_MIN,
                    style='italic', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    fig.suptitle('Distribution of Engagement Metrics and Text Features',
                 fontsize=FONT_MIN + 2, fontweight='bold', y=1.01)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, 'Fig3_updated.png')
    plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {out}")


# ---------------------------------------------------------------------------
# FIG 8: Median engagement by sentiment (boxplots, log scale)
# ---------------------------------------------------------------------------
FIG8_KW_PATH = os.path.join(PROJECT_ROOT, 'outputs', 'tables', 'sentiment_engagement_relationship.csv')


def _load_fig8_kruskal():
    if os.path.exists(FIG8_KW_PATH):
        kw = pd.read_csv(FIG8_KW_PATH)
        return {
            (row['model'], row['engagement_metric']): row
            for _, row in kw.iterrows()
        }
    return {}


def _plot_fig8_panel(ax, model_key, model_label, metric_col, metric_label,
                     sentiment_order, colors, kw_lookup, review_mode=False):
    sent_col = f'sentiment_{model_key}'

    if model_key == 'transformer' and metric_col == 'reply_count':
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
        note = ('Not significant (Kruskal–Wallis p = 0.115);\n'
                'median = 0 across all sentiment groups')
        ax.text(0.5, 0.5, note, transform=ax.transAxes, ha='center', va='center',
                fontsize=FONT_MIN, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.8', facecolor='whitesmoke',
                          edgecolor='gray', alpha=0.95))
        ax.set_title(f'{model_label} – {metric_label}', fontweight='bold', pad=10)
        return

    plot_df = df[[sent_col, metric_col]].dropna()
    plot_df[metric_col] = pd.to_numeric(plot_df[metric_col], errors='coerce').fillna(0)
    plot_df['_log'] = np.log10(plot_df[metric_col] + 1)

    groups = []
    tick_labels = []
    for s in sentiment_order:
        subset = plot_df.loc[plot_df[sent_col] == s, '_log']
        raw = plot_df.loc[plot_df[sent_col] == s, metric_col]
        if len(subset) > 0:
            groups.append(subset.values)
            name = s.capitalize()
            if review_mode:
                tick_labels.append(f'{name}\n(n={len(raw):,})')
            else:
                tick_labels.append(name)

    if groups:
        bp = ax.boxplot(groups, labels=tick_labels, patch_artist=True, showfliers=True,
                        flierprops=dict(marker='o', markersize=2, alpha=0.3,
                                        markerfacecolor='gray', markeredgecolor='none',
                                        linestyle='none'))
        for patch, lbl in zip(bp['boxes'], tick_labels):
            key = lbl.split('\n')[0].lower()
            patch.set_facecolor(colors.get(key, '#cccccc'))
            patch.set_alpha(0.7)

    ax.set_ylabel(f'{metric_label}\n(log10[count + 1])', fontweight='bold')
    ax.set_xlabel('Sentiment', fontweight='bold')
    ax.set_title(f'{model_label} – {metric_label}', fontweight='bold', pad=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.tick_params(labelsize=FONT_MIN)

    if review_mode:
        row = kw_lookup.get((model_key, metric_col))
        if row is not None:
            p = row['p_value']
            eta = row['eta_squared']
            sig = 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'
            ax.text(0.02, 0.02, f'Kruskal–Wallis {sig}; η² = {eta:.4f}',
                    transform=ax.transAxes, ha='left', va='bottom', fontsize=11,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.85,
                              edgecolor='#cccccc'))

        if model_key == 'transformer' and metric_col == 'like_count':
            n_neu = (plot_df[sent_col] == 'neutral').sum()
            ax.text(0.98, 0.98,
                    f'Caution: Neutral n = {n_neu} only\n({100 * n_neu / len(df):.3f}% of comments)',
                    transform=ax.transAxes, ha='right', va='top', fontsize=11,
                    fontweight='bold', color='#8B4513',
                    bbox=dict(boxstyle='round', facecolor='#FFF8DC', alpha=0.95,
                              edgecolor='#CD853F'))


def create_fig8():
    print("\n=== Creating Fig8_updated ===")
    models = [
        ('textblob', 'TEXTBLOB'),
        ('vader', 'VADER'),
        ('transformer', 'TRANSFORMER'),
    ]
    metrics = [('like_count', 'Like Count'), ('reply_count', 'Reply Count')]
    sentiment_order = ['positive', 'negative', 'neutral']
    colors = {'positive': '#4ecdc4', 'negative': '#ff6b6b', 'neutral': '#95a5a6'}
    kw_lookup = _load_fig8_kruskal()

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for row, (metric_col, metric_label) in enumerate(metrics):
        for col, (model_key, model_label) in enumerate(models):
            _plot_fig8_panel(axes[row, col], model_key, model_label, metric_col,
                               metric_label, sentiment_order, colors, kw_lookup,
                               review_mode=False)

    fig.suptitle('Median Engagement by Sentiment Category',
                 fontsize=FONT_MIN + 2, fontweight='bold', y=1.01)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, 'Fig8_updated.png')
    plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {out}")


def create_fig8_review():
    """Fig8 for supervisor review: n labels, η², Transformer neutral caveat, unified log10."""
    print("\n=== Creating Fig8_review.png ===")
    models = [
        ('textblob', 'TEXTBLOB'),
        ('vader', 'VADER'),
        ('transformer', 'TRANSFORMER'),
    ]
    metrics = [('like_count', 'Like Count'), ('reply_count', 'Reply Count')]
    sentiment_order = ['positive', 'negative', 'neutral']
    colors = {'positive': '#4ecdc4', 'negative': '#ff6b6b', 'neutral': '#95a5a6'}
    kw_lookup = _load_fig8_kruskal()

    fig, axes = plt.subplots(2, 3, figsize=(17, 11))
    for row, (metric_col, metric_label) in enumerate(metrics):
        for col, (model_key, model_label) in enumerate(models):
            _plot_fig8_panel(axes[row, col], model_key, model_label, metric_col,
                               metric_label, sentiment_order, colors, kw_lookup,
                               review_mode=True)

    fig.suptitle('Engagement by Sentiment Category (Review Version)',
                 fontsize=FONT_MIN + 2, fontweight='bold', y=1.02)
    fig.text(
        0.5, 0.01,
        'Note: Y-axes use log10(count + 1). Medians are 0 for most groups due to zero-inflated '
        'engagement. Kruskal–Wallis tests detect distributional differences; η² values are small '
        '(< 0.004), indicating weak practical effects. Transformer neutral: n = 8 only.',
        ha='center', va='bottom', fontsize=11, wrap=True,
    )
    plt.tight_layout(rect=[0, 0.05, 1, 0.98])
    out = os.path.join(OUTPUT_DIR, 'Fig8_review.png')
    plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {out}")


def _load_engagement_summary(model_key, metric_col):
    """Load pre-computed mean/median/count by sentiment from downstream tables."""
    path = os.path.join(
        PROJECT_ROOT, 'outputs', 'tables',
        f'engagement_{model_key}_{metric_col}.csv',
    )
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    summary = pd.read_csv(path)
    summary['sentiment'] = summary['sentiment'].str.lower()
    return summary.set_index('sentiment')


def create_fig8_v2():
    """
    Scientifically appropriate Fig 8: mean engagement bar charts.

    Boxplots fail here because medians are 0 (zero-inflated counts) and raw
    points create unreadable outlier walls. Means (from verified CSV tables)
    show the controversy vs support pattern while a footer note keeps the
    weak-effect context (eta-squared, median = 0).
    """
    print("\n=== Creating Fig8_v2.png ===")
    models = [
        ('textblob', 'TextBlob'),
        ('vader', 'VADER'),
        ('transformer', 'Transformer'),
    ]
    metrics = [
        ('like_count', 'Like Count'),
        ('reply_count', 'Reply Count'),
    ]
    sentiment_order = ['positive', 'negative', 'neutral']
    colors = {'positive': '#4ecdc4', 'negative': '#ff6b6b', 'neutral': '#95a5a6'}
    kw_lookup = _load_fig8_kruskal()

    fig, axes = plt.subplots(2, 3, figsize=(16, 10), sharex='col')
    y_limits = {'like_count': 12.0, 'reply_count': 1.2}

    for row, (metric_col, metric_label) in enumerate(metrics):
        for col, (model_key, model_label) in enumerate(models):
            ax = axes[row, col]
            summary = _load_engagement_summary(model_key, metric_col)
            means = [summary.loc[s, 'mean'] for s in sentiment_order]
            counts = [int(summary.loc[s, 'count']) for s in sentiment_order]
            medians = [summary.loc[s, 'median'] for s in sentiment_order]

            x = np.arange(len(sentiment_order))
            bars = ax.bar(
                x, means,
                color=[colors[s] for s in sentiment_order],
                edgecolor='#333333', linewidth=0.8, width=0.62, zorder=3,
            )

            for bar, sentiment, mean_val, n_val, med in zip(
                    bars, sentiment_order, means, counts, medians):
                ax.text(
                    bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08,
                    f'{mean_val:.1f}', ha='center', va='bottom',
                    fontsize=11, fontweight='bold',
                )
                label = f'{sentiment.capitalize()}\n(n={n_val:,})'
                if model_key == 'transformer' and sentiment == 'neutral':
                    label += '\n*'
                    bar.set_hatch('///')
                    bar.set_edgecolor('#8B4513')
                    bar.set_linewidth(1.4)
                ax.text(
                    bar.get_x() + bar.get_width() / 2, -0.06,
                    label, ha='center', va='top', fontsize=10,
                    transform=ax.get_xaxis_transform(),
                )

            ax.set_xticks(x)
            ax.set_xticklabels([])
            ax.set_ylim(0, y_limits[metric_col])
            ax.set_ylabel(f'Mean {metric_label.lower()}', fontweight='bold')
            ax.grid(axis='y', alpha=0.25, linestyle=':', zorder=0)

            kw_row = kw_lookup.get((model_key, metric_col))
            if kw_row is not None:
                p = kw_row['p_value']
                eta = kw_row['eta_squared']
                if p < 0.001:
                    stat_line = f'Kruskal–Wallis p < 0.001; η² = {eta:.4f}'
                else:
                    stat_line = f'Kruskal–Wallis p = {p:.3f}; η² = {eta:.4f}'
            else:
                stat_line = ''
            title_suffix = ''
            if model_key == 'transformer' and metric_col == 'reply_count':
                title_suffix = ' (not significant)'
            ax.set_title(
                f'{model_label} – {metric_label}{title_suffix}',
                fontweight='bold', pad=28,
            )
            if stat_line:
                ax.text(
                    0.5, 1.02, stat_line, transform=ax.transAxes,
                    ha='center', va='bottom', fontsize=10, color='#444444',
                )

            ax.text(
                0.02, 0.98, f'Median = 0 for all groups',
                transform=ax.transAxes, ha='left', va='top', fontsize=9,
                color='#666666', style='italic',
            )

    legend_handles = [
        Patch(facecolor=colors['positive'], edgecolor='#333333', label='Positive'),
        Patch(facecolor=colors['negative'], edgecolor='#333333', label='Negative'),
        Patch(facecolor=colors['neutral'], edgecolor='#333333', label='Neutral'),
        Patch(facecolor=colors['neutral'], edgecolor='#8B4513', hatch='///',
              label='Neutral (Transformer n = 8 only)'),
    ]
    fig.legend(
        handles=legend_handles, loc='upper center', ncol=4,
        frameon=False, bbox_to_anchor=(0.5, 0.995), fontsize=11,
    )
    fig.suptitle(
        'Mean Engagement by Sentiment Category',
        fontsize=FONT_MIN + 2, fontweight='bold', y=1.04,
    )
    fig.text(
        0.5, 0.01,
        'Note: Means are shown because medians are 0 for all groups (zero-inflated engagement). '
        'Kruskal–Wallis tests are significant for most comparisons, but η² < 0.004 indicates '
        'negligible practical effect. TextBlob/VADER: negative > positive (controversy effect). '
        'Transformer: positive > negative (support effect). *Neutral bar unreliable (n = 8).',
        ha='center', va='bottom', fontsize=11, wrap=True,
    )
    plt.tight_layout(rect=[0, 0.06, 1, 0.96])
    out = os.path.join(OUTPUT_DIR, 'Fig8_v2.png')
    plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {out}")


def create_fig8_v2_focus():
    """
    Compact alternative: only positive vs negative (the core RQ3 disagreement).
    """
    print("\n=== Creating Fig8_v2_focus.png ===")
    models = [
        ('textblob', 'TextBlob'),
        ('vader', 'VADER'),
        ('transformer', 'Transformer'),
    ]
    metrics = [
        ('like_count', 'Mean Likes'),
        ('reply_count', 'Mean Replies'),
    ]
    colors = {'positive': '#4ecdc4', 'negative': '#ff6b6b'}
    kw_lookup = _load_fig8_kruskal()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    width = 0.34
    x_models = np.arange(len(models))

    for ax, (metric_col, ylabel) in zip(axes, metrics):
        pos_means, neg_means = [], []
        for model_key, _ in models:
            summary = _load_engagement_summary(model_key, metric_col)
            pos_means.append(summary.loc['positive', 'mean'])
            neg_means.append(summary.loc['negative', 'mean'])

        ax.bar(x_models - width / 2, pos_means, width, label='Positive',
               color=colors['positive'], edgecolor='#333333', linewidth=0.8)
        ax.bar(x_models + width / 2, neg_means, width, label='Negative',
               color=colors['negative'], edgecolor='#333333', linewidth=0.8)

        for i, (p_val, n_val) in enumerate(zip(pos_means, neg_means)):
            ax.text(i - width / 2, p_val + 0.05, f'{p_val:.1f}',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
            ax.text(i + width / 2, n_val + 0.05, f'{n_val:.1f}',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')

        ax.set_xticks(x_models)
        ax.set_xticklabels([m[1] for m in models], fontweight='bold')
        ax.set_ylabel(ylabel, fontweight='bold')
        ax.grid(axis='y', alpha=0.25, linestyle=':')
        ax.set_title(ylabel, fontweight='bold', pad=10)

        for i, (model_key, model_label) in enumerate(models):
            kw_row = kw_lookup.get((model_key, metric_col))
            if kw_row is None:
                continue
            eta = kw_row['eta_squared']
            p = kw_row['p_value']
            sig = 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'
            y_top = max(pos_means[i], neg_means[i])
            ax.text(i, y_top + 0.35, f'η² = {eta:.4f}\n({sig})',
                    ha='center', va='bottom', fontsize=9, color='#555555')

    axes[0].annotate(
        'Controversy effect\n(negative > positive)',
        xy=(0, 10.5), xytext=(-0.35, 11.3),
        ha='center', fontsize=10, color='#c0392b',
        arrowprops=dict(arrowstyle='->', color='#c0392b', lw=1.2),
    )
    axes[0].annotate(
        'Support effect\n(positive > negative)',
        xy=(2, 8.9), xytext=(2.35, 11.3),
        ha='center', fontsize=10, color='#16a085',
        arrowprops=dict(arrowstyle='->', color='#16a085', lw=1.2),
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2,
               frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=11)
    fig.suptitle(
        'Positive vs Negative Engagement: Model-Dependent Patterns',
        fontsize=FONT_MIN + 2, fontweight='bold', y=1.08,
    )
    fig.text(
        0.5, -0.02,
        'Neutral comments omitted (lowest engagement in all models). '
        'Medians = 0 for all groups; η² values indicate weak practical effects.',
        ha='center', va='top', fontsize=11,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.92])
    out = os.path.join(OUTPUT_DIR, 'Fig8_v2_focus.png')
    plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {out}")


def create_fig8_final_reverse():
    """Clean focus figure: bars, axis labels, legend, title, medians note only."""
    print("\n=== Creating Fig8_finalReverse.png ===")
    models = [
        ('textblob', 'TextBlob'),
        ('vader', 'VADER'),
        ('transformer', 'Transformer'),
    ]
    metrics = [
        ('like_count', 'Mean Likes'),
        ('reply_count', 'Mean Replies'),
    ]
    colors = {'positive': '#4ecdc4', 'negative': '#ff6b6b'}
    y_limits = {'like_count': 12.0, 'reply_count': 1.12}
    label_pad = {'like_count': 0.15, 'reply_count': 0.04}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    width = 0.34
    x_models = np.arange(len(models))

    for ax, (metric_col, ylabel) in zip(axes, metrics):
        pos_means, neg_means = [], []
        for model_key, _ in models:
            summary = _load_engagement_summary(model_key, metric_col)
            pos_means.append(summary.loc['positive', 'mean'])
            neg_means.append(summary.loc['negative', 'mean'])

        ax.bar(x_models - width / 2, pos_means, width, label='Positive',
               color=colors['positive'], edgecolor='#333333', linewidth=0.8)
        ax.bar(x_models + width / 2, neg_means, width, label='Negative',
               color=colors['negative'], edgecolor='#333333', linewidth=0.8)

        pad = label_pad[metric_col]
        for i, (p_val, n_val) in enumerate(zip(pos_means, neg_means)):
            ax.text(i - width / 2, p_val + pad, f'{p_val:.1f}',
                    ha='center', va='bottom', fontsize=FONT_MIN, fontweight='bold',
                    clip_on=False)
            ax.text(i + width / 2, n_val + pad, f'{n_val:.1f}',
                    ha='center', va='bottom', fontsize=FONT_MIN, fontweight='bold',
                    clip_on=False)

        ymax = y_limits[metric_col]
        ax.set_ylim(0, ymax)
        if metric_col == 'reply_count':
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        else:
            ax.set_yticks(np.arange(0, ymax + 0.1, 2))

        ax.set_xticks(x_models)
        ax.set_xticklabels([m[1] for m in models], fontweight='bold')
        ax.set_ylabel(ylabel, fontweight='bold')
        ax.grid(axis='y', alpha=0.25, linestyle=':')
        ax.set_title(ylabel, fontweight='bold', pad=10)
        ax.tick_params(labelsize=FONT_MIN)
        ax.margins(x=0.08)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2,
               frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=FONT_MIN)
    fig.suptitle(
        'Positive vs Negative Engagement: Model-Dependent Patterns',
        fontsize=FONT_MIN + 2, fontweight='bold', y=1.08,
    )
    fig.text(
        0.5, -0.02,
        'Neutral comments omitted (lowest engagement in all models). '
        'Medians = 0 for all groups.',
        ha='center', va='top', fontsize=FONT_MIN,
    )
    plt.tight_layout(rect=[0, 0.06, 1, 0.92])
    out = os.path.join(OUTPUT_DIR, 'Fig8_finalReverse.png')
    plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {out}")


# ---------------------------------------------------------------------------
# FIG 9: Correlation heatmaps
# ---------------------------------------------------------------------------
def create_fig9():
    print("\n=== Creating Fig9_updated ===")

    df9 = df.copy()
    df9['textblob_score'] = pd.to_numeric(df9.get('polarity_textblob'), errors='coerce')
    df9['vader_score'] = pd.to_numeric(df9.get('compound_vader'), errors='coerce')
    if 'sentiment_transformer' in df9.columns and 'confidence_transformer' in df9.columns:
        df9['distilbert_score'] = df9.apply(
            lambda r: r['confidence_transformer'] if r['sentiment_transformer'] == 'positive'
            else -r['confidence_transformer'] if r['sentiment_transformer'] == 'negative'
            else np.nan, axis=1)
    else:
        df9['distilbert_score'] = np.nan

    corr_cols = {
        'TextBlob': 'textblob_score',
        'VADER': 'vader_score',
        'DistilBERT': 'distilbert_score',
        'Likes': 'like_count',
        'Replies': 'reply_count',
    }
    corr_data = df9[[v for v in corr_cols.values()]].dropna()
    corr_data = corr_data.rename(columns={v: k for k, v in corr_cols.items()})

    corr_spearman = corr_data.corr(method='spearman')
    corr_pearson = corr_data.corr(method='pearson')

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    annot_kw = {'size': FONT_MIN, 'weight': 'bold'}

    sns.heatmap(corr_spearman, annot=True, fmt='.3f', cmap='coolwarm', center=0,
                square=True, linewidths=1.0, ax=axes[0], vmin=-1, vmax=1, annot_kws=annot_kw)
    axes[0].set_title('Spearman Correlation Matrix\n(For Skewed Distributions)',
                      fontweight='bold', pad=15)
    axes[0].set_xlabel('Variable', fontweight='bold')
    axes[0].set_ylabel('Variable', fontweight='bold')
    axes[0].tick_params(labelsize=FONT_MIN)

    sns.heatmap(corr_pearson, annot=True, fmt='.3f', cmap='coolwarm', center=0,
                square=True, linewidths=1.0, ax=axes[1], vmin=-1, vmax=1, annot_kws=annot_kw)
    axes[1].set_title('Pearson Correlation Matrix\n(Linear Relationships)',
                      fontweight='bold', pad=15)
    axes[1].set_xlabel('Variable', fontweight='bold')
    axes[1].set_ylabel('Variable', fontweight='bold')
    axes[1].tick_params(labelsize=FONT_MIN)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, 'Fig9_updated.png')
    plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {out}")


# ---------------------------------------------------------------------------
# FIG 13: Emotion-engagement forest plot (two panels)
# ---------------------------------------------------------------------------
EMOTIONS_8 = [
    'surprise', 'excitement', 'fear', 'disappointment',
    'admiration', 'curiosity', 'amusement', 'confusion',
]

COLOR_SIG = '#2166AC'
COLOR_NS_LINE = '#bbbbbb'
COLOR_NS_EDGE = '#999999'
DOT_SIZE = 80


def _is_significant(row):
    """CI does not cross zero."""
    if str(row.get('significant', '')).strip().lower() == 'yes':
        return True
    lo, hi = row['ci_lower'], row['ci_upper']
    return not (lo <= 0 <= hi)


def create_fig13():
    print("\n=== Creating Fig13_final ===")
    reg_path = os.path.join(PROJECT_ROOT, 'outputs', 'emotion_analysis', 'tables',
                            'emotion_engagement_regression.csv')
    if not os.path.exists(reg_path):
        reg_path = os.path.join(PROJECT_ROOT, 'outputs', 'tables', 'emotion_engagement_regression.csv')
    if not os.path.exists(reg_path):
        raise FileNotFoundError(f"Regression table not found: {reg_path}")

    reg_df = pd.read_csv(reg_path)
    likes_df = reg_df[
        (reg_df['engagement_metric'] == 'like_count') &
        (reg_df['emotion'].isin(EMOTIONS_8))
    ].copy()
    replies_df = reg_df[
        (reg_df['engagement_metric'] == 'reply_count') &
        (reg_df['emotion'].isin(EMOTIONS_8))
    ].copy()

    # Sort by Likes coefficient descending; same order in both panels
    likes_df = likes_df.sort_values('slope', ascending=False)
    emotion_order = likes_df['emotion'].tolist()
    replies_df = replies_df.set_index('emotion').loc[emotion_order].reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    y_pos = np.arange(len(emotion_order))
    y_labels = [e.capitalize() for e in emotion_order]

    panel_configs = [
        (axes[0], likes_df, 'Emotion Associations with Likes'),
        (axes[1], replies_df, 'Emotion Associations with Replies'),
    ]

    for ax, subset, title in panel_configs:
        for i, (_, row) in enumerate(subset.iterrows()):
            sig = _is_significant(row)
            if sig:
                ax.plot([row['ci_lower'], row['ci_upper']], [i, i],
                        color=COLOR_SIG, linewidth=2.5, alpha=0.9, zorder=1)
                ax.scatter([row['slope']], [i], s=DOT_SIZE, color=COLOR_SIG,
                             edgecolors='none', zorder=3)
            else:
                ax.plot([row['ci_lower'], row['ci_upper']], [i, i],
                        color=COLOR_NS_LINE, linewidth=2.0, alpha=0.9, zorder=1)
                ax.scatter([row['slope']], [i], s=DOT_SIZE, facecolors='white',
                             edgecolors=COLOR_NS_EDGE, linewidths=1.5, zorder=3)

        ax.axvline(0, color='black', linestyle='--', linewidth=1.2, alpha=0.5, zorder=0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(y_labels, fontsize=FONT_MIN)
        ax.invert_yaxis()  # highest Likes b at top (descending order)
        ax.set_xlabel('Unstandardized Regression Coefficient (b)', fontweight='bold', fontsize=FONT_MIN)
        ax.set_title(title, fontweight='bold', pad=12, fontsize=FONT_MIN)
        ax.tick_params(axis='x', labelsize=FONT_MIN)
        ax.grid(axis='x', alpha=0.25, linestyle=':')

    legend_text = (
        '\u25cf Significant effect on engagement'
        '     '
        '\u25cb Non-significant effect on engagement'
    )
    fig.text(0.5, 0.01, legend_text, ha='center', va='bottom', fontsize=12,
             transform=fig.transFigure)

    fig.suptitle('Emotion-Engagement Regression Coefficients (95% CI)',
                 fontsize=FONT_MIN + 2, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    out = os.path.join(OUTPUT_DIR, 'Fig13_final.png')
    plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {out}")


if __name__ == '__main__':
    create_fig3_reverse()
    create_fig3_final()
    create_fig3()
    create_fig8()
    create_fig9()
    create_fig13()
    print("\nAll updated figures saved to:", OUTPUT_DIR)
