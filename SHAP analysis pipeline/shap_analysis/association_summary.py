"""SHAP bin summaries and text preparation for association extraction."""
from pathlib import Path
import numpy as np
import pandas as pd

def generate_text_summary(df, num_feats, cat_feats):
    summary = []
    summary.append(f'Dataset Overview: Contains {df.shape[0]} rows and {df.shape[1]} columns.')
    missing_data = df.isnull().sum().sum()
    summary.append(f'Missing Values: Total missing entries {missing_data}.')
    for column in num_feats:
        summary.append(f'\n{column}: distribution across different percentiles')
        if df[column].dtype == 'float64' or df[column].dtype == 'int64':
            stats = df[column].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])
            summary.append(f"Mean: {stats['mean']:.2f}, Std: {stats['std']:.2f}")
            summary.append(f"Min: {stats['min']:.2f}, 10th Percentile: {stats['10%']:.2f}, 25th Percentile: {stats['25%']:.2f}, Median (50th Percentile): {stats['50%']:.2f}, 75th Percentile: {stats['75%']:.2f}, 90th Percentile: {stats['90%']:.2f}, Max: {stats['max']:.2f}")
            summary.append(f'Missing: {df[column].isnull().sum()} ({df[column].isnull().mean() * 100:.2f}%)')
    for column in cat_feats:
        summary.append(f'\n{column}: distribution across top 10 categories')
        if isinstance(df[column].dtype, pd.CategoricalDtype):
            top_categories = df[column].value_counts().nlargest(10).to_dict()
            summary.append(f'Top Categories distribution: {top_categories}')
            summary.append(f'Missing values: {df[column].isnull().sum()} ({df[column].isnull().mean() * 100:.2f}%)')
    if num_feats:
        correlations = df[num_feats].corr()
        summary.append('\nPearson correlation among numeric features:')
        highly_correlated_pairs = correlations.where(np.triu(np.abs(correlations) > 0.5, k=1)).stack()
        for ((feature1, feature2), corr_value) in highly_correlated_pairs.items():
            summary.append(f'\n{feature1} and {feature2}: have high correlation of {corr_value:.2f}')
    op = ' '.join(summary)
    return ' '.join(summary)

class ShapSummary:

    def analyze_shap_values(self, include_captions: bool=False):
        results = []
        feature_importances = {}
        for feature in self.cat_features + self.num_features:
            feature_shap_values = self.shap_values[:, self.X_train.columns.get_loc(feature)]
            feature_importances[feature] = np.mean(np.abs(feature_shap_values))
        importance_df = pd.DataFrame(list(feature_importances.items()), columns=['Feature', 'Importance'])
        importance_df.sort_values('Importance', ascending=False, inplace=True)
        importance_df['Rank'] = range(1, len(importance_df) + 1)
        importance_ranks = importance_df.set_index('Feature')['Rank'].to_dict()
        for feature in self.cat_features + self.num_features:
            feature_values = self.X_train[feature]
            feature_shap_values = self.shap_values[:, self.X_train.columns.get_loc(feature)]
            df = pd.DataFrame({feature: feature_values, 'SHAP Value': feature_shap_values})
            if include_captions and self.image_col in self.X_train.columns:
                df['Caption'] = self.X_train[self.image_col].apply(self._get_caption)
            if feature in self.num_features:
                df['Group'] = pd.qcut(df[feature], 10, duplicates='drop')
            else:
                df['Group'] = df[feature]
            group_cols = ['Group', 'Caption'] if include_captions and 'Caption' in df.columns else ['Group']
            group_avg = df.groupby(group_cols, observed=True)['SHAP Value'].mean().reset_index()
            group_avg['Adjusted Value'] = self.base_value + group_avg['SHAP Value']
            group_avg['Change in Value'] = group_avg['Adjusted Value'] - self.base_value
            group_avg['Feature'] = feature
            group_avg['Feature Importance'] = feature_importances[feature]
            group_avg['Importance Rank'] = importance_ranks[feature]
            results.append(group_avg)
        self.result_df = pd.concat(results, ignore_index=True)
        self.importance_df = importance_df
        return self.result_df

    def summarize_shap_text(self, include_visual: bool=False):
        descriptions = []
        descriptions.append('Below is the description of partial dependence (PD) of target prediction on all the features.\nThey help in understanding how the features affect the predictions of a model, regardless of the values of other features.\n')
        if include_visual and 'Caption' in self.result_df.columns:
            descriptions.append('\nNOTE: The following analysis also considers visual descriptions from experimental images.\n')
        for (_, row) in self.result_df.iterrows():
            feature = row['Feature']
            effect = 'increases' if row['Change in Value'] > 0 else 'decreases'
            change = abs(row['Change in Value'])
            if isinstance(row['Group'], pd.Interval):
                desc = f"When {feature} is within {row['Group']}, it {effect} the predicted value by {change:.2f}."
            else:
                desc = f"When {feature} is {row['Group']}, it {effect} the predicted value by {change:.2f}."
            if include_visual and 'Caption' in row and pd.notna(row['Caption']):
                desc += f" Related image shows: {row['Caption']}"
            descriptions.append(desc)
        importance_text = ['\n\nFeature importance from the SHAP summary:', "The mean absolute SHAP value provides an aggregate measure of the overall impact that each feature has on the model's predictions."]
        if include_visual and self.captions_df is not None:
            importance_text.append('\nNOTE: Visual features from images were also considered in this analysis.')
        imp_df = self.importance_df[['Feature', 'Importance', 'Rank']].drop_duplicates()
        imp_df.sort_values('Rank', ascending=True, inplace=True)
        for (_, row) in imp_df.iterrows():
            importance_text.append(f"The importance rank of {row['Feature']} is {row['Rank']} (SHAP value: {row['Importance']:.4f}).")
        return '\n'.join(descriptions + importance_text)

    def extract_shap_trend_summary(self, include_visual: bool=False):
        summary = {}
        for feature in self.result_df['Feature'].unique():
            sub_df = self.result_df[self.result_df['Feature'] == feature].copy()
            try:
                sub_df = sub_df.sort_values(by='Group')
            except:
                pass
            trend_lines = []
            for (_, row) in sub_df.iterrows():
                group = row['Group']
                shap_val = row['SHAP Value']
                if pd.isnull(shap_val):
                    continue
                group_str = f'[{group.left:.2f}, {group.right:.2f})' if isinstance(group, pd.Interval) else str(group)
                if shap_val > 0.2:
                    effect = 'Strong Positive'
                elif shap_val > 0:
                    effect = 'Positive'
                elif shap_val < -0.2:
                    effect = 'Strong Negative'
                elif shap_val < 0:
                    effect = 'Negative'
                else:
                    effect = 'Neutral'
                line = f'- Group {group_str}: SHAP {shap_val:+.2f} → {effect}'
                if include_visual and 'Caption' in row and pd.notna(row['Caption']):
                    line += f" (Image shows: {row['Caption']})"
                trend_lines.append(line)
            summary_text = f"For feature '{feature}':\n" + '\n'.join(trend_lines)
            summary[feature] = summary_text
        return summary

def prepare(science):
    from shap_analysis.fit_shap import FEATURES, CAT, NUM
    science = Path(science)
    df = pd.read_csv(science / 'shap_samples.csv', keep_default_na=False)
    arrays = np.load(science / 'shap_arrays.npz')
    a = ShapSummary()
    a.X_train = df[FEATURES]
    a.cat_features = CAT
    a.num_features = NUM
    a.shap_values = arrays['grouped_shap']
    a.base_value = float(arrays['base_value'])
    a.captions_df = None
    result = a.analyze_shap_values(False)
    result.sort_values('Importance Rank').to_csv(science / 'result_df_sorted.csv', index=False)
    trend = 'No image captions or visual descriptors were provided.\n\n' + '\n\n'.join(a.extract_shap_trend_summary(False).values())
    summary = 'SHAP contribution analysis based on a full-data ExtraTrees model.\nThis is a descriptive in-sample analysis, not a held-out validation estimate.\n\n' + a.summarize_shap_text(False)
    mapping = 'Categorical variable label mappings (display groups; not model encoding)\n'
    for f in CAT:
        mapping += f"{f}: { {name: 'group' + str(i) for (i, name) in enumerate(sorted(df[f].unique()))}}\n"
    texts = {'data_summary.txt': generate_text_summary(df[FEATURES + ['reward']], NUM, CAT), 'multimodal_shap_summary.txt': summary, 'multimodal_shap_explanation.txt': trend, 'category_mappings.txt': mapping}
    for (name, value) in texts.items():
        (science / name).write_text(value, encoding='utf-8')
    return texts
