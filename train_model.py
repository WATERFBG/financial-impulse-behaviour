"""
ML Model: Financial Impulse Behaviour Detection
Models: Random Forest + Gradient Boosting ensemble
Output: Impulse Risk Score, Behaviour Profile, Nudge Recommendations
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, ConfusionMatrixDisplay)
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# ── 1. Load data ──────────────────────────────────────────────────────────────
df = pd.read_csv('/home/claude/user_features.csv')
print(f"Dataset: {df.shape[0]} users, {df.shape[1]} features")
print(df['impulse_risk_label'].value_counts())

# ── 2. Feature selection ──────────────────────────────────────────────────────
FEATURES = [
    'spend_to_income_ratio', 'impulse_category_ratio', 'late_night_txn_ratio',
    'late_night_spend_ratio', 'weekend_spend_spike', 'eom_surge_ratio',
    'spend_coefficient_variation', 'burst_ratio', 'avg_txn_size',
    'category_concentration', 'txn_count', 'avg_daily_txn', 'unique_categories',
    'age'
]

# Encode social media usage
sm_enc = LabelEncoder()
df['social_enc'] = sm_enc.fit_transform(df['social_media_usage'])
FEATURES.append('social_enc')

X = df[FEATURES].copy()
y_label = df['impulse_risk_label']
y_score = df['impulse_risk_score']

le = LabelEncoder()
y = le.fit_transform(y_label)  # High=0, Low=1, Medium=2

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(f"\nTrain: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ── 3. Models ─────────────────────────────────────────────────────────────────
rf = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=3,
                             class_weight='balanced', random_state=42, n_jobs=-1)
gb = GradientBoostingClassifier(n_estimators=150, max_depth=5, learning_rate=0.08,
                                 subsample=0.8, random_state=42)
ensemble = VotingClassifier(estimators=[('rf', rf), ('gb', gb)], voting='soft')

print("\nTraining Random Forest...")
rf.fit(X_train, y_train)
print("Training Gradient Boosting...")
gb.fit(X_train, y_train)
print("Training Ensemble...")
ensemble.fit(X_train, y_train)

# ── 4. Evaluation ─────────────────────────────────────────────────────────────
for name, model in [('Random Forest', rf), ('Gradient Boosting', gb), ('Ensemble', ensemble)]:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    auc = roc_auc_score(y_test, y_proba, multi_class='ovr')
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='f1_weighted')
    print(f"\n── {name} ──")
    print(f"  AUC (OvR):   {auc:.4f}")
    print(f"  CV F1 mean:  {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

# Use ensemble for final predictions
best_model = ensemble
y_pred_final = best_model.predict(X_test)
y_proba_final = best_model.predict_proba(X_test)
label_names = le.classes_

# ── 5. Visualizations ─────────────────────────────────────────────────────────
COLORS = {'High': '#E63946', 'Medium': '#F4A261', 'Low': '#2A9D8F'}
PRIMARY = '#1D3557'
ACCENT  = '#E63946'
BG      = '#F8F9FA'
plt.rcParams['font.family'] = 'DejaVu Sans'

# Fig 1: Class distribution
fig, ax = plt.subplots(figsize=(7, 4), facecolor=BG)
ax.set_facecolor(BG)
counts = df['impulse_risk_label'].value_counts()
bars = ax.bar(counts.index, counts.values,
              color=[COLORS[c] for c in counts.index], edgecolor='white', linewidth=2)
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
            f'{val:,}\n({val/len(df)*100:.1f}%)', ha='center', va='bottom',
            fontsize=11, fontweight='bold', color=PRIMARY)
ax.set_title('Impulse Risk Label Distribution', fontsize=14, fontweight='bold', color=PRIMARY)
ax.set_xlabel('Risk Level', fontsize=12); ax.set_ylabel('Number of Users', fontsize=12)
ax.spines[['top','right']].set_visible(False)
plt.tight_layout(); plt.savefig('/home/claude/fig1_distribution.png', dpi=150, bbox_inches='tight')
plt.close()

# Fig 2: Feature Importance (RF)
importances = rf.feature_importances_
feat_imp = pd.DataFrame({'feature': FEATURES, 'importance': importances}).sort_values('importance', ascending=True)
feat_labels = {
    'spend_to_income_ratio': 'Spend / Income Ratio',
    'impulse_category_ratio': 'Impulse Category Ratio',
    'late_night_txn_ratio': 'Late Night Txn Ratio',
    'late_night_spend_ratio': 'Late Night Spend Ratio',
    'weekend_spend_spike': 'Weekend Spend Spike',
    'eom_surge_ratio': 'End-of-Month Surge',
    'spend_coefficient_variation': 'Spend Volatility (CV)',
    'burst_ratio': 'Spending Burst Ratio',
    'avg_txn_size': 'Avg Transaction Size',
    'category_concentration': 'Category Concentration',
    'txn_count': 'Total Transactions',
    'avg_daily_txn': 'Avg Daily Transactions',
    'unique_categories': 'Unique Categories',
    'age': 'Age',
    'social_enc': 'Social Media Usage',
}
feat_imp['label'] = feat_imp['feature'].map(feat_labels)

fig, ax = plt.subplots(figsize=(9, 6), facecolor=BG)
ax.set_facecolor(BG)
colors = [ACCENT if v > feat_imp['importance'].quantile(0.7) else PRIMARY for v in feat_imp['importance']]
bars = ax.barh(feat_imp['label'], feat_imp['importance'], color=colors, edgecolor='white')
ax.set_title('Feature Importance (Random Forest)', fontsize=14, fontweight='bold', color=PRIMARY)
ax.set_xlabel('Importance Score', fontsize=12)
ax.spines[['top','right']].set_visible(False)
plt.tight_layout(); plt.savefig('/home/claude/fig2_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()

# Fig 3: Confusion Matrix
fig, ax = plt.subplots(figsize=(6, 5), facecolor=BG)
cm = confusion_matrix(y_test, y_pred_final)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_names)
disp.plot(ax=ax, colorbar=False, cmap='Blues')
ax.set_title('Confusion Matrix – Ensemble Model', fontsize=13, fontweight='bold', color=PRIMARY)
plt.tight_layout(); plt.savefig('/home/claude/fig3_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()

# Fig 4: Risk Score Distribution by label
fig, ax = plt.subplots(figsize=(8, 4), facecolor=BG)
ax.set_facecolor(BG)
for lbl, col in COLORS.items():
    subset = df[df['impulse_risk_label'] == lbl]['impulse_risk_score']
    ax.hist(subset, bins=30, alpha=0.65, color=col, label=lbl, edgecolor='white')
ax.set_title('Impulse Risk Score Distribution by Category', fontsize=14, fontweight='bold', color=PRIMARY)
ax.set_xlabel('Risk Score (0–100)', fontsize=12); ax.set_ylabel('Count', fontsize=12)
ax.legend(title='Risk Level', fontsize=11)
ax.spines[['top','right']].set_visible(False)
plt.tight_layout(); plt.savefig('/home/claude/fig4_score_distribution.png', dpi=150, bbox_inches='tight')
plt.close()

# Fig 5: Spending behaviour heatmap by risk level
fig, ax = plt.subplots(figsize=(9, 5), facecolor=BG)
heat_features = ['spend_to_income_ratio', 'impulse_category_ratio', 'eom_surge_ratio',
                  'burst_ratio', 'late_night_spend_ratio', 'weekend_spend_spike']
heat_labels_map = {
    'spend_to_income_ratio': 'Spend/Income',
    'impulse_category_ratio': 'Impulse Category',
    'eom_surge_ratio': 'EOM Surge',
    'burst_ratio': 'Burst Ratio',
    'late_night_spend_ratio': 'Late Night Spend',
    'weekend_spend_spike': 'Weekend Spike',
}
heat_data = df.groupby('impulse_risk_label')[heat_features].mean()
heat_data = (heat_data - heat_data.min()) / (heat_data.max() - heat_data.min())
heat_data.columns = [heat_labels_map[c] for c in heat_data.columns]
heat_data = heat_data.loc[['Low', 'Medium', 'High']]
sns.heatmap(heat_data, annot=True, fmt='.2f', cmap='RdYlGn_r', ax=ax,
            linewidths=0.5, cbar_kws={'label': 'Normalised Mean Value'})
ax.set_title('Behavioural Feature Heatmap by Risk Level', fontsize=14, fontweight='bold', color=PRIMARY)
ax.set_ylabel('Risk Level', fontsize=12)
plt.tight_layout(); plt.savefig('/home/claude/fig5_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()

# Fig 6: ROC curves (One-vs-Rest per class)
from sklearn.preprocessing import label_binarize
y_test_bin = label_binarize(y_test, classes=list(range(3)))
fig, ax = plt.subplots(figsize=(7, 5), facecolor=BG)
ax.set_facecolor(BG)
auc_colors = [COLORS['High'], COLORS['Low'], COLORS['Medium']]
for i, (cls, col) in enumerate(zip(label_names, auc_colors)):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba_final[:, i])
    auc_val = roc_auc_score(y_test_bin[:, i], y_proba_final[:, i])
    ax.plot(fpr, tpr, color=col, lw=2.5, label=f'{cls} (AUC={auc_val:.3f})')
ax.plot([0,1],[0,1], '--', color='gray', lw=1.5, label='Random')
ax.set_xlabel('False Positive Rate', fontsize=12); ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves – Ensemble Model (OvR)', fontsize=14, fontweight='bold', color=PRIMARY)
ax.legend(fontsize=11); ax.spines[['top','right']].set_visible(False)
plt.tight_layout(); plt.savefig('/home/claude/fig6_roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()

print("\nAll figures saved!")

# ── 6. Nudge recommendation engine ────────────────────────────────────────────
def generate_nudge(row):
    nudges = []
    if row['spend_to_income_ratio'] > 0.8:
        nudges.append("⚠️ You're spending over 80% of income — consider a monthly budget cap.")
    if row['impulse_category_ratio'] > 0.5:
        nudges.append("🎮 High spending in impulse categories. Try a 24-hour rule before non-essential purchases.")
    if row['eom_surge_ratio'] > 1.8:
        nudges.append("📅 End-of-month binge detected. Set up an auto-transfer to savings on payday.")
    if row['late_night_spend_ratio'] > 0.25:
        nudges.append("🌙 Late-night spending makes up a large share. Consider disabling purchase notifications after 10PM.")
    if row['burst_ratio'] > 4.0:
        nudges.append("💥 Spending spike detected. Review your largest transactions this month.")
    if not nudges:
        nudges.append("✅ Great spending behaviour! Keep maintaining healthy financial habits.")
    return ' | '.join(nudges)

df['recommended_nudge'] = df.apply(generate_nudge, axis=1)

# Save sample predictions
sample_out = df[['user_id','age','income_bucket','social_media_usage',
                  'impulse_risk_score','impulse_risk_label','recommended_nudge']].sample(20, random_state=42)
sample_out.to_csv('/home/claude/sample_predictions.csv', index=False)

# Save model performance summary
from sklearn.metrics import f1_score, accuracy_score
metrics_summary = {}
for name, model in [('Random Forest', rf), ('Gradient Boosting', gb), ('Ensemble', ensemble)]:
    yp = model.predict(X_test)
    metrics_summary[name] = {
        'accuracy': round(accuracy_score(y_test, yp), 4),
        'f1_weighted': round(f1_score(y_test, yp, average='weighted'), 4),
        'auc_ovr': round(roc_auc_score(y_test, model.predict_proba(X_test), multi_class='ovr'), 4),
    }
metrics_df = pd.DataFrame(metrics_summary).T
metrics_df.to_csv('/home/claude/model_metrics.csv')
print("\nModel metrics:")
print(metrics_df)
print("\nDone! All outputs saved.")
