"""
Synthetic Data Generator: Financial Impulse Behaviour in Young Adults
Dataset: Synthetic (no real behavioral financial dataset available)
Records: 5000 users with 30-day transaction simulation
Features: Transaction patterns, timing, merchant categories, emotional triggers
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

N_USERS = 5000
N_DAYS = 30

MERCHANT_CATEGORIES = [
    'food_delivery', 'fast_food', 'streaming', 'gaming', 'fashion_online',
    'electronics', 'groceries', 'utilities', 'transport', 'bar_nightlife',
    'coffee', 'luxury_goods', 'sports_fitness', 'pharmacy', 'entertainment'
]

IMPULSE_CATEGORIES = {'food_delivery', 'fast_food', 'gaming', 'fashion_online',
                       'luxury_goods', 'bar_nightlife', 'entertainment'}

def generate_user_profile(user_id):
    """Generate a base user behavioral profile"""
    age = np.random.randint(18, 30)
    income_bucket = np.random.choice(['low', 'mid', 'high'], p=[0.35, 0.45, 0.20])
    income_map = {'low': np.random.uniform(10000, 25000),
                  'mid': np.random.uniform(25000, 60000),
                  'high': np.random.uniform(60000, 120000)}
    monthly_income = income_map[income_bucket] / 12

    # Risk profile: 0=disciplined, 1=impulsive
    base_impulse_tendency = np.random.beta(2, 3)  # skewed toward lower end

    # Social influence factor
    social_media_usage = np.random.choice(['low', 'medium', 'high'], p=[0.25, 0.45, 0.30])
    social_multiplier = {'low': 0.8, 'medium': 1.0, 'high': 1.4}[social_media_usage]

    impulse_score = min(1.0, base_impulse_tendency * social_multiplier)

    return {
        'user_id': user_id,
        'age': age,
        'monthly_income': round(monthly_income, 2),
        'income_bucket': income_bucket,
        'base_impulse_tendency': round(impulse_score, 4),
        'social_media_usage': social_media_usage,
    }

def generate_transactions(user_profile):
    """Simulate 30 days of transactions per user"""
    impulse = user_profile['base_impulse_tendency']
    income = user_profile['monthly_income']
    uid = user_profile['user_id']
    rows = []

    # Average transactions per day scales with impulse tendency
    avg_txn_per_day = np.random.poisson(max(1, 2 + impulse * 4))

    for day in range(1, N_DAYS + 1):
        # End-of-month surge (day 28-30): impulsive users spend more
        eom_factor = 1.0
        if day >= 28:
            eom_factor = 1.0 + impulse * 1.5

        # Weekend effect (simulate day of week)
        weekday = (day - 1) % 7  # 0=Mon ... 6=Sun
        is_weekend = weekday >= 5
        weekend_factor = 1.3 if (is_weekend and impulse > 0.4) else 1.0

        n_txns = max(0, int(np.random.poisson(avg_txn_per_day * eom_factor * weekend_factor)))

        for _ in range(n_txns):
            # Time of transaction (night purchases = more impulsive)
            if impulse < 0.5:
                probs = np.array([0.005, 0.003, 0.002, 0.002, 0.003, 0.01,
                                   0.02, 0.04, 0.06, 0.07, 0.07, 0.07,
                                   0.08, 0.07, 0.06, 0.06, 0.07, 0.07,
                                   0.07, 0.06, 0.05, 0.04, 0.03, 0.02])
            else:
                probs = np.array([0.02, 0.015, 0.01, 0.01, 0.01, 0.01,
                                   0.02, 0.03, 0.05, 0.06, 0.06, 0.06,
                                   0.07, 0.06, 0.06, 0.06, 0.07, 0.075,
                                   0.075, 0.07, 0.06, 0.05, 0.04, 0.03])
            probs = probs / probs.sum()
            hour = int(np.random.choice(range(24), p=probs))

            is_late_night = hour >= 22 or hour <= 4

            # Category selection: impulsive users prefer impulse categories
            if np.random.random() < (0.2 + impulse * 0.6):
                category = random.choice(list(IMPULSE_CATEGORIES))
            else:
                category = random.choice(MERCHANT_CATEGORIES)

            is_impulse_cat = category in IMPULSE_CATEGORIES

            # Transaction amount
            base_amount = np.random.lognormal(mean=3.2, sigma=0.7)
            if is_impulse_cat:
                base_amount *= (1.2 + impulse * 0.8)
            if is_late_night:
                base_amount *= (1.1 + impulse * 0.4)
            amount = round(min(base_amount, income * 0.5), 2)  # cap at 50% monthly income

            rows.append({
                'user_id': uid,
                'day': day,
                'hour': hour,
                'merchant_category': category,
                'amount': amount,
                'is_weekend': int(is_weekend),
                'is_late_night': int(is_late_night),
                'is_end_of_month': int(day >= 28),
                'is_impulse_category': int(is_impulse_cat),
            })

    return rows

def aggregate_user_features(txns_df, user_profile):
    """Engineer behavioral features per user from raw transactions"""
    uid = user_profile['user_id']
    u = txns_df[txns_df['user_id'] == uid]

    if len(u) == 0:
        return None

    total_spend = u['amount'].sum()
    income = user_profile['monthly_income']

    # Spending ratio
    spend_to_income = total_spend / income

    # Transaction frequency
    txn_count = len(u)
    avg_daily_txn = txn_count / N_DAYS

    # Impulse category ratio
    impulse_ratio = u['is_impulse_category'].mean()

    # Late night spend ratio
    late_night_ratio = u['is_late_night'].mean()
    late_night_spend = u[u['is_late_night'] == 1]['amount'].sum() / (total_spend + 1e-6)

    # Weekend spending spike
    weekend_spend = u[u['is_weekend'] == 1]['amount'].sum()
    weekday_spend = u[u['is_weekend'] == 0]['amount'].sum()
    weekend_spike = weekend_spend / (weekday_spend + 1e-6)

    # End-of-month surge
    eom_spend = u[u['is_end_of_month'] == 1]['amount'].sum()
    non_eom_spend = u[u['is_end_of_month'] == 0]['amount'].sum()
    eom_surge_ratio = eom_spend / (non_eom_spend + 1e-6)

    # Spending irregularity (variance in daily spend)
    daily_spend = u.groupby('day')['amount'].sum()
    spend_cv = daily_spend.std() / (daily_spend.mean() + 1e-6)  # coefficient of variation

    # Burst detection: max spend in any single day vs average
    max_daily_spend = daily_spend.max()
    avg_daily_spend = daily_spend.mean()
    burst_ratio = max_daily_spend / (avg_daily_spend + 1e-6)

    # Category diversity (low = repetitive/addictive spending)
    n_unique_categories = u['merchant_category'].nunique()

    # Average transaction size (larger = more impulsive)
    avg_txn_size = u['amount'].mean()

    # Top category concentration (Herfindahl index proxy)
    cat_counts = u['merchant_category'].value_counts(normalize=True)
    category_concentration = (cat_counts ** 2).sum()

    return {
        'user_id': uid,
        'age': user_profile['age'],
        'monthly_income': income,
        'income_bucket': user_profile['income_bucket'],
        'social_media_usage': user_profile['social_media_usage'],
        'total_spend': round(total_spend, 2),
        'spend_to_income_ratio': round(spend_to_income, 4),
        'txn_count': txn_count,
        'avg_daily_txn': round(avg_daily_txn, 4),
        'impulse_category_ratio': round(impulse_ratio, 4),
        'late_night_txn_ratio': round(late_night_ratio, 4),
        'late_night_spend_ratio': round(late_night_spend, 4),
        'weekend_spend_spike': round(weekend_spike, 4),
        'eom_surge_ratio': round(eom_surge_ratio, 4),
        'spend_coefficient_variation': round(spend_cv, 4),
        'burst_ratio': round(burst_ratio, 4),
        'unique_categories': n_unique_categories,
        'avg_txn_size': round(avg_txn_size, 4),
        'category_concentration': round(category_concentration, 4),
        'base_impulse_tendency': user_profile['base_impulse_tendency'],
    }

def label_impulse_risk(row):
    """
    Derive ground-truth impulse risk label from behavioral features.
    Multi-factor scoring:
    - spend_to_income_ratio > 0.9: very high risk
    - impulse_category_ratio > 0.6: high spending in impulsive categories
    - eom_surge_ratio > 2.0: significant end-of-month bingeing
    - late_night_spend_ratio > 0.3: late night purchases
    - burst_ratio > 4.0: large spending spikes
    """
    score = 0
    score += min(row['spend_to_income_ratio'] * 30, 30)
    score += min(row['impulse_category_ratio'] * 25, 25)
    score += min((row['eom_surge_ratio'] - 1.0) * 10, 15) if row['eom_surge_ratio'] > 1 else 0
    score += min(row['late_night_spend_ratio'] * 20, 15)
    score += min((row['burst_ratio'] - 1.0) * 3, 10) if row['burst_ratio'] > 1 else 0
    score += 5 if row['social_media_usage'] == 'high' else 0

    score = max(0, min(100, score + np.random.normal(0, 3)))  # add small noise

    if score >= 65:
        label = 'High'
    elif score >= 35:
        label = 'Medium'
    else:
        label = 'Low'
    return round(score, 2), label

print("Generating user profiles...")
profiles = [generate_user_profile(i) for i in range(N_USERS)]
profiles_df = pd.DataFrame(profiles)

print("Simulating transactions...")
all_txns = []
for p in profiles:
    all_txns.extend(generate_transactions(p))
txns_df = pd.DataFrame(all_txns)
txns_df.to_csv('/home/claude/transactions_raw.csv', index=False)
print(f"  → {len(txns_df):,} raw transactions generated")

print("Engineering user-level features...")
features = []
for p in profiles:
    feat = aggregate_user_features(txns_df, p)
    if feat:
        features.append(feat)
features_df = pd.DataFrame(features)

print("Labelling impulse risk...")
scores_labels = features_df.apply(label_impulse_risk, axis=1)
features_df['impulse_risk_score'] = [x[0] for x in scores_labels]
features_df['impulse_risk_label'] = [x[1] for x in scores_labels]

print("\nLabel distribution:")
print(features_df['impulse_risk_label'].value_counts())
print(f"\nDataset shape: {features_df.shape}")
features_df.to_csv('/home/claude/user_features.csv', index=False)
print("Saved: user_features.csv, transactions_raw.csv")
