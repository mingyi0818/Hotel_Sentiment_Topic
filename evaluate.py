"""
evaluate.py - separate evaluation script for metrics reporting
"""
import os, sys, json, csv, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from cfg import TBL_DIR, RES_DIR

def load_and_summarize():
    """load all result CSVs and generate summary"""
    summary = {}

    comp = pd.read_csv(os.path.join(TBL_DIR, "comparison_results.csv"))
    print("=== Comparison Results ===")
    for metric in ['cv', 'npmi', 'diversity', 'sent_acc', 'sent_f1']:
        sub = comp[comp['metric'] == metric].copy()
        sub = sub.sort_values('mean', ascending=False)
        print(f"\n{metric}:")
        for _, row in sub.iterrows():
            if row['std'] > 0:
                print(f"  {row['method']}: {row['mean']:.4f} +/- {row['std']:.4f}")
            else:
                print(f"  {row['method']}: {row['mean']:.4f}")
        summary[metric] = sub.to_dict('records')

    if os.path.exists(os.path.join(TBL_DIR, "ablation_results.csv")):
        abl = pd.read_csv(os.path.join(TBL_DIR, "ablation_results.csv"))
        print("\n=== Ablation Results ===")
        for metric in ['cv', 'npmi', 'sent_acc']:
            sub = abl[abl['metric'] == metric].copy()
            sub = sub.sort_values('mean', ascending=False)
            print(f"\n{metric}:")
            for _, row in sub.iterrows():
                print(f"  {row['ablation']}: {row['mean']:.4f} +/- {row['std']:.4f}")

    if os.path.exists(os.path.join(TBL_DIR, "statistical_tests.csv")):
        stat = pd.read_csv(os.path.join(TBL_DIR, "statistical_tests.csv"))
        print("\n=== Statistical Tests ===")
        for _, row in stat.iterrows():
            sig = "***" if row['p_value'] < 0.001 else "**" if row['p_value'] < 0.01 else "*" if row['p_value'] < 0.05 else "n.s."
            print(f"  {row['comparison']} ({row['metric']}): t={row['t_statistic']:.4f}, p={row['p_value']:.6f} {sig}")

    if os.path.exists(os.path.join(TBL_DIR, "sensitivity_results.csv")):
        sens = pd.read_csv(os.path.join(TBL_DIR, "sensitivity_results.csv"))
        print("\n=== Sensitivity Analysis ===")
        for param in sens['param'].unique():
            sub = sens[sens['param'] == param]
            print(f"\n{param}:")
            for _, row in sub.iterrows():
                print(f"  value={row['value']}: cv={row['cv']:.4f}")

    # save full summary
    with open(os.path.join(RES_DIR, "experiment_summary.json"), 'w') as f:
        json.dump(summary, f, indent=2, default=str)

    return summary

if __name__ == "__main__":
    load_and_summarize()
