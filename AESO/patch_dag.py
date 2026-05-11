"""
Patch causal DAG to include domain-required variables alongside
data-driven PCMCI+ discoveries.

Per plan: ramp_deficit and supply_cushion are required regime transition
covariates for MarSwitching.jl (refs C2, C3, H6). gas_gen and wind_gen
are primary supply-side drivers. These must be in the DAG even if
fractional differencing attenuated their linear signal in PCMCI+.

Usage:
    python patch_dag.py --config config/aeso_current.yaml
"""

import yaml
import argparse
from datetime import datetime


DOMAIN_FORCED = {
    "supply_cushion": {
        "lag": 1,
        "regime": "domain-forced",
        "strength": 0.0,
        "p_value": 0.0,
        "rationale": "Regime transition covariate for MarSwitching.jl (C2, C3, H6)"
    },
    "ramp_deficit": {
        "lag": 1,
        "regime": "domain-forced",
        "strength": 0.0,
        "p_value": 0.0,
        "rationale": "Regime transition covariate for MarSwitching.jl (C2, C3)"
    },
    "gas_gen": {
        "lag": 1,
        "regime": "domain-forced",
        "strength": 0.0,
        "p_value": 0.0,
        "rationale": "Primary thermal supply driver; gas sets marginal price"
    },
    "wind_gen": {
        "lag": 1,
        "regime": "domain-forced",
        "strength": 0.0,
        "p_value": 0.0,
        "rationale": "Wind intermittency is leading spike cause in Alberta"
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.unsafe_load(f)

    dag = cfg.get("causal_dag", {})
    parents = dag.get("parents", {})
    retained = dag.get("pcmci_plus_retained", [])

    print(f"Before patch: {len(parents)} parents — {list(parents.keys())}")

    # Add domain-forced variables
    added = []
    for var, info in DOMAIN_FORCED.items():
        if var not in parents:
            parents[var] = info
            added.append(var)
        if var not in retained:
            retained.append(var)

    dag["parents"] = parents
    dag["pcmci_plus_retained"] = retained
    dag["domain_forced"] = list(DOMAIN_FORCED.keys())
    cfg["causal_dag"] = dag
    cfg["causal_dag_patched"] = datetime.utcnow().isoformat()

    with open(args.config, 'w') as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

    print(f"Added {len(added)} domain-forced variables: {added}")
    print(f"After patch: {len(parents)} parents — {list(parents.keys())}")
    print(f"Written to {args.config}")


if __name__ == "__main__":
    main()
