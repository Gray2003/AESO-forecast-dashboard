import yaml
with open('config/aeso_current.yaml') as f:
    cfg = yaml.unsafe_load(f)

print('STRATEGY THRESHOLDS:')
print(f'  flat_spike_prob_threshold: {cfg.get("flat_spike_prob_threshold", "NOT SET")}')
print(f'  spread_spike_prob_threshold: {cfg.get("spread_spike_prob_threshold", "NOT SET")}')
print(f'  flat_min_edge: {cfg.get("flat_min_edge", "NOT SET")}')
print(f'  spread_min_edge: {cfg.get("spread_min_edge", "NOT SET")}')
print(f'  flat_buy_signal: {cfg.get("flat_buy_signal", "NOT SET")}')
print(f'  peak_buy_signal: {cfg.get("peak_buy_signal", "NOT SET")}')
