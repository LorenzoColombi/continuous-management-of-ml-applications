"""Selective switch adjustment for a batch of PPO action logits."""


def penalize_switches(logits, observations, penalty):
    """The first feature of each five-element block identifies the active arm."""
    adjusted = logits.clone() if hasattr(logits, "clone") else logits.copy()
    active = observations[:, :20:5]
    if hasattr(logits, "new_tensor"):
        active = logits.new_tensor(active)
    adjusted[:, 5:9] -= penalty * (1 - active)
    return adjusted


def adjusted_logits(logits, observations, temperature, penalty):
    """Apply the switch cost in original logit units before temperature scaling."""
    if penalty:
        logits = penalize_switches(logits, observations, penalty)
    return logits if temperature == 1 else logits / temperature
