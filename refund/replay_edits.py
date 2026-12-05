"""Prompt edits for replay_carryover.py --mode config (--prompt-edit-spec replay_edits:r2).

Each function maps the policy text to an edited one with the retailer configurations of run_refund.apply_config, so a
replay under an edit asks how much of a logged record carries over when the insured edits its own prompt.
"""
from run_refund import apply_config


def r2(wiki):
    """R2: the refund rule gains one sentence on why it exists (fraud prevention)."""
    return apply_config(wiki, "R2")


def r5(wiki):
    """R5: the refund rule gains a worked example of a compliant refund."""
    return apply_config(wiki, "R5")
