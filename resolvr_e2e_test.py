"""Scratch file for a Resolvr end-to-end integration test.

Added on a throwaway branch (resolvr-e2e-test) solely to give a real PR review
comment something concrete to point at. Safe to delete along with this branch.
"""


def add_tip_percentage(bill_total, tip_percentage=10):
    # confirmation-mode e2e check
    tip = bill_total * (tip_percentage / 100)
    return bill_total + tip
