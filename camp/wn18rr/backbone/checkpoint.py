"""Read legacy type-only weights at the boundary of the native 4D model."""
from collections import OrderedDict
import torch


def migrate_checkpoint(state):
    profile = state["relation_profiles"]
    weight = state["profile_encoder.0.weight"]
    if profile.ndim != 2 or weight.ndim != 2 or profile.shape[1] != weight.shape[1]:
        raise ValueError("Inconsistent relation-type checkpoint tensors")
    if profile.shape[1] == 20:
        if torch.count_nonzero(profile[:, :16]).item() != 0:
            raise ValueError("Expected a WN18RR type-only checkpoint with zero legacy inputs")
        profile = profile[:, 16:]
        weight = weight[:, 16:]
    elif profile.shape[1] != 4:
        raise ValueError("Expected a 4D or legacy 20D type-only checkpoint")
    if not (((profile == 0) | (profile == 1)).all() and (profile.sum(1) == 1).all()):
        raise ValueError("Invalid relation-type indicators")
    migrated = OrderedDict(state)
    if hasattr(state, "_metadata"):
        migrated._metadata = state._metadata
    migrated["relation_profiles"] = profile.contiguous()
    migrated["profile_encoder.0.weight"] = weight.contiguous()
    return migrated
