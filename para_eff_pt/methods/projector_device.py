from __future__ import annotations


def align_ortho_matrix(ortho, device):
    if ortho is None:
        return None
    if isinstance(ortho, (list, tuple)):
        return type(ortho)(align_ortho_matrix(t, device) for t in ortho)
    if getattr(ortho, "device", None) != device:
        return ortho.to(device)
    return ortho
