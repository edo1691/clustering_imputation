"""Shared human-facing model labels; identifiers remain unchanged."""
METHOD_LABELS = {"baseline": "Baseline", "constrained_kmeans": "CC", "constrained_coclustering": "CCC", "robust_constrained_coclustering": "RCCC", "robust_coclustering": "RCCC", "kmeans": "KMeans", "spectral_coclustering": "Spectral"}

def display_label(method):
    return METHOD_LABELS.get(method, method)
