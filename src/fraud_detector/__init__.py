"""
Customs Fraud Detector
======================

ML-powered fraud detection system for customs trade declarations.
Combines rule-based screening with ensemble ML models to flag suspicious shipments.
"""

import os as _os

# scikit-learn and XGBoost each ship their own libgomp. With the default
# (active) wait policy, idle threads of one runtime spin while the other
# works; on a 4-vCPU VM a 100-tree XGBoost fit took ~25 s instead of ~0.3 s
# with scikit-learn loaded in the same process. PASSIVE avoids the spin. It
# must be set before either runtime loads; an explicit user value wins.
_os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

__version__ = "0.3.1"
__author__ = "Shahin Hasanov"
