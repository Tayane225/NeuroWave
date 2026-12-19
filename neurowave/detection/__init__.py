"""Part 2 - Conventional detection: SIC baseline, joint ML / bit-wise MAP references
and exact semi-analytic BER expressions."""
from .classical import BitwiseMAPDetector, Detector, JointMLDetector, SICDetector
from .theory import (
    fading_average,
    hamming_table,
    noma_joint_ml_ber,
    noma_perfect_sic_user2_ber,
    noma_sic_ber,
    qam_ber_awgn,
    qam_ser_awgn,
    rayleigh_curve,
)

__all__ = [
    "Detector", "SICDetector", "JointMLDetector", "BitwiseMAPDetector",
    "hamming_table", "qam_ber_awgn", "qam_ser_awgn", "noma_sic_ber", "noma_joint_ml_ber",
    "noma_perfect_sic_user2_ber", "fading_average", "rayleigh_curve",
]
