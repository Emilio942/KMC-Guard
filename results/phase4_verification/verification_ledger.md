# Phase 4 — Unified Scientific Verification Ledger

| ID | Area | Status | Quantitative Evidence |
|---|---|---|---|
| C1 | Formal Theory & Code Integrity | **CONFIRMED** | 9/9 Z3 PASS; 0/1,020,000 violations in src/kmc.py; Ville false-reject 0.0055..0.0120 <= 0.025 across 5 null distributions (10,000 streams) |
| C2 | Theorem 7 (Tangent-Plane Collapse) | **CONFIRMED** | 20 seeds (r=8, d=32): m=1 collapse=0.0624 95% CI [0.0449, 0.0846], W_rev/W_fwd=10.10x, p=9.54e-07 |
| C3 | Real-World Gating (2D CNN + 20,640 California Housing) | **REFINED & CONFIRMED** | Cal-BubbleCrash: W1=-0.3548 vs Auto=-0.0007 (p=9.54e-07); Overall 13 shifts x 20 seeds (260 runs): AlwaysOn=-0.1355, Auto-v1=+0.0490, Audited-KMC=+0.0662, Auto-v2=+0.0692 (75% of Oracle +0.0923) |
| C4 | Tool: PySINDy + Safe-PySINDy Guard (15 seeds x 7 ODEs) | **CONFIRMED** | Duffing +0.300 vs Oracle +0.028; VanDerPol +0.329 vs +0.004; Lorenz-Med +0.811 vs +0.134; Pendulum-LargeFourier +0.501 (all p=3.05e-5); Pendulum-PolyMisspec Safe +0.104 > Raw +0.076 (p=0.047) |
| C5 | Tools: PhySO vs SymRegg vs pykan (Multi-Seed + Hard F1) | **CONFIRMED** | F1-Standard (8 PhySO / 15 SymRegg): PhySO 400x_med=0.9698, Z3=100% vs SymRegg 400x_med=-21.6115, Z3=60%; F1-HardNonlinear: PhySO R2_mean=0.9808, 400x_med=0.9828 vs SymRegg 400x_med=-41.7572 (p=2.45e-05) vs pykan 400x_med=-61629.3631, crash=40% |
| C6 | End-to-End Clean Reproducibility | **CONFIRMED** | 4/4 clean subprocess re-runs passed |
