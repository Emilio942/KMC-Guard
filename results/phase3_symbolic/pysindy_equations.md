# PySINDy Discovered Governing Equations (Phase 3 — Tool 2)

True ODE: `dq/dt = 1.0000 p`, `dp/dt = -0.6000 p + kappa q - 1.0000 q^3 + 0.3000 u` (with `u = cos(1.2 t)`).

### Case: noise/mode=`0.0`, true $\kappa=-1.0$ (rollout L2=6.722934114828435e-09)
- `dq/dt =  1.0000 p`
- `dp/dt = -1.0000 q + -0.6000 p +  0.3000 u + -1.0000 q^3`

### Case: noise/mode=`0.0`, true $\kappa=+1.0$ (rollout L2=1.4831477999740873e-08)
- `dq/dt =  1.0000 p`
- `dp/dt =  1.0000 q + -0.6000 p +  0.3000 u + -1.0000 q^3`

### Case: noise/mode=`0.01`, true $\kappa=-1.0$ (rollout L2=0.007735408940185316)
- `dq/dt =  0.9936 p`
- `dp/dt = -1.0043 q + -0.5985 p +  0.2909 u + -0.9893 q^3`

### Case: noise/mode=`0.01`, true $\kappa=+1.0$ (rollout L2=0.035299793355470406)
- `dq/dt =  0.9807 p +  0.0869 p^2 u +  0.0968 p u^2`
- `dp/dt =  1.0163 q + -0.5968 p +  0.2936 u + -1.0072 q^3`

### Case: noise/mode=`MISSING_FORCING_LIB`, true $\kappa=-1.0$ (rollout L2=nan)
- `dq/dt =  1.0000 p`
- `dp/dt = -1.1130 q + -0.3160 p +  0.2763 q^2 + -0.1487 q p + -0.2958 p^2 + -0.9264 q^3 + -0.1325 q p^2 + -0.4576 p^3`

### Case: noise/mode=`MISSING_FORCING_LIB`, true $\kappa=+1.0$ (rollout L2=nan)
- `dq/dt =  1.0000 p`
- `dp/dt =  0.7812 q +  0.0938 p +  0.2655 q p + -0.1998 p^2 + -0.8883 q^3 + -0.3469 q^2 p +  0.5420 q p^2 + -0.9791 p^3`

