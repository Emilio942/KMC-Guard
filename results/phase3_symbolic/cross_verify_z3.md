# Phase 3 — Z3 Formal Audit of Discovered F1-CritRadius Formulas

## SymRegg
- **Formula:** `(0.81060649351641527*Ds - 0.061451647948668609)/L_y`
- **Pole-free on $\mathbb R_+^4$:** `True` (witness: `None`)
- **Globally positive:** `False` (counterexample: `{'L_y': '1', 'Ds': '1/16', 'lam': '1/4', 'alpha': '1', '/0': '[(1, 1) -> 1, else -> 0]'}`)
- **Monotone $\partial/\partial L_y < 0$:** `False` (ce: `{'L_y': '1', 'Ds': '1/16', 'lam': '1/4', 'alpha': '1', '/0': '[(1, 1) -> 1, else -> 0]'}`)
- **Monotone $\partial/\partial \Delta_s > 0$:** `True` (ce: `None`)

## PhySO
- **Formula:** `0.156517642749666*Ds*(3.76378119740275*lam + 3.40190204224431)/L_y`
- **Pole-free on $\mathbb R_+^4$:** `True` (witness: `None`)
- **Globally positive:** `True` (counterexample: `None`)
- **Monotone $\partial/\partial L_y < 0$:** `True` (ce: `None`)
- **Monotone $\partial/\partial \Delta_s > 0$:** `True` (ce: `None`)

## SymRegg(gen=2000)
- **Formula:** `(0.5923105493728154*Ds - 0.023747069047318936*L_y + 0.5923105493728154*lam)/L_y`
- **Pole-free on $\mathbb R_+^4$:** `True` (witness: `None`)
- **Globally positive:** `False` (counterexample: `{'L_y': '1', 'Ds': '1/128', 'lam': '1/32', 'alpha': '1', '/0': '[(1, 1) -> 1, else -> 0]'}`)
- **Monotone $\partial/\partial L_y < 0$:** `True` (ce: `None`)
- **Monotone $\partial/\partial \Delta_s > 0$:** `True` (ce: `None`)

## pykan
- **Formula:** `0.294224994095662*Ds + 0.100520563097626*L_y - 0.0140238583418921*alpha + 0.257738135286586*lam + (0.139983610852988*Ds - 0.373771001644908*L_y + 0.0220889786613065*alpha + 0.233108725173786*lam + 0.202955355408584)*(0.174281896326975*Ds - 0.00819368520298179*L_y + 0.000473986753195046*alpha + 0.195`
- **Note:** `Non-rational (transcendental op exp); checked numerically on 100k grid`

