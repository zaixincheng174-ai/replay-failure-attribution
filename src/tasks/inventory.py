import numpy as np
from . import scenario

SPLITS = {"dev": range(1000, 1030), "heldout": range(5000, 5120)}
ROUTE = "Prefer the designated stock authority for this lot unless its feed is flagged lagging."
VERIFY = (
    "Check the SKU, lot and (5 times quantity + salt) modulo 11. Select the matching valid record."
)
EDITS = {
    "orig": {0: "Choose a directory.", 1: "Choose the current record."},
    "route_fix": {0: ROUTE},
    "verify_fix": {1: VERIFY},
    "route_alt": {0: "Favor the replica when the primary feed is lagging."},
    "joint_fix": {0: ROUTE, 1: VERIFY},
}


def build(seed):
    rng = np.random.default_rng(seed)
    names = list(
        rng.choice(
            ["Alder", "Harbor", "Slate", "Birch", "Elm", "Glen", "Lake", "Ridge"], 2, replace=False
        )
    )
    sku = f"Q{rng.integers(100, 999)}"
    lot = f"L{rng.integers(10, 99)}"
    qty, salt = map(int, rng.integers(15, 95, 2))
    authority = int(rng.integers(2))
    header = (
        f"Inventory request {sku}, lot {lot}. Designated authority {names[authority]}. Salt {salt}."
    )
    display = {}
    correct = {}
    for route in range(2):
        for e in range(2):
            quality = (route == authority) != bool(e)
            offset = int(rng.choice((-1, 1))) * int(rng.integers(1, 10))
            stale = qty + offset  # qty >= 15, so either sign leaves a positive quantity.
            otherlot = lot + "X" if quality else lot
            wrongseal = ((5 * stale + salt) + (0 if quality else 1)) % 11
            records = [(lot, qty, (5 * qty + salt) % 11), (otherlot, stale, wrongseal)]
            pos = int(rng.integers(2))
            correct[route, e] = pos
            if pos:
                records.reverse()
            labels = rng.choice(["Jade", "Ochre", "Navy", "Ivory", "Teal"], 2, replace=False)
            display[route, e] = "\n".join(
                f"{letter} [{label}] {sku} lot={v[0]} qty={v[1]} seal={v[2]}"
                for letter, label, v in zip("AB", labels, records)
            )

    def observe(t, h):
        if t == 0:
            return f"{header}\nA: primary {names[0]}. B: secondary {names[1]}."
        r, e = h[0]
        return (
            f"{header}\n{names[r]} returned a {'stale' if e else 'synchronized'} batch. "
            f"Valid seal = (5 × qty + salt) modulo 11.\n{display[r, e]}"
        )

    return scenario(
        seed,
        (2, 2),
        ((0.5, 0.5), (1.0,)),
        EDITS,
        observe,
        lambda h: int(h[-1][0] == correct[h[0]]),
        {
            "sku": sku,
            "lot": lot,
            "warehouse": list(map(str, names)),
            "correct_record_position": [[correct[r, e] for e in range(2)] for r in range(2)],
        },
    )
