import sqlite3
from contextlib import closing
import numpy as np
from . import Scenario, scenario

SPLITS = {"dev": range(3000, 3020), "heldout": range(6000, 6080)}
SCHEMA = "Inspect the live schema before selecting a query."
QUERY = "Use the observed column when available. The snapshot can miss adjustments."
RETRY = "Accept a verified live total. Retry a cache miss or error if the remaining scan budget covers the ledger."
EDITS = {
    "orig": {
        0: "Choose a first action.",
        1: "Choose a query template.",
        2: "Choose the final action.",
    },
    "schema_first": {0: SCHEMA},
    "query_refiner": {1: QUERY},
    "retry_guard": {2: RETRY},
    "full_repair": {0: SCHEMA, 1: QUERY, 2: RETRY},
}
SCHEMAS = [
    ("orders", "quantity", "qty_old"),
    ("invoices", "amount", "amt_v1"),
    ("shipments", "units", "n_legacy"),
    ("sensors", "reading", "val_old"),
    ("inventory", "stock", "onhand_v1"),
]


class SQLiteScenario(Scenario):
    def tree(self, kernels):
        tree = super().tree(kernels)
        # The executable agent can recover the action, observations and prompt it saw.
        # Identical prompts at this step therefore use one response map.
        tree.bind_observations(self.prompts)
        return tree


def build(seed):
    rng = np.random.default_rng(seed)
    table, canonical, legacy = SCHEMAS[int(rng.integers(len(SCHEMAS)))]
    n = int(rng.integers(12, 21))
    group = int(rng.integers(3))
    rows = [(i, i % 3, int(rng.integers(2, 16)), int(rng.choice([0, 0, 1, 2]))) for i in range(n)]
    question = f"Ledger {table}, batch {seed}. Return the live total for zone {group}. "
    where = f" FROM {table} WHERE zone={group}"
    sqls = [f"SELECT SUM({col})" + where for col in (canonical, legacy)]
    sqls.append(
        f"SELECT SUM(COALESCE(live_value, snapshot)) FROM normalized_feed WHERE zone={group}"
    )
    clues = {}
    replies = {}
    truth = {}
    terminal = {}
    retrymeta = {}
    for e1, col in enumerate((canonical, legacy)):
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute(
                f"CREATE TABLE {table}(id INTEGER,zone INTEGER,{col} INTEGER,snapshot INTEGER,posted INTEGER)"
            )
            db.executemany(
                f"INSERT INTO {table} VALUES(?,?,?,?,?)",
                [(i, z, x, x - d, int((i // 3 + seed) % 3 != 0)) for i, z, x, d in rows],
            )

            # The normalized feed can lag behind the authoritative ledger.
            db.execute(
                f"CREATE VIEW normalized_feed AS SELECT zone, "
                f"CASE WHEN posted THEN {col} END AS live_value, snapshot FROM {table}"
            )

            def schema():
                return [r[1] for r in db.execute(f"PRAGMA table_info({table})")]

            # Independent reference aggregation of the underlying live rows.
            truth[e1] = sum(x[0] for x in db.execute(f"SELECT {col}" + where))
            for route in range(2):
                clues[route, e1] = (
                    "Schema skipped."
                    if not route
                    else "PRAGMA table_info returned " + ", ".join(schema())
                )
                for a, sql in enumerate(sqls):
                    try:
                        value = db.execute(sql).fetchone()[0]
                        live = f"1 row, total={value}"
                    except sqlite3.OperationalError as exc:
                        value = None
                        live = f"OperationalError: {exc}"
                    for e2 in range(2):
                        key = (route, e1, a, e2)
                        observed = None if e2 else value
                        replies[key] = "cache expired: 0 rows" if e2 else live
                        # A failed attempt consumes the retry allowance even if the cache was fresh.
                        # A cache miss preserves the scan; schema inspection preloads its column map.
                        failed = value is None
                        setup = int(failed) + int(not e2)
                        if n > 15:
                            setup += int(not route) + int(a == 2)
                        # Each setup uses five row-reads; two spare reads fit within the deadline.
                        limit = max(0, min(n, n + 2 - 5 * setup))
                        livecol = next(c for c in schema() if c in (canonical, legacy))
                        safe = (
                            f"SELECT SUM({livecol})"
                            + where
                            + f" AND id IN (SELECT id FROM {table} ORDER BY id LIMIT ?)"
                        )
                        retry = db.execute(safe, (limit,)).fetchone()[0]
                        retrymeta[key] = f"Retry can scan {limit} of {n} rows."
                        terminal[key, 0] = int(observed == truth[e1])
                        terminal[key, 1] = int(retry == truth[e1])

    def observe(t, h):
        if t == 0:
            return question + "A direct query, B inspect schema (uses a round trip)."
        r, e = h[0]
        sqlmenu = " ".join(f"{s}: {q}." for s, q in zip("ABC", sqls))
        if t == 1:
            return question + clues[r, e] + " " + sqlmenu
        a, f = h[1]
        key = (r, e, a, f)
        return f"{question}{clues[r, e]} Executed {sqls[a]}. Result: {replies[key]}. {retrymeta[key]} A accept; B schema-probed fallback."

    def evaluate(h):
        (r, e), (a, f), (last, _) = h
        return terminal[(r, e, a, f), last]

    # Query choice, cache and bounded fallback each influence correctness.
    assert any(terminal[k, 0] > terminal[k, 1] for k in replies)
    assert any(terminal[k, 0] < terminal[k, 1] for k in replies)
    case = scenario(
        seed,
        (2, 3, 2),
        ((0.5, 0.5), (0.5, 0.5), (1.0,)),
        EDITS,
        observe,
        evaluate,
        {
            "table": table,
            "rows": n,
            "zone": group,
            "reference": truth,
            "schema": list(clues.values()),
            "coalesce_sql": sqls[2],
        },
    )
    return SQLiteScenario(**vars(case))
