"""Held-out summarize(turns) regression cases, never shown to the model; compare floats approximately."""
if __package__:
    from .turn_cases import r
else:
    from turn_cases import r
HOLDOUT = [
    # empty-string key with three rows next to "x"; "": 6000/50, p95 at 0.95 of [10, 20]
    ([r("", 30, 10, 5, 40.0, 20.0),
      r("x", 10, 0, 3, 20.0, None),
      r("", 10, 30, 3, 10.0, 10.0),
      r("", 0, 0, 1, 5.0, None, False),
      r("x", 0, 30, 0, 0.0, 5.0)],
     {"": {"turns": 3, "reuse": 0.5, "decode_tps": 120.0, "p95_ms": 19.5},
      "x": {"turns": 2, "reuse": 0.75, "decode_tps": 100.0, "p95_ms": 5.0}}),
    # whitespace-only key vs non-ASCII key; ms=0 and n=1 rows gated out of decode
    ([r(" ", 8, 2, 11, 200.0, 7.0),
      r("鍵", 2, 8, 6, 50.0, None),
      r(" ", 0, 0, 2, 0.0, 3.0),
      r("鍵", 5, 5, 1, 25.0, 9.0)],
     {" ": {"turns": 2, "reuse": 0.2, "decode_tps": 50.0, "p95_ms": 6.8},
      "鍵": {"turns": 2, "reuse": 0.65, "decode_tps": 100.0, "p95_ms": 9.0}}),
    # interleaved warmups; n=0 with ms>0 and ms=0 with n>1 rows count for turns/reuse/p95 only
    ([r("a", 4, 4, 0, 30.0, 12.0),
      r("a", 100, 0, 9, 10.0, 1.0, True),
      r("b", 6, 2, 5, 0.0, None),
      r("a", 2, 6, 7, 40.0, None),
      r("b", 50, 50, 20, 5.0, 2.0, True),
      r("b", 0, 8, 3, 40.0, 4.0),
      r("a", 0, 0, 2, 0.0, 6.0, False),
      r("b", 4, 0, 0, 15.0, 0.0)],
     {"a": {"turns": 3, "reuse": 0.625, "decode_tps": 150.0, "p95_ms": 11.7},
      "b": {"turns": 3, "reuse": 0.5, "decode_tps": 50.0, "p95_ms": 3.8}}),
    # p95 at index 4.75 of [5, 20, 30, 50, 70, 100]; decode 18000/240 with a 0.5 ms row
    ([r("q", 10, 0, 4, 30.0, 30.0),
      r("q", 0, 10, 2, 0.5, None),
      r("q", 3, 1, 8, 50.0, 5.0),
      r("q", 0, 0, 1, 10.0, 100.0),
      r("q", 1, 1, 2, 2000.0, 9999.0, True),
      r("q", 5, 5, 6, 120.0, 50.0),
      r("q", 2, 2, 0, 0.0, 20.0),
      r("q", 7, 1, 3, 39.5, None),
      r("q", 0, 4, 5, 0.0, 70.0)],
     {"q": {"turns": 8, "reuse": 0.46, "decode_tps": 75.0, "p95_ms": 92.5}}),
]
