"""Independent oracle cases for summarize(turns); compare floats approximately."""


def r(s, p, c, n, ms, f=None, w=None):
    row = {"session": s, "prompt_n": p, "cache_n": c, "predicted_n": n,
           "predicted_ms": ms, "first_output_ms": f}
    if w is not None:
        row["warmup"] = w
    return row


CASES = [
    # empty input
    ([], {}),
    # warmup-only sessions vanish entirely
    ([r("w", 100, 0, 10, 100.0, 50.0, True), r("v", 0, 5, 2, 1.0, None, True)], {}),
    # singleton: reuse 10/40, decode 4*1000/40, p95 of one value
    ([r("s", 30, 10, 5, 40.0, 12.5)],
     {"s": {"turns": 1, "reuse": 0.25, "decode_tps": 100.0, "p95_ms": 12.5}}),
    # pooled: reuse 40/160; decode (10+30)*1000/(100+150); n=1 and ms=0 rows gated out
    ([r("p", 10, 30, 11, 100.0, None, False),
      r("p", 50, 10, 31, 150.0),
      r("p", 5, 0, 1, 50.0),
      r("p", 55, 0, 6, 0.0),
      r("p", 1000, 1000, 100, 1.0, 1.0, True)],
     {"p": {"turns": 4, "reuse": 0.25, "decode_tps": 160.0, "p95_ms": None}}),
    # null vs zero: zero latency counts, zero denominators give None, 0/4 reuse is 0.0
    ([r("z", 0, 0, 0, 0.0, 0.0),
      r("z", 0, 0, 0, 0.0, None),
      r("n", 4, 0, 1, 10.0, None)],
     {"z": {"turns": 2, "reuse": None, "decode_tps": None, "p95_ms": 0.0},
      "n": {"turns": 1, "reuse": 0.0, "decode_tps": None, "p95_ms": None}}),
    # interleaved groups with warmups; a: 7000/80, p95 at 3.8 of [10..50];
    # b: 24000/160, p95 at 0.95 of [100, 300]; predicted_n=0 row must not subtract
    ([r("a", 10, 0, 3, 20.0, 40.0),
      r("b", 20, 60, 9, 40.0, 100.0),
      r("a", 0, 10, 2, 10.0, 10.0),
      r("b", 100, 0, 50, 10.0, 1.0, True),
      r("b", 0, 0, 1, 5.0, None),
      r("a", 5, 5, 0, 5.0, 50.0),
      r("a", 0, 100, 2, 1.0, 1000.0, True),
      r("b", 20, 60, 17, 120.0, 300.0),
      r("a", 10, 10, 5, 50.0, 30.0),
      r("a", 15, 15, 1, 0.0, 20.0)],
     {"a": {"turns": 5, "reuse": 0.5, "decode_tps": 87.5, "p95_ms": 48.0},
      "b": {"turns": 3, "reuse": 0.75, "decode_tps": 150.0, "p95_ms": 290.0}}),
    # An empty string is a valid session key.
    ([r("", 1, 1, 3, 20.0, 0.0)],
     {"": {"turns": 1, "reuse": 0.5, "decode_tps": 100.0, "p95_ms": 0.0}}),
]
