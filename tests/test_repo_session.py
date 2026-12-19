import copy
import json
import unittest

from bench import repo_session as rs

EXPECTED = {"repo": [9, 18080, 600], "tool": 3, "follow": 42, "edit": 16, "repeat": 16, "rewind": 8}
ALL = [*rs.FILES, rs.EXTRA]
FILES = {p: f"<<marker {i} {p}>>" for i, p in enumerate(ALL)}
CALL = rs.read_call(rs.EXTRA, "", 999)[0]["tool_calls"]
BAD = {"wrong": lambda m: ({**m, "content": "0"}, "stop"),
       "wrapped": lambda m: ({**m, "content": f"[{m['content']}]"}, "stop"),
       "prose": lambda m: ({**m, "content": f"Answer: {m['content']}"}, "stop"),
       "quoted": lambda m: ({**m, "content": json.dumps(m["content"])}, "stop"),
       "cut": lambda m: ({**m, "content": m["content"][:-1]}, "stop"),
       "length": lambda m: (m, "length"),
       "tool": lambda m: ({**m, "tool_calls": CALL}, "stop"),
       "tool_finish": lambda m: ({**m, "tool_calls": CALL}, "tool_calls")}


def reply(label):
    return dict(role="assistant", content=json.dumps(EXPECTED[label]), reasoning_content=f"why-{label}")


def run(seen, bad=None, mutate=None):
    def ask(label, messages):
        seen[label] = copy.deepcopy(messages)
        msg = reply(label)
        return mutate(msg) if label == bad else (msg, "stop")
    rs.conversation(FILES, ask)


class RepoSession(unittest.TestCase):
    def exchanges(self, history):
        paths, ids = [], []
        for i, m in enumerate(history):
            for call in m.get("tool_calls", []):
                self.assertEqual(call["function"]["name"], "read_file")
                ids.append(call["id"])
                paths.append(json.loads(call["function"]["arguments"])["path"])
                reply = dict(role="tool", tool_call_id=ids[-1], content=FILES[paths[-1]])
                self.assertEqual(history[i + 1], reply)
        self.assertTrue(len(set(ids)) == len(ids) == sum(m["role"] == "tool" for m in history))
        return paths

    def test_transcript_shape_and_branches(self):
        s = {}
        run(s)
        self.assertEqual(list(s), list(EXPECTED))
        self.assertEqual([m["role"] for m in s["repo"]],
                         ["user", *["assistant", "tool"] * len(rs.FILES), "assistant", "user"])
        for label, h in s.items():
            self.assertEqual(self.exchanges(h), rs.FILES if label == "repo" else ALL)
        n = len(s["repo"]) + 1
        for h in list(s.values())[1:]:
            self.assertEqual(h[:n], s["repo"] + [reply("repo")])
        for label in ("tool", "rewind"):
            self.assertEqual([m["role"] for m in s[label][n:]], ["user", "assistant", "tool"])
        followed = s["tool"] + [reply("tool")]
        for label in ("follow", "edit", "repeat"):
            self.assertEqual(s[label][:-1], followed)
            self.assertEqual(s[label][-1]["role"], "user")
        self.assertNotEqual(s["edit"][-1], s["follow"][-1])
        self.assertEqual(json.dumps(s["edit"]).encode(), json.dumps(s["repeat"]).encode())
        self.assertNotEqual(s["rewind"][-3], s["tool"][-3])
        self.assertEqual(s["rewind"][-2:], s["tool"][-2:])

    def test_bad_replies_fail_on_their_turn(self):
        for label in EXPECTED:
            for name, mutate in BAD.items():
                with self.subTest(label=label, case=name):
                    seen = {}
                    with self.assertRaises(ValueError):
                        run(seen, label, mutate)
                    self.assertEqual(list(seen)[-1], label)

    def test_code_continues_rewound_history(self):
        seen = {}
        def ask(label, messages):
            seen[label] = copy.deepcopy(messages)
            if label == "code":
                return {"content": "def summarize(turns): return {}"}, "stop"
            return reply(label), "stop"
        rs.conversation(FILES, ask, code=True)
        self.assertEqual(seen["code"][:-1], seen["rewind"] + [reply("rewind")])
        self.assertEqual(seen["code"][-1]["role"], "user")
