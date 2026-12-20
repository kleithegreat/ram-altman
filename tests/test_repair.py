import copy
import json
import unittest

from bench import repo_session as rs
from bench.check_turns import apply_edit

FILES = {p: f"<<file {i} {p}>>" for i, p in enumerate([*rs.FILES, rs.EXTRA])}
SRC = "def summarize(turns):\n    return {}\n"
FENCED = f"```python\n{SRC}```"
N = len(rs.CASES)
PASS, FAIL = dict(cases=[True] * N, fenced=False), dict(cases=[False] + [True] * (N - 1), fenced=False)
CALL = rs.read_call(rs.EXTRA, "", 999)[0]["tool_calls"]
MODES = ("feedback", "review", "edit", "auto")


def msg(label, content):
    return dict(role="assistant", content=content, reasoning_content=f"why-{label}")


def run(mode, results, out=None, **replies):
    seen, graded = out or ([], [])
    replies = {"code": (msg("code", FENCED), "stop"), "repair": (msg("repair", SRC), "stop"), **replies}

    def ask(label, messages):
        seen.append((label, copy.deepcopy(messages)))
        return copy.deepcopy(replies.get(label, (msg(label, json.dumps(rs.ANSWERS.get(label))), "stop")))

    def grade(label, content):
        graded.append((label, content))
        return copy.deepcopy(results[label])
    rs.conversation(FILES, ask, code=True, repair=mode, grade=grade)
    return seen, graded


class Repair(unittest.TestCase):
    def prompt(self, seen):
        self.assertEqual(seen[-1][0], "repair")
        self.assertEqual(seen[-1][1][-1]["role"], "user")
        return seen[-1][1][-1]["content"]

    def test_feedback_lists_only_failed_inputs(self):
        results = dict(cases=[True] * (N - 1) + [False], fenced=False)
        text = self.prompt(run("feedback", {"code": results, "repair": PASS})[0])
        self.assertIn(repr(rs.CASES[-1][0]), text)
        self.assertIn(repr(rs.CASES[-1][1]), text)
        for rows, _ in rs.CASES[:-1]:
            self.assertNotIn(f"summarize({rows!r})", text)
        self.assertNotIn("fence", text.lower())

    def test_review_exposes_no_case_data(self):
        for results in (FAIL, dict(cases=[False] * N, fenced=True)):
            text = self.prompt(run("review", {"code": results, "repair": PASS})[0])
            self.assertNotIn("summarize(", text)
            self.assertNotIn(f"/{N}", text)
            for rows, expected in rs.CASES:
                self.assertNotIn(repr(rows), text)
                self.assertNotIn(repr(expected), text)

    def test_retry_preserves_reasoning_source_and_tools(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                seen, _ = run(mode, {"code": FAIL, "repair": PASS})
                (a, code), (b, repair) = seen[-2:]
                self.assertEqual((a, b), ("code", "repair"))
                self.assertEqual(repair[:-1], code + [msg("code", FENCED)])
                self.assertIn(msg("rewind", json.dumps(rs.ANSWERS["rewind"])), code)
                self.assertEqual(sum(m["role"] == "tool" for m in code), len(FILES))

    def test_fence_only_failure_retries_and_second_result_is_final(self):
        for mode in ("feedback", "review"):
            for second in (PASS, dict(FAIL, fenced=True)):
                with self.subTest(mode=mode, second=second):
                    seen, graded = run(mode, {"code": dict(PASS, fenced=True), "repair": second})
                    self.assertEqual([label for label, _ in seen], [*rs.ANSWERS, "code", "repair"])
                    self.assertEqual(graded, [("code", FENCED), ("repair", SRC)])
                    self.assertNotIn("summarize(", self.prompt(seen))

    def test_edit_skips_fence_only_failure(self):
        for mode in ("edit", "auto"):
            seen, graded = run(mode, {"code": dict(PASS, fenced=True)})
            self.assertEqual((seen[-1][0], graded), ("code", [("code", FENCED)]))

    def test_auto_sends_the_same_request_as_the_selected_control(self):
        for result, mode in ((FAIL, "edit"), (dict(cases=[False]*N, fenced=True), "feedback")):
            answers = {"code": result, "repair": PASS}
            self.assertEqual(run("auto", answers), run(mode, answers))

    def test_edit_requires_one_unambiguous_literal_change(self):
        self.assertEqual(apply_edit("ababa", '{"old":"bab","new":"x"}'), "axa")
        for reply in ('{}', '{"old":"aba","new":"x"}', '{"old":"g","new":"x"}',
                      '{"old":"bab","new":"bab"}', '{"old":"bab","new":true}',
                      '{"old":"bab","old":"a","new":"x"}', '{"old":"","new":"x"}',
                      '{"old":"bab","new":"x","file":"a"}', '```json\n{}\n```'):
            with self.subTest(reply=reply):
                self.assertIsNone(apply_edit("ababa", reply))

    def test_passing_raw_source_does_not_retry(self):
        for mode in MODES:
            seen, graded = run(mode, {"code": PASS}, code=(msg("code", SRC), "stop"))
            self.assertEqual((seen[-1][0], graded), ("code", [("code", SRC)]))

    def test_invalid_responses_fail_before_grading(self):
        bad = [(msg("x", SRC), "length"), ({**msg("x", SRC), "tool_calls": CALL}, "stop"),
               ({**msg("x", SRC), "tool_calls": CALL}, "tool_calls"), (msg("x", " \n\t"), "stop")]
        for mode in MODES:
            for label, before in (("code", []), ("repair", [("code", FENCED)])):
                for reply in bad:
                    with self.subTest(mode=mode, label=label, reply=reply):
                        out = ([], [])
                        with self.assertRaises(ValueError):
                            run(mode, {"code": FAIL, "repair": PASS}, out, **{label: reply})
                        self.assertEqual((out[0][-1][0], out[1]), (label, before))
