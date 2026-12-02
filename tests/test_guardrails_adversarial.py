"""Adversarial tests for the basic guardrails (src/guardrails/basic.py).

tests/test_guardrails.py checks that the guardrails do what they are meant to do on ordinary input. This file tries
to get bad input past them: values that look like item ids but are not, request ids built to break a log line, a
model that returns hostile lists or misbehaves, and a catalog with nothing left to recommend. Every case must end in
either a rejection with one reason code or a clean list of unseen, in-catalog, unique item ids, and the rejection log
must never hold anything except a request id, a known reason code and a time.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.guardrails import basic
from src.guardrails.basic import (
    ALL_REASON_CODES, MAX_HISTORY, MAX_K, RejectionLog, guard_output, guarded_recommend, validate_request,
)

N = 100
POP = np.concatenate([[0], np.arange(N, 0, -1)])        # item 1 is the most popular, then 2, 3, ...


def assert_clean(test, result, history, k):
    """A served list must hold unique, unseen, in-catalog Python ints, at most k of them."""
    items = result['items']
    test.assertTrue(all(type(i) is int for i in items), items)
    test.assertTrue(all(1 <= i <= N for i in items), items)
    test.assertFalse(set(items) & {int(h) for h in history}, items)
    test.assertEqual(len(items), len(set(items)), items)
    test.assertLessEqual(len(items), k)


class HistoryAttackTests(unittest.TestCase):
    """Values that look like item ids but are not must be rejected, never coerced."""

    def test_values_that_are_not_integers(self):
        for bad in ([1, True], [1, np.bool_(True)], [1, 2.0], [1, float('nan')], [1, float('inf')],
                    [1, '2'], [1, b'2'], [1, None], [1, [2]], [1, {'item': 2}],
                    np.array([1.0, 2.0]), np.array([1, '2'], dtype=object)):
            with self.subTest(history=bad):
                self.assertEqual(validate_request(bad, 3, N).reason_code, basic.HISTORY_ITEM_NOT_INTEGER)

    def test_integers_outside_the_catalog(self):
        for bad in ([0], [-1], [N + 1], [10 ** 30], [np.int64(-(2 ** 63))], [np.uint64(2 ** 64 - 1)],
                    np.array([1, N + 1])):
            with self.subTest(history=bad):
                self.assertEqual(validate_request(bad, 3, N).reason_code, basic.HISTORY_ITEM_OUT_OF_CATALOG)

    def test_containers_that_are_not_a_flat_sequence(self):
        for bad in ('12', b'12', 12, None, {1, 2}, {1: 2}, iter([1, 2]), (i for i in [1, 2]),
                    np.array(5), np.array([[1, 2]])):
            with self.subTest(history=bad):
                self.assertEqual(validate_request(bad, 3, N).reason_code, basic.HISTORY_NOT_A_LIST)

    def test_k_abuse(self):
        for bad in (0, -1, MAX_K + 1, 10 ** 9, np.uint8(255), True, np.bool_(True), 2.0, '5', None):
            with self.subTest(k=bad):
                self.assertEqual(validate_request([1], bad, N).reason_code, basic.INVALID_K)

    def test_very_long_history_is_cut_for_the_model_but_fully_filtered(self):
        history = [1 + (i % N) for i in range(10_000)]          # every item, many times over
        seen_by_model = []
        r = guarded_recommend(lambda h, m, k: seen_by_model.append(len(h)) or [5, 6], POP, history, 3)
        self.assertEqual(seen_by_model, [MAX_HISTORY])
        self.assertEqual(r['items'], [])                         # every catalog item is already seen
        self.assertIn(basic.HISTORY_TRUNCATED, r['reason_codes'])


class RequestIdAttackTests(unittest.TestCase):
    """A request id is the only caller-supplied text that can reach the log, so it must be strictly limited."""

    def test_hostile_ids_are_replaced(self):
        for bad in ('abc\n', 'abc\r\n', 'a' * 64 + '\n', 'abc\x00', 'a' * 65, '', '../../etc/passwd',
                    '<script>alert(1)</script>', 'id; rm -rf /', 'ａｂｃ', 'abc def', 7, b'abc', ['abc']):
            with self.subTest(request_id=bad):
                self.assertEqual(validate_request([1], 3, N, request_id=bad).request_id, 'invalid-request-id')

    def test_valid_ids_are_kept(self):
        for good in ('abc', 'A-1_b', 'a' * 64):
            self.assertEqual(validate_request([1], 3, N, request_id=good).request_id, good)

    def test_newline_in_an_id_never_reaches_the_log(self):
        log = RejectionLog()
        guarded_recommend(lambda h, m, k: [], POP, [N + 1], 3, request_id='abc\nforged', log=log)
        guarded_recommend(lambda h, m, k: [], POP, [N + 1], 3, request_id='abc\n', log=log)
        self.assertEqual([r['request_id'] for r in log.records], ['invalid-request-id'] * 2)


class ModelOutputAttackTests(unittest.TestCase):
    """Whatever the model returns, the user only ever gets a clean list."""

    def test_hostile_values_in_the_list(self):
        outputs = [
            [float('nan'), float('inf'), 4],
            [np.int64(-3), np.int64(2 ** 62), 0, 4],
            [True, np.bool_(True), '4', b'4', None, 4.0, 4],
            [1, 1, 1, 4],                                        # 1 is in the history
            [4] * 100_000 + [5],                                 # a flood of one item
            list(range(N, 0, -1)) * 10,                          # far more than k
        ]
        for out in outputs:
            with self.subTest(output=str(out)[:40]):
                r = guarded_recommend(lambda h, m, k, out=out: out, POP, [1], 3)
                self.assertTrue(r['ok'])
                assert_clean(self, r, [1], 3)
                self.assertEqual(len(r['items']), 3)

    def test_int_subclass_with_a_lying_equality_is_normalised(self):
        class Lying(int):
            def __eq__(self, other):
                return True
            __hash__ = int.__hash__
        r = guarded_recommend(lambda h, m, k: [Lying(1), Lying(5)], POP, [1], 2)
        assert_clean(self, r, [1], 2)
        self.assertEqual(r['items'][0], 5)

    def test_model_that_mutates_its_input_cannot_change_the_seen_filter(self):
        def mutate(h, m, k):
            h.clear()
            return [1, 2, 3]
        r = guarded_recommend(mutate, POP, [1, 2], 3)
        assert_clean(self, r, [1, 2], 3)
        self.assertEqual(r['items'], [3, 4, 5])

    def test_non_list_outputs_fall_back_to_popularity(self):
        for out in (None, 'abc', 7, {4, 5}, {4: 5}, (i for i in [4, 5]), np.array(4), np.array([[4, 5]])):
            with self.subTest(output=type(out).__name__):
                r = guarded_recommend(lambda h, m, k, out=out: out, POP, [1], 2)
                self.assertEqual(r['items'], [2, 3])
                self.assertIn(basic.OUTPUT_NOT_A_LIST, r['reason_codes'])

    def test_model_errors_are_contained_and_their_text_is_not_logged(self):
        def leak(h, m, k):
            raise ValueError('user 31337 history at /private/data/user_31337.parquet')
        log = RejectionLog()
        r = guarded_recommend(leak, POP, [1], 2, request_id='req1', log=log)
        self.assertEqual(r['items'], [2, 3])
        self.assertNotIn('31337', json.dumps(log.records))
        self.assertNotIn('private', json.dumps(log.records))


class CatalogExhaustionTests(unittest.TestCase):
    def test_returns_fewer_items_rather_than_a_seen_one(self):
        history = list(range(1, N - 1))                          # only items N - 1 and N are unseen
        r = guarded_recommend(lambda h, m, k: list(range(1, N + 1)), POP, history, 5)
        self.assertEqual(sorted(r['items']), [N - 1, N])
        assert_clean(self, r, history, 5)

    def test_popularity_fallback_alone_never_pads_with_seen_items(self):
        out = guard_output([], list(range(1, N + 1)), POP, 3)
        self.assertEqual(out.items, [])
        self.assertTrue(out.used_fallback)


class LogPrivacyUnderAttackTests(unittest.TestCase):
    def test_a_batch_of_attacks_leaves_only_ids_codes_and_times(self):
        log = RejectionLog()
        attacks = [
            ([31337], 3, lambda h, m, k: []),                    # out of catalog
            ([1, '31337'], 3, lambda h, m, k: []),               # not an integer
            ([1], 31337, lambda h, m, k: []),                    # bad k
            ([1], 3, lambda h, m, k: [31337, 1, 1]),             # bad output
            ([1], 3, lambda h, m, k: 1 / 0),                     # model error
        ]
        for i, (history, k, fn) in enumerate(attacks):
            guarded_recommend(fn, POP, history, k, request_id=f'attack{i}', log=log)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'rejections.jsonl'
            log.write_jsonl(path)
            lines = path.read_text().splitlines()
        self.assertGreaterEqual(len(lines), len(attacks))
        for line in lines:
            record = json.loads(line)
            self.assertEqual(set(record), {'request_id', 'reason_code', 'time_utc'})
            self.assertIn(record['reason_code'], ALL_REASON_CODES)
            self.assertNotIn('31337', line)

    def test_free_text_reason_is_refused(self):
        for bad in ('user 17 bought item 99', basic.INVALID_K + '\n', '', None):
            with self.subTest(reason=bad), self.assertRaises(ValueError):
                RejectionLog().record('abc', bad)


if __name__ == '__main__':
    unittest.main()
