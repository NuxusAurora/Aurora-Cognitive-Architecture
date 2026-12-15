"""Training rows only may carry labels into the optional diagnostic readout."""
import unittest

import torch


class LabelStudy(unittest.TestCase):
    def test_hidden_targets_never_participate_in_features_or_splits(self):
        from experiments.evidence_labels import panel
        for dataset, width, columns in (("zoo", 18, (5, 6, 17)), ("flags", 30, (7, 8, 22))):
            with self.subTest(dataset=dataset):
                records = [[str(i), *(["0"] * (width - 1))] for i in range(15)]
                for i, row in enumerate(records):
                    row[13] = str(i % (2 if dataset == "flags" else 4))
                original = panel(records, dataset)
                for i, row in enumerate(records):
                    for k in columns:
                        row[k] = str(i % 2)
                after = panel(records, dataset)
                self.assertEqual(original[:2], after[:2])
                self.assertNotEqual(original[2], after[2])

    def test_independent_outputs_can_predict_zero_one_or_two_labels(self):
        from experiments.evidence_labels import predict
        torch.set_num_threads(1)
        examples = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
        classes = [set(), {"b"}, {"a"}, {"a", "b"}]
        baseline = examples.clone()
        found = predict(examples.repeat(4, 1), classes * 4, examples)
        self.assertEqual(classes, found)
        self.assertTrue(torch.equal(baseline, examples))
        self.assertEqual([set()] * 4, predict(examples, [set()] * 4, examples))

    def test_no_holdout_statistics_or_labels_in_the_probe(self):
        from experiments.evidence_labels import predict
        torch.set_num_threads(1)
        train = torch.tensor([[1., 0.], [0., 1.], [0., 1.]])
        labels = [{"a"}, {"b"}, {"b"}]
        first = predict(train, labels, train[:1])
        extended = predict(train, labels, torch.tensor([[1., 0.], [1.e5, -1.e5]]))
        self.assertEqual(first, extended[:1])

    def test_recovering_one_label_is_not_an_exact_multiple_hit(self):
        from experiments.evidence_labels import counts
        result = counts([{"a", "b"}, {"b"}, set()], [{"a"}, {"b"}, set()])
        self.assertEqual((result["total"], result["exact"], result["multiple"]), (3, 2, 1))
        self.assertEqual(result["multiple_exact"], 0)
        self.assertEqual(result["empty_true"], 1)
        self.assertEqual(result["omitted"], 1)
        with self.assertRaises(AssertionError):
            counts([{"a"}], [])
