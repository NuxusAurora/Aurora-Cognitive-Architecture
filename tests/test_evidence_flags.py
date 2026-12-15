"""Independent field inventory and held-out identities stay out of the trainer."""
import unittest


def row(name, color, other, mark="0"):
    values = [name] + ["0"] * 29
    values[10] = "1"
    values[17] = color
    values[23] = mark
    values[28] = values[29] = other
    return values


class FlagCases(unittest.TestCase):
    def test_ignore_metadata_block_duplicates_and_keep_positions_distinct(self):
        from experiments.evidence_flags import flags
        data = [row(str(i), a, b) for i, (a, b) in enumerate([
            ("red", "red"), ("green", "blue"), ("red", "red"), ("red", "blue")])]
        rows, fields, folds = flags(data)
        self.assertEqual([len(fs) for fs in fields], [2, 2, 2])
        self.assertFalse(fields[0] & fields[1] or fields[1] & fields[2] or fields[0] & fields[2])
        self.assertEqual(len(set(folds.values())), 2)
        keys = list(rows)
        self.assertEqual(folds[keys[0]], folds[keys[2]])
        self.assertEqual(len(rows[keys[0]]), 4)
        for i, item in enumerate(data):
            item[0], item[3], item[7], item[20] = "country" + str(i), str(i + 1), "9", "2"
        self.assertEqual((rows, fields, folds), flags(data))

    def test_oppositions_do_not_cross_fields_and_rare_values_stay_separate(self):
        from experiments.evidence_flags import probes_for
        training = {str(i): {"X" if i < 4 else "Y", "A" if i < 6 else "B"} for i in range(8)}
        held = {"H": {"X", "B", "Z"}}
        qs = probes_for(training, held, [{"X", "Y", "Z"}, {"A", "B"}])
        self.assertEqual([q.cues for q in qs if q.kind == "frequent_field"], [("X", "Y")])
        self.assertEqual([q.cues for q in qs if q.kind == "rare_field"], [("A", "B")])
        self.assertEqual([q.cues for q in qs if q.kind == "novel"], [("B", "X")])
        self.assertEqual(sum(q.kind == "rare" for q in qs), 2)
        self.assertEqual(sum(q.kind == "profile" for q in qs), 1)
        self.assertEqual(sum(q.state == "exclusive" for q in qs), 2)
