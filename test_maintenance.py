import unittest

import numpy as np

from maintenance import GROUP, TARGET, features, predict, rank_metrics, simulate, split_groups, train


class MaintenanceTests(unittest.TestCase):
    def test_train_validation_test_do_not_share_machines(self):
        frame = simulate(40, 15, 41)
        group_sets = [set(frame.iloc[rows][GROUP]) for rows in split_groups(frame, 41)]
        for first, second in ((0, 1), (0, 2), (1, 2)):
            self.assertFalse(group_sets[first] & group_sets[second])
        self.assertNotIn(TARGET, features(frame).columns)

    def test_trained_artifact_returns_probabilities_and_valid_metrics(self):
        frame = simulate(40, 22, 41)
        artifact, report = train(frame, 41)
        probabilities = predict(artifact, features(frame.head()))
        self.assertTrue(np.all((0 <= probabilities) & (probabilities <= 1)))
        self.assertEqual(sum(report["held_out_test"][report["chosen_model"]]["confusion_matrix"].values()),
                         report["split"]["test"]["rows"])

    def test_rank_metrics_handle_tied_scores(self):
        self.assertEqual(rank_metrics([0, 1], np.array([0.5, 0.5])), (0.5, 0.5))
        self.assertEqual(rank_metrics([0, 1], np.array([0.1, 0.9])), (1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
