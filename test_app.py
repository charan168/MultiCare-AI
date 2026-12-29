import unittest

from streamlit.testing.v1 import AppTest

from model import DATASETS, load, train


class LabTests(unittest.TestCase):
    def test_models(self):
        for name in DATASETS:
            model, x, test, y, cats, matrix = train(name)
            self.assertTrue(x.index.intersection(test.index).empty)
            self.assertEqual(matrix.sum(), len(y))
            self.assertEqual(set(model.predict(test)), {0, 1})
            self.assertFalse(test.dropna().empty)
            self.assertNotIn("id", x)
        self.assertGreater(load("Diabetes")[0].Insulin.isna().sum(), 0)
        self.assertEqual(load("Kidney disease")[1].sum(), 250)

    def test_demo(self):
        app = AppTest.from_file("app.py", default_timeout=30).run()
        self.assertFalse(app.exception)
        app.button[0].click().run()
        self.assertTrue(any("Predicted class" in s.value for s in app.subheader))
        app.selectbox[0].select(1).run()
        self.assertFalse(any("Predicted class" in s.value for s in app.subheader))
        for name in DATASETS:
            app.radio[0].set_value(name).run()
            self.assertFalse(app.exception)
            app.button[0].click().run()
            self.assertTrue(any("Predicted class" in s.value for s in app.subheader))

    def test_heart_classifier(self):
        model, x, test, y, _, matrix = train("Heart disease")
        self.assertIsNone(model.steps[-1][1].class_weight)
        self.assertEqual((len(x), len(test)), (241, 61))
        self.assertGreaterEqual(matrix.trace(), 48)
        self.assertLessEqual(matrix[1, 0], 4)
