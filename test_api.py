import json
import subprocess
import unittest

from api import app
from export import export
from service import SLUGS, bundle


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_browser_and_api_match_sklearn(self):
        for slug in SLUGS:
            data = export(slug)
            js = """
            import {classify} from './web/forest.mjs'
            import {readFileSync} from 'node:fs'
            const model = JSON.parse(readFileSync(0,'utf8'))
            console.log(JSON.stringify(model.samples.map(row=>classify(model,row))))
            """
            browser = json.loads(subprocess.check_output(
                ["node", "--input-type=module", "-e", js], input=json.dumps(data).encode()))
            path = f"/api/v1/{slug}"
            samples = self.client.get(path).json["samples"]
            for row, expected in zip(samples, browser, strict=True):
                response = self.client.post(path + "/predict", json=row)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json["prediction"], expected["prediction"])
                self.assertEqual(response.json["bins"], expected["bins"])
                self.assertEqual(sum(expected["bins"]), 200)
                self.assertAlmostEqual(response.json["score"], expected["score"], places=12)

    def test_validation(self):
        path = "/api/v1/diabetes/predict"
        sample = bundle("diabetes")[1]["samples"][0]
        for value in [True, None, "30", -5, 999, 20.5, float("nan"), [], {}]:
            self.assertEqual(self.client.post(path, json=dict(sample, Age=value)).status_code, 422)
        for data in [[], {}, dict(sample, extra=True)]:
            self.assertEqual(self.client.post(path, json=data).status_code, 422)
        self.assertEqual(self.client.post(path, data="x").status_code, 415)
        self.assertEqual(self.client.post(path, json="x"*17000).status_code, 413)
        self.assertEqual(self.client.get("/api/v1/missing").status_code, 404)
        self.assertGreater(self.client.get("/metrics").json["errors"], 0)
        self.assertEqual(self.client.get("/health").json["status"], "ok")
        with self.client.get("/") as home:
            self.assertEqual(home.status_code, 200)
