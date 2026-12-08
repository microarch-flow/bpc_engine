"""Exercise the viewer through the same HTTP API used by its model selector."""

from __future__ import annotations

import json
import unittest
from graphlib import TopologicalSorter
from http.client import HTTPConnection
from threading import Thread
from xml.etree import ElementTree

from model_viewer.server import create_server


MODELS = ("qwen3-8b", "glm-5.2", "glm-5.3")


def inputs_to(module, node_id):
    return {source for source, destination in module["edges"] if destination == node_id}


class ModelViewerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = create_server("127.0.0.1", 0)
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def get(self, path):
        host, port = self.server.server_address
        connection = HTTPConnection(host, port, timeout=5)
        try:
            connection.request("GET", path)
            response = connection.getresponse()
            return response.status, response.getheader("Content-Type", ""), response.read()
        finally:
            connection.close()

    def get_json(self, path):
        status, content_type, body = self.get(path)
        self.assertEqual(status, 200, path)
        self.assertEqual(content_type.partition(";")[0], "application/json", path)
        return json.loads(body)

    def test_switching_models_loads_their_own_catalogs(self):
        listing = self.get_json("/api/models")["models"]
        names = {entry["id"]: entry["name"] for entry in listing}
        self.assertLessEqual(set(MODELS), names.keys())
        self.assertEqual(len({names[key] for key in MODELS}), len(MODELS))
        for model_id in (*MODELS, "qwen3-8b"):
            with self.subTest(model=model_id):
                model = self.get_json("/api/models/" + model_id)
                self.assertEqual(model["id"], model_id)
                self.assertEqual(model["name"], names[model_id])
                source_urls = [src["url"].lower() for src in model["sources"]]
                self.assertTrue(any(model_id in url for url in source_urls),
                                f"Missing checkpoint-specific source for {model_id}")
                self.assertEqual(model["modules"][0]["id"], "overview")

    def test_drilldowns_resolve_and_each_graph_is_acyclic(self):
        for model_id in MODELS:
            model = self.get_json("/api/models/" + model_id)
            modules = {m["id"]: m for m in model["modules"]}
            self.assertEqual(len(modules), len(model["modules"]))
            links = {}
            for module_id, module in modules.items():
                with self.subTest(model=model_id, module=module_id):
                    ids = {node["id"] for node in module["nodes"]}
                    self.assertTrue(ids)
                    self.assertEqual(len(ids), len(module["nodes"]))
                    targets = {n["target"] for n in module["nodes"] if n.get("target")}
                    self.assertLessEqual(targets, modules.keys())
                    links[module_id] = targets

                    order = TopologicalSorter()
                    for node_id in ids:
                        order.add(node_id)
                    endpoints = set()
                    for source, dest in module["edges"]:
                        self.assertIn(source, ids)
                        self.assertIn(dest, ids)
                        endpoints.update((source, dest))
                        order.add(dest, source)
                    self.assertEqual(set(order.static_order()), ids)
                    if len(ids) > 1:
                        self.assertEqual(endpoints, ids, "disconnected node")

            visited, pending = set(), ["overview"]
            while pending:
                module_id = pending.pop()
                if module_id not in visited:
                    visited.add(module_id)
                    pending.extend(links[module_id])
            self.assertEqual(visited, modules.keys(), f"{model_id}: unreachable module")

    def modules(self, model_id):
        return {m["id"]: m for m in self.get_json("/api/models/" + model_id)["modules"]}

    def test_qwen_gqa_heads_and_value_path(self):
        modules = self.modules("qwen3-8b")
        block = {n["id"]: n for n in modules["block"]["nodes"]}
        self.assertEqual(block["attention"]["target"], "gqa")
        self.assertEqual(block["ffn"]["target"], "ffn")
        gqa = modules["gqa"]
        tensors = {n["id"]: n["shape"] for n in gqa["nodes"]}
        self.assertEqual(tensors["x"], "[T, 4096]")
        self.assertEqual(tensors["q"], "[T, 32, 128]")
        self.assertEqual(tensors["kcache"], "[L, 8, 128]")
        self.assertEqual(tensors["vcache"], "[L, 8, 128]")
        self.assertEqual(inputs_to(gqa, "score"), {"q", "kcache"})
        self.assertEqual(inputs_to(gqa, "weighted"), {"p", "vcache"})
        widths = {n["id"]: n["shape"] for n in modules["ffn"]["nodes"]}
        self.assertEqual(widths["G"], "[T, 12288]")
        self.assertEqual(widths["Wd"], "[12288, 4096]")

    def test_glm_drilldowns_and_shared_cache(self):
        for model_id in ("glm-5.2", "glm-5.3"):
            with self.subTest(model=model_id):
                self.assert_glm_mla_graphs(self.modules(model_id))

    def assert_glm_mla_graphs(self, modules):
        overview = {n["id"]: n for n in modules["overview"]["nodes"]}
        self.assertEqual(overview["dense"]["target"], "layer-dense")
        self.assertEqual(overview["sparse"]["target"], "layer-moe")
        for layer_id, attention, ffn in (
            ("layer-dense", "mla", "ffn-dense"),
            ("layer-moe", "mla-shared", "moe"),
        ):
            layer = modules[layer_id]
            targets = {n["id"]: n["target"] for n in layer["nodes"]}
            self.assertEqual(targets["attn"], attention)
            self.assertEqual(targets["ffn"], ffn)
            self.assertEqual(inputs_to(layer, "add2"), {"r", "u"})

        full, shared = modules["mla"], modules["mla-shared"]
        self.assertEqual(inputs_to(full, "indexer"), {"x", "cq", "cos", "ipast", "visible"})
        self.assertEqual(inputs_to(full, "j"), {"indexer"})
        self.assertEqual(inputs_to(full, "inew"), {"indexer"})
        shared_nodes = {n["id"]: n for n in shared["nodes"]}
        self.assertNotIn("indexer", shared_nodes)
        self.assertEqual(shared_nodes["j"]["kind"], "input")
        self.assertEqual(inputs_to(shared, "j"), set())

        for mla in (full, shared):
            nodes = {n["id"]: n for n in mla["nodes"]}
            self.assertEqual(nodes["qc"]["shape"], "[T, 64, 192]")
            self.assertEqual(nodes["qr"]["shape"], "[T, 64, 64]")
            self.assertEqual(nodes["c"]["shape"], "[L, 512]")
            self.assertEqual(nodes["kr"]["shape"], "[L, 64]")
            self.assertEqual(nodes["c"]["kind"], "cache")
            self.assertEqual(nodes["kr"]["kind"], "cache")
            for output, sources in {
                "down": {"x", "wqa"}, "cq": {"normq"}, "qc": {"up"}, "qr": {"ropeq"},
                "kvproj": {"x", "wkv"}, "append": {"past", "cnew", "krnew"},
                "qa": {"absorb"}, "absorb": {"qc", "wk"}, "c": {"append"}, "kr": {"append"},
                "attn": {"qa", "qr", "c", "kr", "j"}, "s": {"attn"},
                "gmask": {"visible", "j"}, "mask": {"gmask"},
                "norm": {"s", "mask"}, "p": {"norm"}, "aggregate": {"p", "c", "j"},
                "u": {"aggregate"}, "vup": {"u", "wv"}, "o": {"vup"},
                "outproj": {"o", "wo"}, "y": {"outproj"},
            }.items():
                with self.subTest(module=mla["id"], output=output):
                    self.assertEqual(inputs_to(mla, output), sources)

    def test_glm_value_aggregation_reads_the_correct_cache_branch(self):
        modules = self.modules("glm-5.2")
        absorbed = modules["absorbed"]
        explicit = modules["explicit"]
        self.assertEqual(inputs_to(absorbed, "gather"), {"c", "kr", "j"})
        # Only the selected latent (cs) is a Value; the positional Key (ks) feeds scoring.
        self.assertEqual(inputs_to(absorbed, "sum"), {"p", "cs"})
        self.assertEqual(inputs_to(absorbed, "vup"), {"u", "wv"})
        self.assertEqual(inputs_to(explicit, "vup"), {"c", "wv"})
        self.assertEqual(inputs_to(explicit, "sum"), {"p", "v"})

    def test_glm_shares_token_indices_and_routes_experts_independently(self):
        modules = self.modules("glm-5.2")
        for layer in (3, 4, 5):
            self.assertEqual(inputs_to(modules["indexshare"], f"b{layer}"), {f"h{layer}", "j2"})
        self.assertEqual(inputs_to(modules["dsa"], "topk"), {"f", "mask"})
        moe = modules["moe"]
        tensors = {n["id"]: n["shape"] for n in moe["nodes"]}
        self.assertEqual(tensors["s"], "[T, 256]")
        self.assertEqual(tensors["ids"], "[T, 8]")
        self.assertEqual(inputs_to(moe, "choose"), {"s", "bias"})
        self.assertEqual(inputs_to(moe, "scale"), {"s", "ids"})
        self.assertEqual(inputs_to(moe, "combine"), {"ye", "map", "weights"})
        self.assertEqual(inputs_to(moe, "shared"), {"x"})

    def test_equations_are_structured_mathml(self):
        math_tag = "{http://www.w3.org/1998/Math/MathML}"
        for model_id in MODELS:
            modules = self.modules(model_id)
            tags = set()
            for module in modules.values():
                for node in module["nodes"]:
                    if not node["formula"]:
                        continue
                    with self.subTest(model=model_id, module=module["id"], node=node["id"]):
                        root = ElementTree.fromstring("<root>" + node["formula"] + "</root>")
                        tags.update(el.tag for el in root.iter())
                        equations = root.findall(".//" + math_tag + "math")
                        self.assertTrue(equations)
                        self.assertTrue(all(len(equation) for equation in equations))
            # Fractions, radicals and bounded sums must be MathML structures,
            # not text wrapped in a single <math> tag.
            self.assertLessEqual({math_tag + tag for tag in ("msqrt", "mfrac", "munderover")}, tags)
            if model_id == "qwen3-8b":
                module, node_id, width = "overview", "final_norm", "4096"
            else:
                module, node_id, width = "mla", "normq", "2048"
            rms = next(n for n in modules[module]["nodes"] if n["id"] == node_id)
            expr = ElementTree.fromstring("<root>" + rms["formula"] + "</root>")
            for tag in ("msqrt", "mfrac", "munderover"):
                self.assertIsNotNone(expr.find(".//" + math_tag + tag))
            self.assertIn(width, list(expr.itertext()))

    def test_static_assets_are_served_with_correct_types(self):
        for path, media_types in [
            ("/", {"text/html"}),
            ("/static/app.js", {"text/javascript", "application/javascript"}),
            ("/static/graph.js", {"text/javascript", "application/javascript"}),
            ("/static/style.css", {"text/css"}),
            ("/static/math.woff2", {"font/woff2", "application/font-woff2"}),
        ]:
            with self.subTest(path=path):
                status, media_type, body = self.get(path)
                self.assertEqual(status, 200)
                self.assertIn(media_type.partition(";")[0], media_types)
                self.assertTrue(body)
                if path.endswith(".woff2"):
                    self.assertEqual(body[:4], b"wOF2")

    def test_unknown_routes_and_files_outside_static_are_not_served(self):
        for path in (
            "/api/models/unknown-model",
            "/api/unknown",
            "/static/no-such-asset.css",
            "/pyproject.toml",
            "/static/../../pyproject.toml",
        ):
            with self.subTest(path=path):
                status, _, body = self.get(path)
                self.assertEqual(status, 404)
                self.assertNotIn(b"[build-system]", body)
