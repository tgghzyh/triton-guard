"""Use in-memory omissions so the source and frozen controls remain untouched."""

import json
import runpy
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK = runpy.run_path(str(ROOT / "ci/check_contract_inventory.py"))
LIB, NEGATIVE, DRIVER, COMPARE, MODEL, LAYOUT, VIEWS = CHECK["INPUTS"]


class ContractInventory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = {
            path: (ROOT / path).read_text("utf-8") for path in CHECK["INPUTS"]
        }

    def reject(self, name, source, message):
        self.assertNotEqual(source, self.sources[name])
        with self.assertRaisesRegex(ValueError, message):
            CHECK["inventory"](self.sources | {name: source})

    def test_current_inventory(self):
        report = CHECK["inventory"](self.sources)
        self.assertEqual(report["functions"], 96)
        self.assertEqual(report["direct"], 91)
        self.assertEqual(report["composite"], 5)
        self.assertGreaterEqual(report["fixed_controls"], 803)
        self.assertEqual(
            {row["function"] for row in report["entries"] if not row["controls"]},
            {
                "row_one_matches",
                "packed_gap",
                "wide_product",
                "row_offset",
                "product_fits",
            },
        )

    def test_removed_declaration_or_contract(self):
        source = self.sources[LIB]
        self.reject(
            LIB,
            source.replace("#[total]", "// #[total]", 1),
            "row_one_matches: missing",
        )
        self.reject(
            LIB, source.replace("ensures", "// ensures", 1), "missing result ensures"
        )
        self.reject(
            LIB, source.replace("pub fn kv_origin", "fn kv_origin"), "inventory differs"
        )

    def test_missing_duplicate_or_stale_mutation(self):
        script = self.sources[NEGATIVE]
        line = next(
            x for x in script.splitlines() if x.startswith("reject row_offset ")
        )
        self.reject(
            NEGATIVE, script.replace(line, "# " + line), "missing mutations.*row_offset"
        )
        self.reject(NEGATIVE, script + "\n" + line, "duplicate mutation")
        self.reject(
            NEGATIVE,
            script.replace("row * stride + step", "row * stride + other"),
            "one body line",
        )

    def test_missing_redirected_or_reordered_driver(self):
        source = self.sources[DRIVER]
        start = source.index('if first.as_str() == "generation"')
        end = source.index("if first.as_str()", start + 1)
        self.reject(
            DRIVER, source[:start] + source[end:], "missing driver branches.*generation"
        )
        self.reject(
            DRIVER,
            source.replace(
                "rowguard::generation_matches(", "rowguard::strictly_newer("
            ),
            "expected driver mapping",
        )
        self.reject(
            DRIVER,
            source.replace(
                "generation_matches(producer, current)",
                "generation_matches(current, producer)",
            ),
            "argument order",
        )
        self.reject(
            DRIVER,
            source.replace("rowguard::packed_gap(", "rowguard::row_offset("),
            "composite layout driver",
        )

    def test_missing_fixed_vector_or_response_diversity(self):
        rows = json.loads(self.sources[MODEL])
        self.reject(
            MODEL,
            json.dumps([r for r in rows if r[0] != "copy"]),
            "copy_matches.*fixed controls",
        )
        self.reject(MODEL, json.dumps(rows[:-1]), "fixed controls")
        for row in rows:
            if row[0] == "generation":
                row[2] = True
        self.reject(
            MODEL, json.dumps(rows), "generation_matches.*two distinct outcomes"
        )

    def test_repeated_or_malformed_controls(self):
        rows = json.loads(self.sources[LAYOUT])
        self.reject(LAYOUT, json.dumps(rows + rows[:1]), "duplicate control")
        for replacement in (True, -1, 1 << 32):
            rows[0][1][0] = replacement
            self.reject(LAYOUT, json.dumps(rows), "arity, type or width")
        rows = json.loads(self.sources[MODEL])
        rows[0][2] = int(rows[0][2])
        self.reject(MODEL, json.dumps(rows), "arity, type or width")

    def test_missing_composite_probe_or_corpus(self):
        compare = self.sources[COMPARE]
        self.reject(
            COMPARE,
            compare.replace(
                "requests.append(((rows, active", "requests.append(((rows, rows"
            ),
            "missing composite layout",
        )
        self.reject(
            COMPARE,
            compare.replace("    compare_models(binary)", "    pass"),
            "missing replay corpus",
        )
        self.reject(VIEWS, "[]", "missing layout views")
