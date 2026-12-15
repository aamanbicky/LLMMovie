"""Stdlib-only syntax, AST, and config discovery verification for backend modules."""

import ast
import py_compile
import tempfile
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"


class TestBackendSanity(unittest.TestCase):
    def test_all_python_modules_compile(self) -> None:
        py_files = sorted(SRC_DIR.glob("*.py"))
        self.assertGreaterEqual(len(py_files), 10)
        for p in py_files:
            py_compile.compile(str(p), doraise=True)

    def test_critical_symbols_present(self) -> None:
        expected = {
            "config.py": {"_discover_letterboxd_dir", "get_settings"},
            "user_data.py": {"_write_csv_atomic", "count_pending_changes", "add_user_rating"},
            "feedback.py": {"_write_csv_atomic", "record_feedback", "load_dismissed_records"},
            "cf_movielens.py": {"retrieve_cf_candidate_tmdb_ids", "load_movielens_lookup"},
            "features.py": {"TasteVectorTransformer", "CollaborativeTasteTransformer", "make_preprocessor"},
            "train.py": {"_augment_missing_external", "_temporal_eval", "run_train"},
            "recommend.py": {"compute_ensemble_contributions", "compute_tv_percentiles", "_score_candidates"},
            "title_details.py": {"_build_local_index", "_compute_crew_history", "get_rated_library"},
            "diagnostics.py": {"_apply_dark_plot_theme", "_extract_feature_importance"},
            "web.py": {"create_app", "FeedbackRequest"},
        }
        for fname, syms in expected.items():
            tree = ast.parse((SRC_DIR / fname).read_text(encoding="utf-8"))
            defined = {
                node.name
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            }
            for sym in syms:
                self.assertIn(sym, defined, f"{sym} missing from {fname}")

    def test_discover_letterboxd_dir_picks_newest(self) -> None:
        tree = ast.parse((SRC_DIR / "config.py").read_text(encoding="utf-8"))
        fn_node = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_discover_letterboxd_dir"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "letterboxd_ml"
            proj.mkdir()
            older = root / "letterboxd-user-2025-01-01"
            newer = root / "letterboxd-user-2026-04-15"
            older.mkdir()
            newer.mkdir()
            (older / "ratings.csv").write_text("Name,Year,Rating\n", encoding="utf-8")
            (newer / "ratings.csv").write_text("Name,Year,Rating\n", encoding="utf-8")
            ns = {"Path": Path, "PROJECT_ROOT": proj}
            exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "config.py", "exec"), ns)
            found = ns["_discover_letterboxd_dir"]()
            self.assertEqual(found, newer)


if __name__ == "__main__":
    unittest.main()
