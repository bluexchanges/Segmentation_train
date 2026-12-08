"""Run spec contract tests without treating unavailable prerequisites as success."""
import argparse
from collections import Counter
import importlib
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
CHECKS = ROOT / "checks"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(CHECKS))
# Must precede CUDA initialization; GPU checks explicitly request determinism.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def flatten(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from flatten(test)
        else:
            yield test


class RecordingResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.outcomes = {}

    def mark(self, test, status, detail=None):
        entry = self.outcomes.setdefault(test.id(), {"id": test.id(), "status": status})
        if status != "passed":
            entry["status"] = status
        if detail:
            entry.setdefault("details", []).append(detail)

    def addSuccess(self, test):
        super().addSuccess(test)
        self.mark(test, "passed")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.mark(test, "failed", self._exc_info_to_string(err, test))

    def addError(self, test, err):
        super().addError(test, err)
        self.mark(test, "error", self._exc_info_to_string(err, test))

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:
            status = "failed" if issubclass(err[0], test.failureException) else "error"
            self.mark(test, status, self._exc_info_to_string(err, test))

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.mark(test, "skipped", reason)

    def addExpectedFailure(self, test, err):
        super().addExpectedFailure(test, err)
        self.mark(test, "expected_failure", self._exc_info_to_string(err, test))

    def addUnexpectedSuccess(self, test):
        super().addUnexpectedSuccess(test)
        self.mark(test, "unexpected_success")


def missing_requirements(test, cache):
    reasons = []
    for module in getattr(test, "requires", ()):
        if module not in cache:
            try:
                found = importlib.util.find_spec(module) is not None
                cache[module] = None if found else f"Missing module: {module}"
            except ImportError as exc:
                cache[module] = f"Missing module/dependency: {module} ({exc})"
        if cache[module]:
            reasons.append(cache[module])
    for path in getattr(test, "artifact_paths", ()):
        if not Path(path).is_file():
            reasons.append(f"Missing artifact: {path}")
    if getattr(test, "needs_cuda", False) and not reasons:
        try:
            if not importlib.import_module("torch").cuda.is_available():
                reasons.append("CUDA GPU unavailable")
        except (ImportError, OSError, RuntimeError) as exc:
            reasons.append(f"Cannot initialize CUDA prerequisite: {exc}")
    return reasons


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["logic", "unit", "integration", "source",
                                           "artifacts", "gpu", "all"], default="unit")
    parser.add_argument("--list", action="store_true",
                        help="Collect test IDs only; does not certify any test passed.")
    parser.add_argument("--report", type=Path, default=CHECKS / "results" / "latest.json")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    loader = unittest.TestLoader()
    collected = list(flatten(loader.discover(str(CHECKS), pattern="test_*.py")))
    selected = [test for test in collected
                if args.suite == "all" or getattr(test, "group", "unit") == args.suite]
    if args.suite == "logic":
        selected = [test for test in collected if test.__class__.__module__ in
                    {"test_config", "test_splits", "test_randomness", "test_early_stopping", "test_reporting"}]
    report = {"suite": args.suite, "collected": len(selected), "executed": 0,
              "passed": 0, "failed": 0, "errors": 0, "skipped": 0,
              "blocked": 0, "cases": []}
    report["source_sha256"] = hashlib.sha256(b"".join(
        path.name.encode() + path.read_bytes()
        for path in sorted((ROOT / "src/fpn_experiment").glob("*.py")))).hexdigest()
    if loader.errors:
        report.update(status="failed", discovery_errors=loader.errors)
        write_report(args.report, report)
        print("\n".join(loader.errors), file=sys.stderr)
        return 1
    if args.list:
        for test in selected:
            print(test.id())
        report.update(status="collected",
                      cases=[{"id": test.id(), "status": "collected"} for test in selected])
        write_report(args.report, report)
        print(f"Collected {len(selected)} test methods; no tests executed.")
        return 0 if selected else 2

    runnable, cache = [], {}
    for test in selected:
        reasons = missing_requirements(test, cache)
        if reasons:
            report["cases"].append({"id": test.id(), "status": "blocked", "reasons": reasons})
        else:
            runnable.append(test)
    report["blocked"] = len(selected) - len(runnable)
    if runnable:
        result = unittest.TextTestRunner(
            verbosity=2 if args.verbose else 1, resultclass=RecordingResult).run(
                unittest.TestSuite(runnable))
        report["executed"] = result.testsRun
        report["cases"].extend(result.outcomes.values())
        statuses = Counter(case["status"] for case in result.outcomes.values())
        report["passed"] = statuses["passed"]
        report["failed"] = len(result.failures) + len(result.unexpectedSuccesses)
        report["errors"] = len(result.errors)
        report["skipped"] = len(result.skipped) + len(result.expectedFailures)
        # A setUpClass error may prevent cases from entering startTest; preserve it.
        if report["errors"]:
            report["error_details"] = [{"id": test.id(), "traceback": detail}
                                      for test, detail in result.errors]
    if report["failed"] or report["errors"]:
        report["status"], exit_code = "failed", 1
    elif report["blocked"] or report["skipped"] or not selected:
        report["status"], exit_code = "blocked", 2
    else:
        report["status"], exit_code = "passed", 0
    write_report(args.report, report)
    print(f"Status: {report['status']}; collected={report['collected']}, "
          f"executed={report['executed']}, passed={report['passed']}, "
          f"failed={report['failed']}, errors={report['errors']}, "
          f"blocked={report['blocked']}, skipped={report['skipped']}")
    blockers = Counter(reason for case in report["cases"] if case["status"] == "blocked"
                       for reason in case["reasons"])
    for reason, count in blockers.items():
        print(f"  {count} case(s): {reason}")
    print(f"JSON report: {args.report}")
    return exit_code


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
