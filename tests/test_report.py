"""The HTML monitor renders from sweep-shaped data and escapes what comes from the CSV."""

import os
import subprocess
import sys

from fp4cost.report import build_report, demo_frame


def test_demo_report_has_every_section():
    page = build_report(demo_frame(), ["demo"], demo=True)
    for sid in ("verdict", "gate", "spread", "legality", "noise", "telemetry", "rq3", "groups"):
        assert f'<section id="{sid}"' in page
    assert page.startswith("<!doctype html>") and "Demo data" in page
    assert "nan" not in page.replace("nanoseconds", "")  # no NaN leaked into coordinates or labels


def test_bare_report_has_no_document_wrapper():
    page = build_report(demo_frame(), ["demo"], bare=True)
    assert page.startswith("<title>") and "<html" not in page and "<body" not in page


def test_report_escapes_csv_text():
    df = demo_frame()
    df["backend"] = "<script>x</script>"
    page = build_report(df, ["<b>evil.csv</b>"])
    assert "<script>x</script>" not in page and "&lt;script&gt;x&lt;/script&gt;" in page
    assert "<b>evil.csv</b>" not in page


def test_report_script_on_csv(tmp_path):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv = tmp_path / "triton_gemm_demo.csv"
    demo_frame().to_csv(csv, index=False)
    out = tmp_path / "r.html"
    r = subprocess.run([sys.executable, os.path.join(root, "scripts", "report.py"), str(csv), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    page = out.read_text()
    assert "triton_gemm_demo.csv" in page and "Demo data" not in page
