"""Draw the four verified operating points from the 96-question paired archive."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas


ARCHIVE = "artifacts/repeated-pilot-20261114/run-20261114-rtx3090/analysis/"
EXPERIMENT = "https://app.notion.com/p/419dffaee8d881f9b5f3d9b5a49482a8"
DIGESTS = {
    "RESULTS.json": "587b0e2c629a785a8a5c97eba9ae2ab0ca663c29afea6bd2df06ffafbd6cc978",
    "pilot-audit/AUDIT.json": "4b498d2c93c33bf65836a37cb81cd0080611d480395f1585f129cbbb73cf7d4c",
}
INK, MUTED, GRID = "#173044", "#546B7D", "#D9E3EA"


def evidence(bundle):
    records = {}
    with ZipFile(bundle) as archive:
        for key, digest in DIGESTS.items():
            raw = archive.read(ARCHIVE + key)
            assert sha256(raw).hexdigest() == digest
            records[key] = json.loads(raw)
    result, audit = records.values()
    assert (result["status"], result["questions"], result["repeats"]) == ("complete_real_audited", 96, 2)
    assert audit["questions"]["evaluation"] == 96 and audit["repeats"]["evaluation"] == 2
    assert not audit["fixture_only"] and audit["validation_selected"] == result["primary_choices"]["pilot"]
    accuracy, cost = result["primary_means"]["voc"]
    fixed_difference = audit["primary_vs_fixed384"]["mean"]
    rows = [*[(label, *result["primary_means"][key]) for label, key in (
        ("Frozen VoC", "voc"), ("Gain-only control", "internal_baseline"), ("DEER control", "deer"))],
        ("Fixed 384", accuracy - fixed_difference[0], cost - fixed_difference[1])]
    points = [dict(label=label, correct=round(q * 192), accuracy_pct=100 * q, output_tokens=c)
              for label, q, c in rows]
    assert all(abs(p["correct"] / 192 * 100 - p["accuracy_pct"]) < 1e-10 for p in points)
    return dict(model="Qwen3-0.6B", questions=96, repeats=2, points=points, source=EXPERIMENT,
        source_digests={ARCHIVE + name:digest for name, digest in DIGESTS.items()},
        frozen_settings=result["primary_choices"], voc_vs_fixed384=audit["primary_vs_fixed384"],
        voc_vs_deer=result["voc_vs_deer"], measured_scope="Archived real action trajectories and frozen settings. "
        "No new generation, no synthetic operating points. Complete generated tokens, including discarded "
        "work when applicable. Input submissions are not included. The paired accuracy intervals cross zero.",
        figure_archive="The original parameter-response contour remains in the version history; its coordinates "
        "are hyperparameters. This chart uses operating results in accuracy–output-cost coordinates.")


def draw(report, path):
    chart = Canvas(str(path), pagesize=(650, 335), invariant=True)
    chart.setTitle("Four verified settings on a matched 96-question reasoning panel")
    x0, x1, y0, y1 = 76, 585, 66, 310
    colors = ("#0D7668", "#97591B", "#356B91", "#647685")

    def x(val):
        return x0 + (x1 - x0) * (val - 515) / 110

    def y(val):
        return y0 + (y1 - y0) * (val - 75.) / 3.5

    def label(px, py, copy, size=10, color=INK, *, align="left", bold=False):
        chart.setFillColor(HexColor(color))
        chart.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        (chart.drawCentredString if align == "center" else chart.drawString)(px, py, copy)

    chart.setStrokeColor(HexColor(GRID))
    chart.setLineWidth(.6)
    for val in range(75, 79):
        chart.line(x0, y(val), x1, y(val))
        label(51, y(val) - 3, str(val), 9, MUTED)
    for val in (520, 540, 560, 580, 600, 620):
        chart.line(x(val), y0, x(val), y0 - 4)
        label(x(val), y0 - 19, str(val), 9, MUTED, align="center")
    chart.setStrokeColor(HexColor(INK))
    chart.line(x0, y0, x1, y0)
    chart.line(x0, y0, x0, y1)
    label((x0 + x1) / 2, 29, "Complete generated tokens / question", 11, align="center")
    chart.saveState()
    chart.translate(24, (y0 + y1) / 2)
    chart.rotate(90)
    label(0, 0, "Answer accuracy (%)", 11, align="center")
    chart.restoreState()

    for i, (point, color) in enumerate(zip(report["points"], colors, strict=True)):
        px, py = x(point["output_tokens"]), y(point["accuracy_pct"])
        chart.setFillColor(HexColor(color))
        chart.setStrokeColor(HexColor("#FFFFFF"))
        chart.setLineWidth(1.3)
        chart.circle(px, py, 6.6, fill=1, stroke=1)
        lx, ly = ((px + 11, py + 13), (px - 113, py + 44), (px - 81, py - 24),
                  (px - 28, py - 22))[i]
        label(lx, ly, point["label"], 10.5, color, bold=True)
        label(lx, ly - 13, f'{point["accuracy_pct"]:.2f}%  /  {point["output_tokens"]:.2f} tokens', 9, color)
    chart.save()


if __name__ == "__main__":
    data = evidence(Path(sys.argv[1]))
    output = Path(sys.argv[2])
    draw(data, output)
    output.with_name(output.stem + "-data.json").write_text(json.dumps(data, indent=2) + "\n")
