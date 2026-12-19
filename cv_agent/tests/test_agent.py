"""Self-check, no LLM:   python cv_agent/tests/test_agent.py

1. synthetic premolar, 2 canals, only one in the mask -> canal-trace must find the other as hidden (Vertucci IV)
   with --methods all: at least 3 methods agree on it, and the intermediate maps are written to <case>/maps
2. real test-split image -> PRNet mask -> canal-trace run inside the Docker sandbox -> schema + length > 0
"""
import json
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
TRACE = os.path.join(HERE, "skills", "canal-trace", "trace.py")


def events():
    """call/result events pair by id, and two parallel edits each get their own edit event"""
    from types import SimpleNamespace as N
    from agent import activity
    r = N(calls=3, BUDGET=18)
    ai = N(type="ai", tool_calls=[{"id": "a", "name": "look", "args": {"box": [1, 2, 3, 4]}},
                                  {"id": "t", "name": "write_todos", "args": {}}])
    assert [(e["id"], e["box"]) for e in activity(ai, r, [])] == [("a", [1, 2, 3, 4])]
    ed = [{"tool": "set_trace", "status": "ok", "text": "C1 drawn"}, {"tool": "set_trace", "status": "rejected", "text": "Rejected: zigzags"}]
    bad = activity(N(type="tool", name="set_trace", tool_call_id="y", content=[{"type": "text", "text": "Rejected: zigzags"}]), r, ed)[0]
    ok = activity(N(type="tool", name="set_trace", tool_call_id="x", content=[{"type": "text", "text": "C1 drawn. more"}]), r, ed)[0]
    assert (bad["id"], bad["status"], ok["id"], ok["status"], ed) == ("y", "rejected", "x", "ok", []) and ok["calls"] == 3
    print("events ok")


def synthetic():
    d = tempfile.mkdtemp()
    rng = np.random.default_rng(0)
    img = np.full((1000, 400), 60.0)
    img[100:900, 120:280] = 180
    for x in (170, 230):                         # two canals in the image...
        img[250:850, x - 3:x + 3] = 130
    img = np.clip(cv2.GaussianBlur(img, (0, 0), 2) + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    mask = np.zeros(img.shape, np.uint8)
    mask[700:, :] = 2                            # bone around the apex
    mask[100:900, 120:280] = 1
    mask[250:850, 167:173] = 7                   # ...but only one in the segmentation
    cv2.imwrite(f"{d}/image.png", img)
    np.save(f"{d}/mask.npy", mask)
    json.dump({"box": [110, 90, 290, 910], "fdi": 34,  # box selection, as the app sends it
               "mm_per_px": 0.025, "projection": "straight"}, open(f"{d}/roi.json", "w"))
    subprocess.run([sys.executable, TRACE, d, "--methods", "all"], check=True, capture_output=True)
    r = json.load(open(f"{d}/result.json"))
    kinds = sorted(c["kind"] for c in r["canals"])
    assert kinds == ["hidden", "visible"], kinds
    hid = next(c for c in r["canals"] if c["kind"] == "hidden")
    assert len(hid["methods"]) >= 3, hid["methods"]
    assert r["images"] and all(os.path.exists(os.path.join(d, im["file"])) for im in r["images"]), r.get("images")
    # image-space layers: probability first, each PNG exactly the size of its bbox on the X-ray
    assert r["layers"][0]["name"] == "probability", [x["name"] for x in r["layers"]]
    for lay in r["layers"]:
        x0, y0, x1, y1 = lay["bbox"]
        assert cv2.imread(os.path.join(d, lay["file"]), cv2.IMREAD_UNCHANGED).shape == (y1 - y0, x1 - x0, 4), lay
    assert hid["probability"] > 0.5 and len(hid["prob_trace"]) > 10, hid["probability"]
    assert all(x["probability"] < hid["probability"] for x in r["hidden_search"]["rejected"])
    assert r["configuration"] == "2" and r["vertucci_type"] == "IV", (r["configuration"], r["vertucci_type"])
    assert abs(r["tooth_length_mm"] - 20.0) < 0.5, r["tooth_length_mm"]
    print("synthetic ok:", r["configuration"], r["vertucci_type"], "hidden found by", hid["methods"], "P", hid["probability"])


def paired():
    """double-width band with two dark lines is flagged; one canal, or a flare at the top only, is not"""
    sys.path.insert(0, os.path.dirname(TRACE))
    from trace import paired_check

    def run(draw):
        img = np.full((900, 300), 180.0, np.float32)
        draw(img)
        img = np.clip(cv2.GaussianBlur(img, (0, 0), 2) + np.random.default_rng(0).normal(0, 3, img.shape), 0, 255)
        tooth = np.zeros(img.shape, bool)
        tooth[50:850, 60:240] = True
        return paired_check(img.astype(np.uint8), [[150, y] for y in range(100, 801, 20)], tooth, 15.0)

    def one(im):
        im[100:800, 144:156] = 120

    def two(im):
        im[100:800, 133:168] = 140
        im[100:800, 135:144] = 110
        im[100:800, 157:166] = 110

    def flare(im):
        one(im)
        im[100:220, 133:168] = 120

    assert run(one) is None and run(flare) is None
    p = run(two)
    assert p and 25 < p["width_px"] < 45 and len(p["edges"]) == 2, p
    print("paired ok")


def empty_reply():
    """a model reply with no text and no tool call is asked again instead of ending the run"""
    sys.path.insert(0, HERE)
    from types import SimpleNamespace as N
    from langchain_core.messages import AIMessage
    from agent_tools import retry_loops
    replies = [AIMessage(""), AIMessage("done")]
    req = N(messages=[], override=lambda **k: N(**k))
    out = retry_loops.wrap_model_call(req, lambda r: N(result=[replies.pop(0)]))
    assert out.result[-1].content == "done" and not replies
    print("empty reply ok")


def sandbox_real():
    sys.path.insert(0, HERE)
    from agent import _download_case, _upload_case, new_case, clear_case
    from sandbox import DockerSandbox
    from segment import REPO, segment
    stem = next(ln.split()[0] for ln in open(os.path.join(REPO, "segmentation_model", "splits.txt"))
                if ln.split()[1:] == ["test"])
    img = os.path.join(REPO, "dataset", "image", f"{stem}.jpg")
    mask = segment(img)
    ys, xs = np.nonzero(mask == 7)
    i = len(ys) // 2
    d = new_case(img, mask, {"tooth_xy": [int(xs[i]), int(ys[i])], "mm_per_px": 0.02, "projection": "straight"})
    sb = DockerSandbox()
    try:
        _upload_case(sb, d)
        net = sb.execute("python -c \"import urllib.request as u; u.urlopen('http://example.com', timeout=3)\"")
        assert net.exit_code != 0, "sandbox has network access"
        r = sb.execute("python /skills/canal-trace/trace.py /case")
        assert r.exit_code == 0, r.output
        _download_case(sb, d)
    finally:
        sb.close()
    res = json.load(open(os.path.join(d, "result.json")))
    assert {"root_count", "canal_count", "configuration", "canals", "notes"} <= res.keys(), res.keys()
    assert res["canals"] and res["canals"][0]["length_px"] > 0, res
    assert os.path.exists(os.path.join(d, "overlay.png"))
    print(f"sandbox ok: {stem} ->", res["configuration"], res["vertucci_type"], res["tooth_length_mm"], "mm")
    try:
        session_real(d, mask, xs[i], ys[i])
    finally:
        clear_case(d)


def session_real(d, mask, x, y):
    """Run the real tracer and reviewer initialization, with both hosted model calls replaced."""
    from pathlib import Path
    from unittest.mock import patch, Mock
    from fastapi.testclient import TestClient
    import server
    import agent
    from tests.test_sessions import events
    folder = Path(d)
    teeth = server.canal_trace.tooth_instances(mask)
    np.save(folder / "teeth.npy", teeth)
    (folder / "meta.json").write_text(json.dumps({"id": folder.name, "mm_per_px": 0.02}))
    base = "/api/cases/" + folder.name

    def no_model(sb, tools, public, review):
        assert np.any(review.cost != review.base_cost), "the reviewer missed the tracer probability layer"
        # Simulate one small correction along an exterior boundary on the temporary dataset copy.
        # Run the actual mask validator, retrace and image publisher.
        edge = cv2.dilate(review.tooth.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        yy, xx = np.nonzero(edge & ~review.tooth & np.isin(review.mask, (0, 2)))
        j = len(xx) // 2
        px, py = int(xx[j]), int(yy[j])
        checks = [{"root": x["root"], "action": "keep", "reason": "Offline fixture"} for x in review.result["roots"]]
        checks[0].update(action="add", polygon=[[px, py], [px+2, py], [px, py+2]])
        review.planner = Mock()
        tips = [{"root": c["root"], "tip": list(map(round, c["centreline"][-1])), "evidence": "offline fixture"}
                for c in review.result["canals"]]
        tips = list({x["root"]: x for x in tips}.values())
        review.planner.invoke.side_effect = [Mock(text='{"action":"continue","reason":"Begin outline review."}'),
                                             Mock(text=json.dumps({"roots": tips})), Mock(text=json.dumps({"roots": checks}))]
        return Mock(stream=Mock(return_value=iter(())))

    with TestClient(server.app) as client, patch.object(agent, "classify", return_value=(None, "offline")), \
            patch.object(agent, "build_agent", side_effect=no_model):
        assert client.post(base + "/select", json={"teeth": [int(teeth[y, x])]}).status_code == 200
        live = events(client.post(base + "/run", json={"mode": "agent"}))
        assert live[-1]["type"] == "final", live[-1].get("message")
        assert live[-1]["result"]["review_status"] == "unreviewed"
        audit = [e["review"] for e in live if e["type"] == "mask_review"]
        assert [x["status"] for x in audit] == ["checking"] * 3 + ["corrected"], audit
        assert audit[2]["roots"][0]["action"] == "add", "missing staged correction before retrace"
        attempts = [e["result"] for e in live if e["type"] == "attempt"]
        assert len(attempts) == 2 and "mask_view" not in attempts[0]
        view = attempts[1]["mask_view"]
        assert view["outlines"] and view["added"] > 0 and not view["removed"]
        for url in (view["url"], view["diff"]):
            response = client.get(url)
            assert response.status_code == 200 and response.content.startswith(b"\x89PNG")
        assert np.array_equal(np.load(folder / "mask.npy"), mask)
        assert view == live[-1]["result"]["mask_view"]
        state = client.get("/api/history/" + folder.name).json()
        assert events(client.get("/api/replay/" + state["run"])) == live
        for kind in ("images", "layers"):
            url = next(e[kind][0]["url"] for e in live if e["type"] == kind)
            assert state["run"] in url and client.get(url).content.startswith(b"\x89PNG")
    print("session replay, maps, layers and reviewer prior ok")


def guards():
    """no model, no Docker: the safety rules (family consensus, read-only agent folders, pseudo-labels)"""
    import importlib.util
    sys.path.insert(0, HERE)
    spec = importlib.util.spec_from_file_location("ct", TRACE)
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    t = lambda m: [(i, 50.0, False, 2.0, m) for i in range(40)]  # noqa: E731 - one track at u=50, levels 0..39
    assert not ct.supported(["ridge", "frangi", "root-completion"], 2)
    assert ct.supported(["ridge", "gmm", "root-completion"], 2)
    acc, rej = ct.consensus([t("ridge"), t("frangi"), t("lcr")], 2)
    assert not acc and rej, "three dark-ridge filters are ONE family: they must not confirm a canal"
    acc, rej = ct.consensus([t("ridge"), t("gmm")], 2)
    assert len(acc) == 1 and not rej, "filters + clustering are two families: confirmed"
    acc, _ = ct.consensus([t("profile"), t("minpath")], 3)
    assert not acc, "fewer families run than required: the bar is not lowered"

    from agent import MEMORY, SKILLS, ReadOnlyBackend
    for root in (SKILLS, MEMORY):
        b = ReadOnlyBackend(root, virtual_mode=True)
        assert b.write("/x.txt", "hi").error and b.edit("/x.txt", "a", "b").error and b.delete("/x.txt").error
        assert not os.path.exists(os.path.join(root, "x.txt")), "the agent wrote into a read-only folder"

    import feedback
    d, out = tempfile.mkdtemp(), tempfile.mkdtemp()
    cv2.imwrite(f"{d}/image.png", np.zeros((20, 20), np.uint8))
    np.save(f"{d}/mask.npy", np.zeros((20, 20), np.uint8))
    feedback.TRAINING = out
    feedback.save_training(d, {"case": "t", "time": "now", "fdi": 34, "verdict": "approve", "corrections": {},
                               "comment": "", "agent": {}}, {})
    got = sorted(os.listdir(os.path.join(out, "t")))
    assert "pseudo_mask.png" in got and "mask.png" not in got, got
    assert json.load(open(os.path.join(out, "t", "meta.json")))["ground_truth"] is False
    # the dentist's mask correction: paint, undo, original kept, saved as a label, bad input refused
    import shutil
    from fastapi.testclient import TestClient
    import agent as ag, server
    cl, cid = TestClient(server.app), "zz_paint_test"
    cd = os.path.join(ag.CASES, cid)
    os.makedirs(cd, exist_ok=True)
    try:
        m = np.zeros((300, 200), np.uint8)
        m[40:140, 60:140] = 1
        np.save(f"{cd}/mask.npy", m)
        np.save(f"{cd}/mask_model.npy", m)
        cv2.imwrite(f"{cd}/image.png", np.full((300, 200), 120, np.uint8))
        poly = [[90, 130], [110, 130], [110, 250], [90, 250]]
        assert cl.post(f"/api/cases/{cid}/mask", json={"label": 1, "polygon": poly}).json()["edits"] == 1
        assert np.load(f"{cd}/mask.npy")[200, 100] == 1 and (np.load(f"{cd}/mask_auto.npy") == m).all()
        assert cv2.imread(f"{cd}/mask_changes.png", cv2.IMREAD_UNCHANGED)[200, 100, 3] > 0, "dentist edit missing from the changes map"
        assert cl.post(f"/api/cases/{cid}/mask", json={"label": 99, "polygon": poly}).status_code == 400
        assert cl.post(f"/api/cases/{cid}/mask", json={"label": 1, "polygon": poly[:2]}).status_code == 400
        feedback.TRAINING = out
        assert "corrected mask" in cl.post(f"/api/cases/{cid}/doctor", json={}).json()["message"]
        assert os.path.exists(os.path.join(out, cid, "doctor_mask.png"))
        cl.post(f"/api/cases/{cid}/mask/undo")
        assert (np.load(f"{cd}/mask.npy") == m).all(), "undo did not restore the original"
    finally:
        shutil.rmtree(cd, ignore_errors=True)
    print("guards ok")


if __name__ == "__main__":
    import argparse
    from unittest.mock import patch
    import agent
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    events()
    with tempfile.TemporaryDirectory() as root, patch.object(agent, "CASES", root):
        guards()
    synthetic()
    paired()
    empty_reply()
    if not args.offline:
        sandbox_real()
