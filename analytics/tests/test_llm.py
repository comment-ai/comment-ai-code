import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pandas as pd
from nlp import llm_label
from nlp.labels import label_cols
from test_dataset import parts


def test_parse_answer_tolerates_fences():
    cats = label_cols()[1:]
    r = llm_label.parse_answer('```json\n{"is_complaint": true, "categories": ["дороги", "космос"], '
                               '"sentiment": "Negative"}\n```', cats)
    assert r == {"is_complaint": True, "categories": ["дороги"], "sentiment": "negative"}


class FakeLMStudio(BaseHTTPRequestHandler):
    calls = 0

    def log_message(self, *a):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"data": [{"id": "text-embedding-x"}, {"id": "qwen-test"}]})

    def do_POST(self):
        FakeLMStudio.calls += 1
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert req["response_format"]["type"] == "json_schema"
        text = req["messages"][-1]["content"].lower()
        ans = {"is_complaint": "яма" in text, "categories": ["дороги"] if "яма" in text else [],
               "sentiment": "negative" if "яма" in text else "neutral"}
        self._send({"choices": [{"message": {"content": json.dumps(ans, ensure_ascii=False)}}]})


def test_llm_label_frame_with_fake_server(parts):
    server = HTTPServer(("127.0.0.1", 0), FakeLMStudio)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        llm = llm_label.LMStudio(f"http://127.0.0.1:{server.server_port}/v1", model=None)
        assert llm.model == "qwen-test"  # embedding-модель пропущена
        df = parts[1]["a"].head(8).copy()
        df.loc[df.index[0], "text"] = "Опять огромная яма у дома"
        out = llm_label.label_frame(df, llm, workers=2)
        assert out.loc[out.index[0], "is_complaint"] == 1 and out.loc[out.index[0], "дороги"] == 1
        assert (out["llm_error"] == "").all()
        assert set(out["llm_sentiment"]) <= {"negative", "neutral"}
    finally:
        server.shutdown()


def test_llm_main_keeps_checked_rows(tmp_path, parts, monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), FakeLMStudio)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        df = parts[1]["a"].head(5).copy()
        df["is_complaint"] = ["1", "", "", "", ""]
        df["checked"] = ["1", "", "", "", ""]
        df.loc[df.index[0], "text"] = "Опять огромная яма"  # LLM сказала бы 1 в дорогах, но строка проверена
        path = tmp_path / "train_a.csv"
        df.to_csv(path, index=False)
        monkeypatch.setattr("sys.argv", ["llm_label", str(path), "--in-place",
                                         "--url", f"http://127.0.0.1:{server.server_port}/v1"])
        llm_label.main()
        out = pd.read_csv(path, keep_default_na=False, dtype=str)
        assert out.loc[0, "дороги"] == ""          # проверенная строка не изменилась
        assert set(out.loc[1:, "is_complaint"]) <= {"0", "1"}  # остальные предразмечены
    finally:
        server.shutdown()


def test_llm_main_glob_and_missing_label_columns(tmp_path, monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), FakeLMStudio)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        src = pd.read_csv("nlp/examples/llm_smoke.csv")  # только id и текст, без колонок меток
        for i in (1, 2):
            src.to_csv(tmp_path / f"part_{i}.csv", index=False, encoding="utf-8-sig")
        monkeypatch.setattr("sys.argv", ["llm_label", str(tmp_path / "part_*.csv"), "--in-place", "--no-think",
                                         "--url", f"http://127.0.0.1:{server.server_port}/v1"])
        llm_label.main()
        out = pd.read_csv(tmp_path / "part_2.csv")
        assert out.loc[0, "is_complaint"] == 1 and out.loc[0, "дороги"] == 1
        assert out.loc[1, "is_complaint"] == 0
    finally:
        server.shutdown()


def test_llm_resume_skips_done_rows_and_saves(tmp_path, monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), FakeLMStudio)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        src = tmp_path / "gold.csv"
        pd.read_csv("nlp/examples/llm_smoke.csv").to_csv(src, index=False)
        out = tmp_path / "gold_llm.csv"
        args = ["llm_label", str(src), "--out", str(out), "--save-every", "2",
                "--url", f"http://127.0.0.1:{server.server_port}/v1"]
        monkeypatch.setattr("sys.argv", args)
        FakeLMStudio.calls = 0
        llm_label.main()
        assert FakeLMStudio.calls == 5
        # имитируем сбой на одной строке и повторный запуск: запрашивается только она
        df = pd.read_csv(out, keep_default_na=False, dtype=str)
        df.loc[3, "llm_sentiment"], df.loc[3, "llm_error"] = "", "timeout"
        df.to_csv(out, index=False)
        FakeLMStudio.calls = 0
        llm_label.main()
        assert FakeLMStudio.calls == 1
        final = pd.read_csv(out, keep_default_na=False)
        assert (final["llm_error"] == "").all() and len(final) == 5
    finally:
        server.shutdown()
