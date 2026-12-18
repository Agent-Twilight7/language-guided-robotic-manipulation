"""clean_run() with a fake trainer: OOM -> one fresh restart; other crashes -> no restart."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import train  # noqa: E402

CFG = {"name": "fake", "seed": 1, "steps": 20, "batch_size": 2}
OOM = "print('5/20 [00:01<00:01] mem_gb:4.1'); print('torch.OutOfMemoryError: CUDA out of memory'); raise SystemExit(1)"
CRASH = "print('5/20 [00:01<00:01]'); raise SystemExit(1)"
OK = ("import pathlib,sys; d=pathlib.Path(sys.argv[1])/'checkpoints'/'000020'/'pretrained_model';"
      "d.mkdir(parents=True); (d/'model.safetensors').write_bytes(b'w'); print('20/20 [00:02<00:00] mem_gb:4.3')")


@pytest.fixture
def fake(tmp_path, monkeypatch):
    scripts: list[str] = []
    monkeypatch.setattr(train, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(train, "environment_info", lambda: {})
    monkeypatch.setattr(train, "build_command",
                        lambda cfg, eps, out: [sys.executable, "-c", scripts.pop(0), str(out)])
    return tmp_path, scripts


def status(root):
    return json.loads((root / "outputs/metrics/fake/run_status.json").read_text())


def test_oom_then_success_is_a_valid_run_with_one_interruption(fake):
    root, scripts = fake
    scripts += [OOM, OK]
    assert train.clean_run(CFG, [0, 1], max_attempts=2) == 0
    s = status(root)
    assert s["status"] == "valid" and s["attempt"] == 2
    assert s["checkpoint"].endswith("attempt_2/checkpoints/000020/pretrained_model")
    assert [i["oom"] for i in s["interruptions"]] == [True]
    assert s["peak_gpu_mem_gb_torch_allocated"] == 4.3


def test_two_ooms_fail_the_run(fake):
    root, scripts = fake
    scripts += [OOM, OOM]
    assert train.clean_run(CFG, [0], max_attempts=2) == 1
    assert status(root)["status"] == "failed" and len(status(root)["interruptions"]) == 2


def test_non_oom_crash_is_not_restarted(fake):
    root, scripts = fake
    scripts += [CRASH, OK]
    assert train.clean_run(CFG, [0], max_attempts=2) == 1
    assert status(root)["status"] == "failed" and len(scripts) == 1  # OK was never run


def test_valid_run_is_skipped(fake):
    root, scripts = fake
    scripts += [OK]
    assert train.clean_run(CFG, [0], max_attempts=2) == 0
    assert train.clean_run(CFG, [0], max_attempts=2) == 0  # second call: nothing left to pop


def test_attempt_killed_before_any_checkpoint_is_recorded(fake):
    root, scripts = fake
    log = root / "outputs/metrics/fake/train.log"
    log.parent.mkdir(parents=True)
    log.write_text("\n===== attempt 1 (fresh start, 2026-01-01 00:00:00) =====\n5/20 [00:01<00:01]\n")
    scripts += [OK]
    assert train.clean_run(CFG, [0], max_attempts=2) == 0
    s = status(root)
    assert s["attempt"] == 2 and s["checkpoint"].endswith("attempt_2/checkpoints/000020/pretrained_model")
    assert s["interruptions"] == [{"attempt": 1, "exit_code": None, "reason": "killed (no status recorded)"}]
