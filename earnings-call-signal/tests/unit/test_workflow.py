from pathlib import Path
from types import SimpleNamespace

from earnings_signal.workflow import (batch_command_skip_reason, build_batch_commands,
                                      command_call_id, execute_batch_commands)


def test_batch_workflow_builds_chronological_analysis_and_validation_commands():
    commands = build_batch_commands(
        ["call-a", "call-b"], retrospective=True,
        returns_csv=Path("data/returns.csv"), train_fraction=0.65,
        python="python-test",
    )
    assert commands == [
        ["python-test", "scripts/calculate_baselines.py", "--call-id", "call-a", "--retrospective"],
        ["python-test", "scripts/generate_signal.py", "--call-id", "call-a", "--retrospective"],
        ["python-test", "scripts/calculate_baselines.py", "--call-id", "call-b", "--retrospective"],
        ["python-test", "scripts/generate_signal.py", "--call-id", "call-b", "--retrospective"],
        ["python-test", "scripts/validate_signals.py", "--returns-csv", "data/returns.csv",
         "--train-fraction", "0.65"],
    ]


def test_features_only_workflow_skips_composite_signal_and_return_validation():
    commands = build_batch_commands(["call-a"], process_calls=True, features_only=True,
                                    python="python-test")
    assert commands == [
        ["python-test", "scripts/process_registered_call.py", "--call-id", "call-a"],
        ["python-test", "scripts/calculate_baselines.py", "--call-id", "call-a",
         "--retrospective", "--allow-transcript-name-baseline"],
    ]


def test_local_replay_runs_only_stored_transcripts_and_local_whisper():
    commands = build_batch_commands(["call-a"], replay_local_inputs=True, python="python-test")
    assert commands[:2] == [
        ["python-test", "scripts/import_podscan_transcripts.py"],
        ["python-test", "scripts/process_podscan_history.py", "--transcribe"],
    ]
    assert all("--fetch-missing" not in arg for command in commands for arg in command)


def test_batch_can_process_newly_uploaded_calls_before_baselines_and_signals():
    commands = build_batch_commands(["call-new"], process_calls=True, transcribe=True,
                                    diarization_model=Path("data/models/pyannote"),
                                    python="python-test")
    assert commands[0] == ["python-test", "scripts/process_registered_call.py",
                           "--call-id", "call-new", "--transcribe",
                           "--diarization-model", "data/models/pyannote"]
    assert commands[1:3] == [
        ["python-test", "scripts/calculate_baselines.py", "--call-id", "call-new"],
        ["python-test", "scripts/generate_signal.py", "--call-id", "call-new"],
    ]


def test_failed_call_step_blocks_only_dependent_steps_for_that_call():
    failed_calls = {"call-a"}
    assert command_call_id(["python", "scripts/generate_signal.py", "--call-id", "call-a"]) == "call-a"
    assert batch_command_skip_reason(
        ["python", "scripts/generate_signal.py", "--call-id", "call-a"], failed_calls
    ) == "an earlier processing step failed for call call-a"
    assert batch_command_skip_reason(
        ["python", "scripts/calculate_baselines.py", "--call-id", "call-b"], failed_calls
    ) is None


def test_failed_input_replay_blocks_call_processing_but_not_validation():
    assert batch_command_skip_reason(
        ["python", "scripts/generate_signal.py", "--call-id", "call-a"], set(), replay_failed=True
    )
    assert batch_command_skip_reason(
        ["python", "scripts/validate_signals.py"], set(), replay_failed=True
    ) is None


def test_batch_executor_skips_failed_call_dependents_and_runs_other_calls():
    commands = build_batch_commands(["call-a", "call-b"], process_calls=True, python="python-test")
    executed = []

    def fake_run(command, index, total):
        executed.append(command)
        failed = command[1] == "scripts/process_registered_call.py" and "call-a" in command
        return SimpleNamespace(returncode=1 if failed else 0,
                               stdout='{"ok": true}', stderr="expected failure" if failed else "")

    steps = execute_batch_commands(commands, fake_run)
    assert len(executed) == 5
    assert not any(any(part.endswith("generate_signal.py") for part in command) and "call-a" in command
                   for command in executed)
    assert any(any(part.endswith("generate_signal.py") for part in command) and "call-b" in command
               for command in executed)
    assert sum(step.get("skipped", False) for step in steps) == 2
    assert sum(step["return_code"] == 1 for step in steps if step["return_code"] is not None) == 1


def test_batch_executor_withholds_call_steps_after_replay_failure():
    commands = build_batch_commands(["call-a"], python="python-test")
    executed = []
    def fake_run(command, *_):
        executed.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    steps = execute_batch_commands(commands, fake_run, replay_failed=True)
    assert executed == [commands[-1]]
    assert len(steps) == 3
    assert all(step["skipped"] for step in steps[:2])
    assert steps[-1]["command"][1] == "scripts/validate_signals.py"
