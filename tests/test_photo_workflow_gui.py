from __future__ import annotations

from PIL import Image

from photo_workflow_gui import (
    GuiConfig,
    build_apply_calibration_command,
    build_calibration_report_command,
    build_clean_generated_command,
    build_export_final_command,
    build_target_search_command,
    config_readiness,
    has_image_files,
    validate_target_config,
)


def make_image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 4), (1, 2, 3)).save(path)


def test_has_image_files_recurses(tmp_path):
    assert not has_image_files(tmp_path)

    make_image(tmp_path / "nested" / "face.jpg")

    assert has_image_files(tmp_path)


def test_target_search_command_prefers_active_learning_refs(tmp_path):
    input_dir = tmp_path / "wechat"
    initial_positive = tmp_path / "gcy"
    seed_negative = tmp_path / "wrong"
    learning_root = tmp_path / "learning"
    output_root = tmp_path / "runs"
    input_dir.mkdir()
    make_image(initial_positive / "initial.jpg")
    make_image(seed_negative / "wrong.jpg")
    make_image(learning_root / "active_positive_refs" / "pos.jpg")
    make_image(learning_root / "active_negative_refs" / "neg.jpg")
    (learning_root / "target_search_config.json").write_text(
        '{"target_args":{"target_high_threshold":0.7}}',
        encoding="utf-8",
    )

    config = GuiConfig(
        input_dir=str(input_dir),
        initial_positive_refs=str(initial_positive),
        seed_negative_refs=str(seed_negative),
        learning_root=str(learning_root),
        output_root=str(output_root),
        scan_workers=3,
        batch_size=11,
    )

    command = build_target_search_command(config)

    assert str(learning_root / "active_positive_refs") in command
    assert str(learning_root / "active_negative_refs") in command
    assert "--scan-workers" in command
    assert "3" in command
    assert "--batch-size" in command
    assert "11" in command
    assert "--target-config" in command
    assert str(learning_root / "target_search_config.json") in command


def test_gui_builds_export_and_clean_commands(tmp_path):
    config = GuiConfig(
        input_dir=str(tmp_path / "wechat"),
        learning_root=str(tmp_path / "learning"),
        output_root=str(tmp_path / "runs"),
        final_output=str(tmp_path / "final"),
    )

    export_command = build_export_final_command(config)
    clean_command = build_clean_generated_command(config)
    calibration_command = build_calibration_report_command(config)
    apply_command = build_apply_calibration_command(config)

    assert "export_target_results.py" in " ".join(export_command)
    assert str(tmp_path / "final") in export_command
    assert "clean_generated_data.py" in " ".join(clean_command)
    assert "DELETE_GENERATED_DATA" in clean_command
    assert "calibration_report.py" in " ".join(calibration_command)
    assert "--apply-config" in apply_command
    assert str(tmp_path / "learning" / "target_search_config.json") in apply_command


def test_config_validation_explains_required_directories(tmp_path):
    config = GuiConfig(
        input_dir=str(tmp_path / "missing_input"),
        initial_positive_refs=str(tmp_path / "missing_refs"),
        learning_root=str(tmp_path / "learning"),
    )

    problems = validate_target_config(config)

    assert "Input photos directory does not exist." in problems
    assert "Initial positives or active positive refs must contain supported images." in problems


def test_config_readiness_marks_outputs_as_auto_created(tmp_path):
    input_dir = tmp_path / "wechat"
    refs = tmp_path / "refs"
    make_image(input_dir / "img.jpg")
    make_image(refs / "face.jpg")
    config = GuiConfig(input_dir=str(input_dir), initial_positive_refs=str(refs))

    readiness = config_readiness(config)
    statuses = {name: status for name, status, _detail, _path in readiness}

    assert statuses["Input photos"] == "ready"
    assert statuses["Target positives"] == "ready"
    assert statuses["Run output"] == "auto"
    assert statuses["Learning store"] == "auto"
    assert statuses["Final export"] == "auto"
