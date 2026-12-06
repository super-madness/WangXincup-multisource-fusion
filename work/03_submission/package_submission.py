"""Prepare the local B04 code bundle and validate the result ZIP."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


def package_code(root, template, model, config, name):
    dest = template.parent / name
    archive = dest.with_suffix(".zip")
    if dest.exists() or archive.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=template.parent) as directory:
        stage = Path(directory) / name
        for folder in ("src", "config", "output"):
            (stage / folder).mkdir(parents=True)
        for filename in ("Dockerfile", "run.sh", "README.md"):
            shutil.copyfile(template / filename, stage / filename)
        script = stage / "run.sh"
        script.write_bytes(script.read_bytes().replace(b"\r\n", b"\n"))
        script.chmod(0o755)
        shutil.copyfile(template / "main.py", stage / "src" / "main.py")
        for filename in ("b04_pipeline.py", "run_iteration.py", "fusion_v4.py", "state_v4.py"):
            shutil.copyfile(root / "02_algorithm" / filename, stage / "src" / filename)
        shutil.copyfile(root / "00_data_contract" / "validate_results.py", stage / "src" / "validate_results.py")
        shutil.copyfile(root / "01_baseline" / "requirements.txt", stage / "requirements.txt")
        with (stage / "requirements.txt").open("a", encoding="utf-8") as dependencies:
            dependencies.write("joblib==1.6.0\n")
        shutil.copyfile(model, stage / "model.joblib")
        (stage / "config" / "pipeline.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        zipped = Path(directory) / archive.name
        with ZipFile(zipped, "w", compression=ZIP_DEFLATED, compresslevel=3) as output:
            for path in sorted(stage.rglob("*")):
                output.write(path, path.relative_to(stage.parent).as_posix())
        with ZipFile(zipped) as package:
            if package.testzip() is not None:
                raise ValueError("代码包 CRC 校验失败。")
        stage.rename(dest)
        zipped.replace(archive)


def package_results(results, evidence, archive):
    if not (evidence / "validation.log").is_file():
        raise ValueError("请先完成两张结果表的全量校验。")
    log = (evidence / "validation.log").read_text(encoding="utf-8")
    if "校验通过。" not in log:
        raise ValueError("未找到通过的全量校验记录。")
    files = [results / f"{stem}.csv" for stem in ("pulse_predictions", "object_track_links")]
    for path in files:
        if not path.is_file():
            raise ValueError(f"官网要求结果目录包含固定文件名：{path.name}。请使用 platform 命名方式生成结果。")
    with TemporaryDirectory(dir=archive.parent) as directory:
        staged = Path(directory) / archive.name
        with ZipFile(staged, "w", compression=ZIP_DEFLATED, compresslevel=3) as output:
            for path in files:
                output.write(path, path.name)
        with ZipFile(staged) as output:
            if output.testzip() is not None or set(output.namelist()) != {path.name for path in files}:
                raise ValueError("结果 ZIP 内容或 CRC 校验失败。")
        staged.replace(archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    code = commands.add_parser("code")
    code.add_argument("--model", type=Path, required=True)
    code.add_argument("--config", type=Path, required=True)
    code.add_argument("--name", default="抗扰智构_code_v3")
    results = commands.add_parser("results")
    for name in ("results", "evidence", "zip"):
        results.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.command == "code":
        config = json.loads(args.config.read_text(encoding="utf-8"))
        package_code(root, Path(__file__).with_name("container"), args.model,
                     {key: config[key] for key in ("policy", "state_mode", "fusion_mode") if key in config}, args.name)
    else:
        package_results(args.results, args.evidence, args.zip)


if __name__ == "__main__":
    main()
