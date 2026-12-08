"""Build the v6 deliverables: code package folder + ZIP, results ZIP."""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'work/03_submission'
EXP = ROOT / 'work/02_algorithm/experiments/iteration5'
ALG = ROOT / 'work/02_algorithm'
RT5 = OUT / 'runtime_v5'
NAME = '抗扰智构_code_v6'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')


def archive_files(archive, paths, base):
    with ZipFile(archive, 'w', compression=ZIP_DEFLATED, compresslevel=3) as z:
        for p in sorted(paths):
            info = ZipInfo(p.relative_to(base).as_posix(), date_time=(2026, 12, 8, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = (0o100755 if p.name == 'run.sh' else 0o100644) << 16
            with p.open('rb') as source, z.open(info, 'w', force_zip64=True) as target:
                shutil.copyfileobj(source, target, 4 * 1024 * 1024)
    with ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError('ZIP CRC failure')


def code():
    folder = OUT / NAME
    if folder.exists():
        shutil.rmtree(folder)
    for d in ('src', 'config', 'output'):
        (folder / d).mkdir(parents=True, exist_ok=True)

    # runtime agents (unchanged from v5)
    for p in RT5.glob('*.py'):
        if not p.name.startswith('test_'):
            shutil.copyfile(p, folder / 'src' / p.name)

    # algorithm src: v6 adds fusion_v6; keep all legacy deps too
    for name in ('b04_pipeline.py', 'fusion_v4.py', 'fusion_v5.py', 'fusion_v6.py',
                 'state_v4.py', 'state_v5.py', 'run_iteration.py'):
        shutil.copyfile(ALG / name, folder / 'src' / name)
    shutil.copyfile(ROOT / 'work/00_data_contract/validate_results.py', folder / 'src/validate_results.py')

    # Docker / shell boilerplate from v5
    for name in ('Dockerfile', 'requirements.txt', 'run.sh'):
        content = (OUT / '抗扰智构_code_v5' / name).read_text(encoding='utf-8')
        (folder / name).write_text(content, encoding='utf-8', newline='\n')

    # model and config
    shutil.copyfile(EXP / 'final/model.joblib', folder / 'model.joblib')
    shutil.copyfile(EXP / 'final/training.json', folder / 'config/training.json')

    # v6 pipeline config: same as v5 but fusion_mode = v6_cpi+geo+assoc
    v5_cfg = json.loads((EXP / 'selected_config.json').read_text(encoding='utf-8'))
    v6_cfg = {**v5_cfg, 'fusion_mode': 'v6_cpi+geo+assoc'}
    save(folder / 'config/pipeline.json', v6_cfg)

    (folder / 'output/.gitkeep').write_text('', encoding='utf-8')
    (folder / '.dockerignore').write_text('output/*\n__pycache__/\n*.pyc\n', encoding='utf-8')

    (folder / 'README.md').write_text(
        '# 抗扰智构 v6 可运行代码包\n\n'
        'P1A 全时间段训练后冻结的模型，使用 v6 CPI+geo+assoc 融合方案。\n'
        '输出 `pulse_predictions.csv` 与 `object_track_links.csv`，默认写入 `/output`。\n\n'
        '```sh\n'
        'docker build -t b04-fusion:v6 .\n'
        'docker run --rm -v /absolute/input:/input:ro -v /absolute/output:/output b04-fusion:v6 --task all\n'
        '```\n\n'
        '## 算法改进（相对 v5）\n\n'
        '- CPI 局部分组：20ms TOA 块 + RF 间隔 <2MHz + DOA 二次分裂，以 0.1° 分辨率直方图聚类\n'
        '- 链级增强：方位速率预测 + 类别相似度代价 + 短片段吸收\n'
        '- 自适应关联：1.5× 半宽 + 100m 位置误差补偿 + B 航迹 +0.5s 时移 + 高度域过滤\n'
        '- 散射尺寸规则经消融证实有害（B 航迹 target_type 与真实类别不对应），已移除\n\n'
        '## 验证集增益（三块平均，相对 v5-legacy）\n\n'
        '| 指标 | v5-legacy | v6 | +pp |\n'
        '|------|-----------|----|-----|\n'
        '| local | 0.876 | 0.900 | +2.5 |\n'
        '| fusion | 0.699 | 0.766 | +6.7 |\n'
        '| association | 0.730 | 0.847 | +11.8 |\n'
        '| class_macro | 0.778 | 0.816 | +3.8 |\n\n'
        '`release.json` 记录源代码提交和每个文件 SHA-256。\n',
        encoding='utf-8', newline='\n')

    source_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    manifest = {
        'source_commit': source_commit,
        'model_sha256': digest(folder / 'model.joblib'),
        'files': {p.relative_to(folder).as_posix(): digest(p)
                  for p in sorted(folder.rglob('*')) if p.is_file()},
    }
    save(folder / 'release.json', manifest)

    archive = OUT / (NAME + '.zip')
    if archive.exists():
        archive.unlink()
    archive_files(archive, [p for p in folder.rglob('*') if p.is_file()], OUT)
    print('BUILT', folder)
    print('ZIP  ', archive, archive.stat().st_size // 1024, 'KB')
    return folder, archive


if __name__ == '__main__':
    code()
