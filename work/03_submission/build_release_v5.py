"""Build and hash the exact frozen v5 deliverables; never upload them."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'work/03_submission'
EXP=ROOT/'work/02_algorithm/experiments/iteration5'
NAME='抗扰智构_code_v5'


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''): h.update(block)
    return h.hexdigest()


def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')


def archive_files(archive, paths, base):
    if archive.exists(): raise FileExistsError(archive)
    with ZipFile(archive,'w',compression=ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(paths):
            info=ZipInfo(p.relative_to(base).as_posix(),date_time=(2026,12,6,0,0,0))
            info.compress_type=ZIP_DEFLATED
            info.external_attr=(0o100755 if p.name=='run.sh' else 0o100644)<<16
            with p.open('rb') as source,z.open(info,'w',force_zip64=True) as target:
                shutil.copyfileobj(source,target,4*1024*1024)
    with ZipFile(archive) as z:
        if z.testzip() is not None: raise ValueError('ZIP CRC failure')


def code():
    folder=OUT/NAME
    if folder.exists(): raise FileExistsError(folder)
    for d in ('src','config','output'): (folder/d).mkdir(parents=True,exist_ok=True)
    for p in (OUT/'runtime_v5').glob('*.py'):
        if not p.name.startswith('test_'): shutil.copyfile(p,folder/'src'/p.name)
    for name in ('b04_pipeline.py','fusion_v4.py','fusion_v5.py','state_v4.py','state_v5.py','run_iteration.py'):
        shutil.copyfile(ROOT/'work/02_algorithm'/name,folder/'src'/name)
    shutil.copyfile(ROOT/'work/00_data_contract/validate_results.py',folder/'src/validate_results.py')
    for name in ('Dockerfile','requirements.txt','run.sh'):
        content=(OUT/'抗扰智构_code_v4'/name).read_text(encoding='utf-8')
        (folder/name).write_text(content,encoding='utf-8',newline='\n')
    shutil.copyfile(EXP/'final/model.joblib',folder/'model.joblib')
    shutil.copyfile(EXP/'selected_config.json',folder/'config/pipeline.json')
    shutil.copyfile(EXP/'final/training.json',folder/'config/training.json')
    (folder/'output/.gitkeep').write_text('',encoding='utf-8')
    (folder/'.dockerignore').write_text('output/*\n__pycache__/\n*.pyc\n',encoding='utf-8')
    (folder/'README.md').write_text('''# 抗扰智构 v5 可运行代码包

P1A 全时间段训练后冻结的模型。输出 `pulse_predictions.csv` 与 `object_track_links.csv`，默认写入 `/output`。

```sh
docker build -t b04-fusion:v5 .
docker run --rm -v /absolute/input:/input:ro -v /absolute/output:/output b04-fusion:v5 --task all --evidence-dir /output/audit
```

`/input` 应仅包含本批次 A/B 测试文件，入口按字段识别；也可传 `--input-a`、`--input-b`。不读取测试标签。
仅提交结果时，ZIP 根层必须恰好两张 CSV，不打包 audit 文件夹。

## 模型与智能体

类别和状态使用 HistGradientBoosting，观测分组与航迹关联使用确定性工具。
训练时全体观测构建上下文，拟合样本按类别×状态分层抽取；真实数量见 `config/training.json`。
冻结参数见 `config/pipeline.json`；模型内部配置不一致时立即失败。

Qwen 接口读取 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`；可选 `LLM_USE_JSON_SCHEMA=1`、`LLM_ENABLE_THINKING=1`。
模型名称由官方环境提供，不在代码中猜测。Qwen 负责受限计划及校验失败后的重试，不能更改冻结算法。
正式需要模型调用时设置 `LLM_AGENT_REQUIRED=1`，缺少配置或调用失败会明确报错。
本地未配置网关时使用明确记录的 fallback；这不代表真实 Qwen 已验证，也不代表已满足 B 榜全部要求。
日志默认放在输出目录的同级 `_audit` 目录，或 `--evidence-dir` 指定位置；不会把密钥写入日志。

## 版本追溯

`release.json` 记录源代码提交和每个文件 SHA-256；训练来源、抽样数量及输入哈希见 `config/training.json`。
本地滚动验证与历史留出复核不是官方分数。官方评分权重和 B 榜隐藏数据表现未知。
''',encoding='utf-8',newline='\n')
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    manifest={'source_commit':source_commit,'model_sha256':digest(folder/'model.joblib'),
              'files':{p.relative_to(folder).as_posix():digest(p) for p in sorted(folder.rglob('*')) if p.is_file()}}
    save(folder/'release.json',manifest)
    archive_files(OUT/(NAME+'.zip'),[p for p in folder.rglob('*') if p.is_file()],OUT)
    print('BUILT',folder,flush=True)


def results():
    evidence=ROOT/'work/04_report/p1a_test_v5_evidence'
    from package_submission import package_results
    archive=OUT/'抗扰智构_P1A_test_results_v5.zip'
    if archive.exists(): raise FileExistsError(archive)
    package_results(OUT/'p1a_test_v5',evidence,archive)
    files=[archive,OUT/(NAME+'.zip'),EXP/'final/model.joblib',EXP/'selected_config.json']
    save(OUT/'release_v5_manifest.json',{
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'official_upload_performed':False,
        'artifacts':{str(p.relative_to(ROOT)).replace('\\','/'):{'sha256':digest(p),'bytes':p.stat().st_size} for p in files},
        'csv_sha256':{p.name:digest(p) for p in sorted((OUT/'p1a_test_v5').glob('*.csv'))},
    })
    print('RESULTS READY',archive,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['code','results'])
    args=p.parse_args()
    code() if args.stage=='code' else results()
