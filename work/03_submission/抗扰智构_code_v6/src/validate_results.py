"""Validate the two B04 result CSVs against the corresponding input CSVs."""

import argparse
from collections import Counter
from contextlib import closing
import csv
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory


SCOPE = ("scenario_id", "data_version")
INPUT_A_KEYS = (*SCOPE, "pulse_id", "platform_id")
INPUT_B_KEYS = (*SCOPE, "track_id")
PULSE_FIELDS = (*SCOPE, "pulse_id", "local_cluster_id", "object_id", "target_class", "target_state")
LINK_FIELDS = (*SCOPE, "object_id", "track_id", "link_status")
TARGET_CLASSES = frozenset(f"R{number:02}" for number in range(1, 9))
TARGET_STATES = {"0", "1", "2"}


class FileFormatError(Exception):
    """A file could not be read as a B04 CSV."""


class Findings:
    def __init__(self):
        self.errors = Counter()
        self.warnings = Counter()
        self.samples = {}

    def add(self, category, sample, *, warning=False, count=1):
        counts = self.warnings if warning else self.errors
        counts[category] += count
        examples = self.samples.setdefault((warning, category), [])
        if len(examples) < 3:
            examples.append(sample)

    def report(self):
        for warning, counts in ((False, self.errors), (True, self.warnings)):
            level = "提示" if warning else "错误"
            for category, count in counts.items():
                print(f"{level} · {category}（{count:,}）")
                for sample in self.samples[warning, category]:
                    print(f"  {sample}")


def read_rows(path, fields, *, exact_header=False):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            header = next(reader, None)
            if not header:
                raise FileFormatError(f"{path.name} 缺少表头。")
            if exact_header and tuple(header) != fields:
                raise FileFormatError(f"{path.name} 表头应为 {','.join(fields)}，实际为 {','.join(header)}。")
            if len(set(header)) != len(header) or any(field not in header for field in fields):
                raise FileFormatError(f"{path.name} 表头有重复列或缺少所需列（{','.join(fields)}）。")
            columns = [header.index(field) for field in fields]
            for row in reader:
                if len(row) != len(header):
                    raise FileFormatError(f"{path.name} 第 {reader.line_num} 行列数为 {len(row)}，应为 {len(header)}。")
                yield reader.line_num, tuple(row[index] for index in columns)
        except (csv.Error, UnicodeError) as exc:
            raise FileFormatError(f"{path.name} 第 {reader.line_num} 行附近读取失败：{exc}") from exc


def key_text(key):
    return " / ".join(repr(part) for part in key)


def load_inputs(db, input_a, input_b, findings):
    db.execute("""
        CREATE TABLE pulses (
            scenario TEXT, version TEXT, pulse TEXT, platform TEXT,
            seen INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (scenario, version, pulse)
        ) WITHOUT ROWID
    """)
    cursor = db.cursor()
    scopes = set()
    pulse_count = 0
    for line, values in read_rows(input_a, INPUT_A_KEYS):
        if any(not value.strip() for value in values):
            findings.add("A 类输入的关键字段为空", f"第 {line} 行")
            continue
        scopes.add(values[:2])
        cursor.execute("INSERT OR IGNORE INTO pulses (scenario, version, pulse, platform) VALUES (?, ?, ?, ?)", values)
        pulse_count += cursor.rowcount
        if cursor.rowcount == 0:
            findings.add("A 类输入的脉冲编号重复", f"第 {line} 行 · {key_text(values[:3])}")
    if not pulse_count:
        findings.add("A 类输入没有可校验的脉冲", input_a.name)

    tracks = set()
    for line, values in read_rows(input_b, INPUT_B_KEYS):
        if any(not value.strip() for value in values):
            findings.add("B 类输入的关键字段为空", f"第 {line} 行")
            continue
        tracks.add(values)
    if tracks and scopes and scopes.isdisjoint(track[:2] for track in tracks):
        findings.add("A/B 输入没有共同的场景和版本", f"{input_a.name}，{input_b.name}")
    return scopes, pulse_count, tracks


def check_pulses(db, path, pulse_count, findings):
    cursor = db.cursor()
    mark_seen = "UPDATE pulses SET seen = 1 WHERE scenario = ? AND version = ? AND pulse = ? AND seen = 0 RETURNING platform"
    lookup = "SELECT 1 FROM pulses WHERE scenario = ? AND version = ? AND pulse = ?"
    seen_count = 0
    objects = set()
    cluster_objects = {}
    for line, values in read_rows(path, PULSE_FIELDS, exact_header=True):
        scenario, version, pulse, cluster, object_id, target_class, target_state = values
        key = (scenario, version, pulse)
        if any(not value.strip() for value in values[:3]):
            findings.add("脉冲结果的场景、版本或编号为空", f"第 {line} 行")
            continue
        source = cursor.execute(mark_seen, key).fetchone()
        if source is None:
            category = "脉冲结果重复" if cursor.execute(lookup, key).fetchone() else "脉冲结果在 A 类输入中不存在"
            findings.add(category, f"第 {line} 行 · {key_text(key)}")
            continue

        seen_count += 1
        if not cluster.strip() or not object_id.strip():
            findings.add("局部分组或对象编号为空", f"第 {line} 行 · {key_text(key)}")
        else:
            objects.add((scenario, version, object_id))
            cluster_key = (scenario, version, source[0], cluster)
            previous = cluster_objects.setdefault(cluster_key, object_id)
            if previous != object_id:
                findings.add(
                    "同一平台的同一局部分组指向多个对象",
                    f"第 {line} 行 · {key_text(cluster_key)} → {previous!r}、{object_id!r}",
                )
        if target_class not in TARGET_CLASSES:
            findings.add("目标类别须为 R01–R08", f"第 {line} 行 · {target_class!r}")
        if target_state not in TARGET_STATES:
            findings.add("目标状态须为 0、1 或 2", f"第 {line} 行 · {target_state!r}")

    missing = pulse_count - seen_count
    if missing:
        examples = db.execute("SELECT scenario, version, pulse FROM pulses WHERE seen = 0 LIMIT 3")
        findings.add("A 类输入的脉冲缺少预测", "，".join(key_text(row) for row in examples), count=missing)
    return objects, seen_count


def check_links(path, tracks, objects, findings):
    reported = set()
    seen_links = set()
    matched_objects = {}
    track_owners = {}
    unmatched_objects = set()
    row_count = 0
    for line, values in read_rows(path, LINK_FIELDS, exact_header=True):
        row_count += 1
        scenario, version, object_id, track_id, status = values
        object_key = (scenario, version, object_id)
        track_key = (scenario, version, track_id)
        if object_key not in objects:
            findings.add("关联结果引用了不存在的融合对象", f"第 {line} 行 · {key_text(object_key)}")
        if values in seen_links:
            findings.add("关联结果有重复行", f"第 {line} 行 · {key_text(values)}")
            continue
        seen_links.add(values)

        if status == "matched":
            if not track_id.strip() or track_key not in tracks:
                findings.add("matched 未填写同场景同版本的有效航迹", f"第 {line} 行 · {key_text(track_key)}")
                continue
            reported.add(object_key)
            first_track = matched_objects.setdefault(object_key, track_id)
            if first_track != track_id:
                findings.add(
                    "同一对象关联多条航迹，赛题正文未明确该方向的数量限制",
                    f"第 {line} 行 · {key_text(object_key)} → {first_track!r}、{track_id!r}",
                    warning=True,
                )
            owner = track_owners.setdefault(track_key, object_id)
            if owner != object_id:
                findings.add("同一航迹关联了多个对象", f"第 {line} 行 · {key_text(track_key)} → {owner!r}、{object_id!r}")
        elif status == "no_match":
            if track_id:
                findings.add("no_match 的 track_id 应为空", f"第 {line} 行 · {track_id!r}")
                continue
            reported.add(object_key)
            unmatched_objects.add(object_key)
        else:
            findings.add("link_status 须为 matched 或 no_match", f"第 {line} 行 · {status!r}")

    conflicts = matched_objects.keys() & unmatched_objects
    for key in conflicts:
        findings.add("同一对象同时出现 matched 和 no_match", key_text(key))
    for key in objects - reported:
        findings.add("融合对象缺少有效的关联结果", key_text(key))
    return row_count


def check_filenames(scopes, pulses, links, strict, findings, filename_style="prefixed"):
    if filename_style == "prefixed" and len(scopes) != 1:
        findings.add(
            "无法按单场景和版本检查文件名",
            "文件名前缀检查需要输入 A 只包含一组 (scenario_id, data_version)。",
            warning=not strict,
        )
        return
    prefix = "_".join(next(iter(scopes))) + "_" if filename_style == "prefixed" else ""
    for path, suffix in ((pulses, "pulse_predictions"), (links, "object_track_links")):
        expected = f"{prefix}{suffix}.csv"
        if path.name != expected:
            rule = "官网固定文件名" if filename_style == "platform" else "赛题正文文件名前缀"
            findings.add(f"文件名与{rule}规则不符", f"{path.name} → {expected}", warning=not strict)


def main():
    parser = argparse.ArgumentParser(description="按 B04 赛题规则校验两张结果 CSV（V2 或 P1A）。")
    parser.add_argument("--input-a", required=True, type=Path, help="同批次的 A 类输入 CSV")
    parser.add_argument("--input-b", required=True, type=Path, help="同批次的 B 类输入 CSV")
    parser.add_argument("--pulses", required=True, type=Path, help="脉冲结果 CSV")
    parser.add_argument("--links", required=True, type=Path, help="对象与航迹关联结果 CSV")
    parser.add_argument("--filename-style", choices=("prefixed", "platform"), default="prefixed",
                        help="prefixed 为本地带场景版本前缀；platform 为官网固定文件名")
    parser.add_argument("--strict-filenames", action="store_true", help="将所选文件名规则作为通过条件")
    parser.add_argument("--temp-dir", type=Path, help="存放临时脉冲索引的已有目录")
    args = parser.parse_args()
    findings = Findings()

    try:
        with TemporaryDirectory(prefix="b04-validator-", dir=args.temp_dir) as directory:
            with closing(sqlite3.connect(Path(directory) / "pulses.sqlite")) as db:
                # The index is disposable. Avoid a rollback journal as large as the index.
                db.execute("PRAGMA journal_mode=OFF")
                db.execute("PRAGMA cache_size=-32768")
                with db:
                    scopes, pulse_count, tracks = load_inputs(db, args.input_a, args.input_b, findings)
                    objects, seen_count = check_pulses(db, args.pulses, pulse_count, findings)
                link_count = check_links(args.links, tracks, objects, findings)
        check_filenames(scopes, args.pulses, args.links, args.strict_filenames, findings, args.filename_style)
    except (FileFormatError, OSError, sqlite3.Error) as exc:
        findings.report()
        print(f"校验无法完成 · {exc}", file=sys.stderr)
        return 2

    print(f"输入脉冲 {pulse_count:,}，已覆盖 {seen_count:,}，融合对象 {len(objects):,}，"
          f"输入航迹 {len(tracks):,}，关联结果 {link_count:,} 行。")
    findings.report()
    if findings.errors:
        print(f"校验失败 · 共发现 {sum(findings.errors.values()):,} 处错误。")
        return 1
    print("校验通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
