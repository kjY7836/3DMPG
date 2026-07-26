#!/usr/bin/env python3
"""Download and optionally extract the original QM9 dataset from Figshare."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import tarfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


FIGSHARE_URL = "https://ndownloader.figshare.com/files/{file_id}"
EXPECTED_MOLECULES = 133_885
CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True)
class RemoteFile:
    file_id: int
    filename: str
    size: int
    md5: str

    @property
    def url(self) -> str:
        return FIGSHARE_URL.format(file_id=self.file_id)


# File sizes and MD5 values are from the official Figshare objects.
ARCHIVE = RemoteFile(
    file_id=3195389,
    filename="dsgdb9nsd.xyz.tar.bz2",
    size=86_144_227,
    md5="ad1ebd51ee7f5b3a6e32e974e5d54012",
)
METADATA_FILES = (
    RemoteFile(
        file_id=3195392,
        filename="readme.txt",
        size=5_198,
        md5="c6581a03f673746528c57acfc6b79679",
    ),
    RemoteFile(
        file_id=3195395,
        filename="atomref.txt",
        size=964,
        md5="2d30b2df8329d8fd805c0a4d158a0a0f",
    ),
    RemoteFile(
        file_id=3195404,
        filename="uncharacterized.txt",
        size=486_752,
        md5="a361887bacb427b8a0ce7903d92a53b4",
    ),
)


def human_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.1f} {unit}"
        value /= 1024
    raise AssertionError("unreachable")


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_valid_file(path: Path, remote: RemoteFile) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == remote.size
        and md5sum(path) == remote.md5
    )


def print_progress(filename: str, downloaded: int, total: int) -> None:
    if not sys.stderr.isatty():
        return
    percent = min(downloaded / total * 100, 100.0) if total else 0.0
    message = (
        f"\r  {filename}: {percent:6.2f}% "
        f"({human_size(downloaded)}/{human_size(total)})"
    )
    print(message, end="", file=sys.stderr, flush=True)


def response_mode(response: object, offset: int) -> str:
    """Return the output mode and validate a resumed HTTP response."""
    status = getattr(response, "status", None)
    if offset == 0:
        return "wb"
    if status != 206:
        print("  服务器未接受断点续传，将从头下载。")
        return "wb"

    content_range = response.headers.get("Content-Range", "")
    match = re.match(r"bytes\s+(\d+)-\d+/\d+", content_range)
    if not match or int(match.group(1)) != offset:
        raise OSError(f"无效的 Content-Range 响应: {content_range!r}")
    return "ab"


def download_file(
    remote: RemoteFile,
    output_dir: Path,
    *,
    force: bool,
    retries: int,
    timeout: float,
) -> Path:
    target = output_dir / remote.filename
    partial = output_dir / f"{remote.filename}.part"

    if force:
        target.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
    elif is_valid_file(target, remote):
        print(f"[跳过] {remote.filename} 已存在且校验通过。")
        return target
    elif target.exists():
        if target.is_file() and target.stat().st_size < remote.size:
            if not partial.exists():
                target.replace(partial)
        else:
            target.unlink()

    if partial.exists() and (
        not partial.is_file() or partial.stat().st_size >= remote.size
    ):
        if partial.is_file() and is_valid_file(partial, remote):
            partial.replace(target)
            print(f"[完成] {remote.filename} 校验通过。")
            return target
        partial.unlink()

    print(f"[下载] {remote.filename} ({human_size(remote.size)})")
    last_error: Optional[BaseException] = None

    for attempt in range(1, retries + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "qm9-downloader/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
            print(f"  从 {human_size(offset)} 处继续。")

        request = urllib.request.Request(remote.url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                mode = response_mode(response, offset)
                if mode == "wb":
                    offset = 0
                downloaded = offset
                with partial.open(mode) as stream:
                    while True:
                        chunk = response.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        stream.write(chunk)
                        downloaded += len(chunk)
                        print_progress(remote.filename, downloaded, remote.size)
            if sys.stderr.isatty():
                print(file=sys.stderr)

            if is_valid_file(partial, remote):
                partial.replace(target)
                print(f"[完成] {remote.filename} 下载并校验成功。")
                return target

            actual_size = partial.stat().st_size if partial.exists() else 0
            if actual_size == remote.size:
                partial.unlink()
                raise OSError(f"{remote.filename} 的 MD5 校验失败，准备重新下载")
            if actual_size > remote.size:
                partial.unlink()
                raise OSError(f"{remote.filename} 的大小超出预期，准备重新下载")
            raise OSError(
                f"{remote.filename} 下载不完整: "
                f"{actual_size}/{remote.size} 字节"
            )
        except (OSError, urllib.error.URLError) as error:
            last_error = error
            if attempt == retries:
                break
            delay = min(2 ** (attempt - 1), 8)
            print(f"  第 {attempt} 次尝试失败: {error}")
            print(f"  {delay} 秒后重试（已下载内容会保留）。")
            time.sleep(delay)

    raise RuntimeError(
        f"{remote.filename} 下载失败，已尝试 {retries} 次: {last_error}"
    )


def validate_tar_members(
    members: Iterable[tarfile.TarInfo], destination: Path
) -> int:
    destination = destination.resolve()
    xyz_count = 0

    for member in members:
        if not (member.isfile() or member.isdir()):
            raise RuntimeError(f"归档中包含不允许的条目类型: {member.name}")

        member_path = (destination / member.name).resolve()
        if os.path.commonpath((str(destination), str(member_path))) != str(
            destination
        ):
            raise RuntimeError(f"归档条目试图写出目标目录: {member.name}")
        if member.isfile() and member.name.endswith(".xyz"):
            xyz_count += 1

    if xyz_count != EXPECTED_MOLECULES:
        raise RuntimeError(
            f"归档应包含 {EXPECTED_MOLECULES} 个 XYZ 文件，实际为 {xyz_count}"
        )
    return xyz_count


def extract_archive(archive: Path, destination: Path, *, force: bool) -> None:
    marker = destination / ".qm9_complete"
    expected_marker = f"archive_md5={ARCHIVE.md5}\nfiles={EXPECTED_MOLECULES}\n"

    if not force and marker.is_file():
        if marker.read_text(encoding="utf-8") == expected_marker:
            extracted_count = sum(1 for _ in destination.rglob("*.xyz"))
            if extracted_count == EXPECTED_MOLECULES:
                print(f"[跳过] QM9 已解压到 {destination}")
                return
            print(
                f"[修复] 完成标记存在，但只找到 {extracted_count} 个 XYZ 文件。"
            )

    destination.mkdir(parents=True, exist_ok=True)
    print(f"[解压] {archive.name} -> {destination}")
    with tarfile.open(archive, mode="r:bz2") as tar:
        members = tar.getmembers()
        validate_tar_members(members, destination)
        tar.extractall(destination, members=members)

    extracted_count = sum(1 for _ in destination.rglob("*.xyz"))
    if extracted_count != EXPECTED_MOLECULES:
        raise RuntimeError(
            f"解压后应有 {EXPECTED_MOLECULES} 个 XYZ 文件，"
            f"实际为 {extracted_count}"
        )
    marker.write_text(expected_marker, encoding="utf-8")
    print(f"[完成] 已解压 {extracted_count} 个分子结构。")


def parse_args() -> argparse.Namespace:
    default_output = Path(__file__).resolve().parent / "data"
    parser = argparse.ArgumentParser(
        description="从官方 Figshare 下载并解压原始 QM9 数据集。"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output,
        help=f"保存目录（默认: {default_output}）",
    )
    parser.add_argument(
        "--no-extract",
        action="store_true",
        help="只下载文件，不解压 XYZ 压缩包",
    )
    parser.add_argument(
        "--skip-metadata",
        action="store_true",
        help="不下载 readme.txt、atomref.txt 和 uncharacterized.txt",
    )
    parser.add_argument(
        "--remove-archive",
        action="store_true",
        help="成功解压后删除 dsgdb9nsd.xyz.tar.bz2",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="忽略已有文件，重新下载并解压",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="每个文件的最大下载尝试次数（默认: 3）",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="单次网络读取超时秒数（默认: 60）",
    )
    args = parser.parse_args()

    if args.retries < 1:
        parser.error("--retries 必须大于等于 1")
    if args.timeout <= 0:
        parser.error("--timeout 必须大于 0")
    if args.no_extract and args.remove_archive:
        parser.error("--no-extract 不能与 --remove-archive 同时使用")
    return args


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        archive = download_file(
            ARCHIVE,
            output_dir,
            force=args.force,
            retries=args.retries,
            timeout=args.timeout,
        )
        if not args.skip_metadata:
            for remote in METADATA_FILES:
                download_file(
                    remote,
                    output_dir,
                    force=args.force,
                    retries=args.retries,
                    timeout=args.timeout,
                )

        if not args.no_extract:
            extract_archive(
                archive,
                output_dir / "dsgdb9nsd.xyz",
                force=args.force,
            )
            if args.remove_archive:
                archive.unlink()
                print(f"[清理] 已删除压缩包 {archive}")
    except KeyboardInterrupt:
        print("\n下载已中断；再次运行会尝试断点续传。", file=sys.stderr)
        return 1
    except (OSError, RuntimeError, tarfile.TarError) as error:
        print(f"错误: {error}", file=sys.stderr)
        return 1

    print(f"QM9 数据准备完成: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
