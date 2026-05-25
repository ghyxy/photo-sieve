#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
import json
import argparse
from typing import List, Optional, Dict


class Node:
    def __init__(self, name, node_type, level,
                 parent=None, dirkey=None, fileid=None, raw_line=None):
        self.name = name
        self.node_type = node_type
        self.level = level
        self.parent = parent
        self.dirkey = dirkey
        self.fileid = fileid
        self.raw_line = raw_line
        self.children = []

    def to_dict(self):
        data = {
            "name": self.name,
            "type": self.node_type,
        }
        if self.node_type == "dir":
            data["dirkey"] = self.dirkey
        else:
            data["fileid"] = self.fileid
        return data


class TreeParser:
    """
    解析这种格式：
    |--目录A dirkey(xxx)[...]
    | |--子目录B dirkey(yyy)[...]
    | | |--文件1.jpg(uuid) [时间] [大小]
    """

    DIR_RE = re.compile(
        r'^(?P<prefix>(?:\|\s)*)\|--(?P<name>.*?)dirkey\((?P<dirkey>[^)]+)\)\[.*$'
    )

    FILE_RE = re.compile(
        r'^(?P<prefix>(?:\|\s)*)\|--(?P<name>.*?)\((?P<fileid>[^)]+)\)\s+\[.*$'
    )

    def __init__(self):
        self.root = Node(name="__ROOT__", node_type="dir", level=-1, dirkey="__ROOT__")
        self.all_dirs: List[Node] = []
        self.dirkey_map: Dict[str, Node] = {}

    @staticmethod
    def _calc_level(prefix: str) -> int:
        """
        prefix 形如:
        ""            -> 0
        "| "          -> 1
        "| | "        -> 2
        """
        if not prefix:
            return 0
        return prefix.count("| ")

    def parse_line(self, line: str) -> Optional[Node]:
        line = line.rstrip("\n")

        m = self.DIR_RE.match(line)
        if m:
            prefix = m.group("prefix")
            level = self._calc_level(prefix)
            name = m.group("name").strip()
            dirkey = m.group("dirkey").strip()
            return Node(
                name=name,
                node_type="dir",
                level=level,
                dirkey=dirkey,
                raw_line=line,
            )

        m = self.FILE_RE.match(line)
        if m:
            prefix = m.group("prefix")
            level = self._calc_level(prefix)
            name = m.group("name").strip()
            fileid = m.group("fileid").strip()
            return Node(
                name=name,
                node_type="file",
                level=level,
                fileid=fileid,
                raw_line=line,
            )

        return None

    def parse_file(self, filepath: str):
        stack: List[Node] = [self.root]

        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                node = self.parse_line(raw)
                if node is None:
                    continue

                while stack and stack[-1].level >= node.level:
                    stack.pop()

                parent = stack[-1] if stack else self.root
                node.parent = parent
                parent.children.append(node)

                if node.node_type == "dir":
                    self.all_dirs.append(node)
                    if node.dirkey:
                        self.dirkey_map[node.dirkey] = node
                    stack.append(node)

    def find_dirs_by_name(self, name: str) -> List[Node]:
        return [d for d in self.all_dirs if d.name == name]

    def find_dir_by_dirkey(self, dirkey: str) -> Optional[Node]:
        return self.dirkey_map.get(dirkey)

    @staticmethod
    def list_one_level(node: Node) -> dict:
        dirs = []
        files = []

        for child in node.children:
            if child.node_type == "dir":
                dirs.append({
                    "name": child.name,
                    "dirkey": child.dirkey,
                })
            else:
                files.append({
                    "name": child.name,
                    "fileid": child.fileid,
                })

        return {
            "query_node": {
                "name": node.name,
                "dirkey": node.dirkey,
            },
            "subdirs": dirs,
            "files": files,
        }


def main():
    parser = argparse.ArgumentParser(description="按目录名或 dirkey 查询下一层目录和文件")
    parser.add_argument("input_file", help="树形文本文件路径")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--name", help="按目录名查询")
    group.add_argument("--dirkey", help="按 dirkey 查询")
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="当同名目录有多个结果时，选择第几个，默认 0",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="美化输出 JSON",
    )

    args = parser.parse_args()

    tp = TreeParser()
    tp.parse_file(args.input_file)

    if args.dirkey:
        node = tp.find_dir_by_dirkey(args.dirkey)
        if not node:
            print(json.dumps({"error": f"未找到 dirkey={args.dirkey}"}, ensure_ascii=False, indent=2))
            return
        result = tp.list_one_level(node)

    else:
        matches = tp.find_dirs_by_name(args.name)
        if not matches:
            print(json.dumps({"error": f"未找到目录名={args.name}"}, ensure_ascii=False, indent=2))
            return

        if args.index < 0 or args.index >= len(matches):
            print(json.dumps({
                "error": f"目录名={args.name} 共找到 {len(matches)} 个，index 越界: {args.index}"
            }, ensure_ascii=False, indent=2))
            return

        node = matches[args.index]
        result = {
            "match_count": len(matches),
            **tp.list_one_level(node),
        }

    if args.pretty:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
