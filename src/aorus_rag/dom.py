"""以標準函式庫 html.parser 建立的極簡 DOM，只提供解析規格頁所需的功能。"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from html import escape
from html.parser import HTMLParser

VOID_TAGS = frozenset(
    "area base br col embed hr img input link meta source track wbr".split()
)


@dataclass
class Node:
    tag: str
    attrs: dict[str, str] = field(default_factory=dict)
    children: list[Node | str] = field(default_factory=list)

    @property
    def classes(self) -> list[str]:
        return self.attrs.get("class", "").split()

    def walk(self) -> Iterator[Node]:
        """依文件順序走訪所有後代節點（不含自己）。"""
        for child in self.children:
            if isinstance(child, Node):
                yield child
                yield from child.walk()

    def find_all(self, class_name: str) -> list[Node]:
        return [n for n in self.walk() if class_name in n.classes]

    def find_one(self, class_name: str) -> Node:
        found = self.find_all(class_name)
        if len(found) != 1:
            raise ValueError(f"預期恰好一個 .{class_name}，實際找到 {len(found)} 個")
        return found[0]

    def text(self) -> str:
        """取出文字。原始碼中的換行只是排版，真正的換行由 <br> 決定。"""
        parts = []
        for child in self.children:
            if isinstance(child, str):
                parts.append(" ".join(child.replace("\xa0", " ").split("\n")))
            elif child.tag == "br":
                parts.append("\n")
            else:
                parts.append(child.text())
        return "".join(parts)

    def to_html(self, keep_tags: frozenset[str], keep_attrs: frozenset[str]) -> str:
        """序列化，並移除不在允許清單中的標籤與屬性。"""
        inner = "".join(
            escape(c, quote=False) if isinstance(c, str) else c.to_html(keep_tags, keep_attrs)
            for c in self.children
        )
        if self.tag not in keep_tags:
            return inner
        attrs = "".join(
            f' {k}="{escape(v)}"' for k, v in self.attrs.items() if k in keep_attrs
        )
        if self.tag in VOID_TAGS:
            return f"<{self.tag}{attrs}>"
        return f"<{self.tag}{attrs}>{inner}</{self.tag}>"


class _TreeBuilder(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("#root")
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = Node(tag, {k: v or "" for k, v in attrs})
        self.stack[-1].children.append(node)
        if tag not in VOID_TAGS:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.stack[-1].children.append(Node(tag, {k: v or "" for k, v in attrs}))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                return

    def handle_data(self, data):
        self.stack[-1].children.append(data)


def parse_html(html: str) -> Node:
    builder = _TreeBuilder()
    builder.feed(html)
    builder.close()
    return builder.root
