"""Inventory pinned ORE XML contracts; observations are not Ingot support claims."""
import argparse
import collections
import io
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

PIN = "bf423b2bfe863914618ff8062a28c58038a0d0ab"
XS = "{http://www.w3.org/2001/XMLSchema}"


def declarations(node, context=""):
    tag = node.tag.removeprefix(XS)
    name = node.get("name") or node.get("ref") or node.get("value", "")
    local = f"{context}/{tag}" + (f"[{name}]" if name else "")
    if tag in {"element", "attribute", "group", "complexType", "simpleType", "enumeration",
               "include", "import", "extension", "restriction", "any", "anyAttribute"}:
        yield [local, dict(sorted(node.attrib.items()))]
    for child in node:
        if child.tag.startswith(XS) and child.tag != XS + "annotation":
            yield from declarations(child, local)


def observed(root):
    for group in root:
        if group.tag == "Analytics":
            for a in group.findall("Analytic"):
                for p in a.findall("Parameter"):
                    yield a.get("type", ""), p.get("name", "")
        else:
            for p in group.findall("Parameter"):
                yield group.tag.lower(), p.get("name", "")


def inventory(repo, revision):
    def git(*args, **kwargs):
        return subprocess.check_output(["git", "-C", str(repo), *args], **kwargs)
    pin = git("rev-parse", "--verify", revision + "^{commit}").decode().strip()
    paths = git("ls-tree", "-r", "--name-only", pin).decode().splitlines()
    schema = sorted(p for p in paths if re.fullmatch(r"xsd/[^/]+\.xsd", p))
    examples = sorted(p for p in paths if p.startswith("Examples/") and
                      re.fullmatch(r"ore[^/]*\.xml", Path(p).name))
    cpp = [p for p in paths if p.endswith(("/orea/app/oreapp.cpp", "/orea/app/inputparameters.cpp"))]
    selected = schema + examples + cpp
    data = io.BytesIO(git("cat-file", "--batch", input="".join(f"{pin}:{p}\n" for p in selected).encode()))
    schemas, seen, reads, skipped = {}, collections.defaultdict(set), collections.defaultdict(list), {}
    for path in selected:
        oid, kind, size = data.readline().split()
        assert kind == b"blob"
        blob = data.read(int(size))
        assert data.read(1) == b"\n"
        if path in cpp:
            src = re.sub(r"//[^\n]*|/\*[\s\S]*?\*/", lambda m: "\n"*m[0].count("\n"), blob.decode())
            for m in re.finditer(r'\bparams_?\s*->\s*get\s*\(\s*"([^"]+)"\s*,\s*"([^"]+)"', src):
                reads[m.groups()].append(f"{path}:{src.count(chr(10), 0, m.start())+1}")
        else:
            try:
                root = ET.fromstring(blob)
            except ET.ParseError as e:
                if path in schema:
                    raise
                skipped[path] = str(e)
                continue
            if path in schema:
                schemas[path] = {"blob": oid.decode(), "declarations": list(declarations(root))}
            elif root.tag == "ORE":
                for k in observed(root):
                    seen[k].add(path)
            else:
                skipped[path] = "not ORE root: " + root.tag
    return {"ore_revision": pin, "scope": "Shipped xsd/*.xsd; Examples/**/ore*.xml; literal two-string params->get reads in core app files only. Dynamic/plugin keys are unknown. No execution evidence is inferred.",
            "schemas": schemas, "example_files_considered": len(examples), "skipped_examples": skipped,
            "core_files_scanned": cpp, "parameters": [{"group": g, "name": k,
                "literal_reads": reads.get((g,k), []), "example_paths": sorted(seen.get((g,k), ())),
                "ingot_status": "unassessed"} for g,k in sorted(reads.keys() | seen.keys())]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ore_checkout", type=Path)
    parser.add_argument("--revision", default=PIN)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(inventory(args.ore_checkout, args.revision), indent=1) + "\n")
